#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import configparser
import numpy as np
import pandas as pd

from convert import convert, sw_convert
from extractor import extract_10_features_rfe, extract_10_features_tsfresh
from highpass import highpass
from shrink import shrink
from two_stage_crossval import calc_one_2_one

from sklearn import linear_model
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.utils import shuffle
from sklearn.preprocessing import normalize

from tsfresh import extract_features
from tsfresh.feature_extraction import feature_calculators
from tsfresh.utilities.dataframe_functions import impute

from majorityvoting import MajorityVoting

OPTIMIZATION_METHOD = None

DECIMAL_PLACE = None

COLLECTION_RATE = None
SAMPLING_RATE = None
windowsize = None
stepsize = None

TEN_FEATURES = False
USE_EMG = False

def main():
    if len(sys.argv) < 2:
        print('Usage: ./polar_bear.py -arg [test_raw threshold]')
        exit(1)
    
    load_params()
    print('Is %susing emg' % ('NOT ' if not USE_EMG else ''))

    # extract features from test files
    if sys.argv[1] == '-e' or sys.argv[1][1:].startswith('e'):
        extract(sys.argv[2], sys.argv[3])
    
    # run classifications
    if sys.argv[1] == '-t' or sys.argv[1][1:].startswith('t'):
        test()
    

def extract(test_file, threshold):
    data_test = pd.DataFrame.from_csv(test_file, index_col=None, header=None)
    with open(threshold, 'r') as input:
        avg = float(input.readline())

    print('Shrinking data...')
    data_test = shrink(data_test.as_matrix(), COLLECTION_RATE, SAMPLING_RATE)

    filtered_data = highpass(data_test, sampling_rate=SAMPLING_RATE, use_emg=USE_EMG)
    del data_test
    # filtered_data = normalize(filtered_data, axis=0)

    if OPTIMIZATION_METHOD == 'mv':
        timeseries = convert(filtered_data, SAMPLING_RATE, use_emg=USE_EMG)
    else:
        samples_per_window = int(SAMPLING_RATE * (windowsize / 1000.0))
        samples_per_step = int(SAMPLING_RATE * (stepsize / 1000.0))
        timeseries = sw_convert(filtered_data, samples_per_window, samples_per_step, use_emg=USE_EMG)

    contact = timeseries['contact'].as_matrix()
    others_indices = find_others_indices_test(contact, avg, int(SAMPLING_RATE * (windowsize / 1000.0)))
    np.savetxt('others_indices_test.csv', others_indices, fmt='%d', delimiter=',')

    # extract features
    print('Extracting features...')
    if TEN_FEATURES:
        # extracted_features = extract_10_features_tsfresh(timeseries, samples_per_window)
        extracted_features = extract_10_features_rfe(timeseries, samples_per_window)
    else:
        extracted_features = extract_features(timeseries, column_id='id', column_sort='time')
    del timeseries

    # account for potential miscommunication between workers and managers
    extracted_features.sort_index(0, inplace=True)
    impute(extracted_features)

    print(extracted_features)
    extracted_features.to_csv('features_test.csv')

def test():
    features_train = pd.DataFrame.from_csv('features_extracted.csv')
    # features_train = pd.DataFrame.from_csv('features_train.csv')
    labels_train = pd.Series.from_csv('labels_train.csv', index_col=None)
    features_test = pd.DataFrame.from_csv('features_test.csv')
    labels_test = pd.Series.from_csv('labels_test.csv', index_col=None)
    others_indices_train = np.genfromtxt('others_indices_train.csv', dtype=int, delimiter=",")
    others_indices_test = np.genfromtxt('others_indices_test.csv', dtype=int, delimiter=",")

    labels_train.replace(2, 1, inplace=True)
    labels_train.replace(3, 1, inplace=True)
    labels_train.replace(4, 1, inplace=True)
    labels_train.replace(5, 1, inplace=True)
    labels_train.replace(6, 1, inplace=True)
    labels_train.replace(7, 1, inplace=True)
    
    labels_test_full = labels_test.copy()
    labels_test.replace(2, 1, inplace=True)
    labels_test.replace(3, 1, inplace=True)
    labels_test.replace(4, 1, inplace=True)
    labels_test.replace(5, 1, inplace=True)
    labels_test.replace(6, 1, inplace=True)
    labels_test.replace(7, 1, inplace=True)

    clf = linear_model.LogisticRegression(C=1e5)

    train_index = np.array(range(len(features_train)))
    train_index = np.delete(train_index, np.intersect1d(train_index, others_indices_train))

    features_train = features_train.iloc[train_index]
    labels_train = labels_train.iloc[train_index]

    impute(features_train)
    impute(features_test)

    features_train.reset_index(drop=True, inplace=True)
    labels_train.reset_index(drop=True, inplace=True)

    # features_test = features_test[features_train.columns]
    features_train = features_train[features_test.columns]

    clf.fit(features_train, labels_train)

    y_pred = np.array(clf.predict(features_test))
    # voter = MajorityVoting.Voter(clf.predict_proba(features_test), ['Eating', 'Others'])
    # y_pred, _ = voter.vote(windows=7)
    # y_pred = np.array(y_pred)

    np.put(y_pred, others_indices_test, 1)

    ascore = accuracy_score(labels_test, y_pred)
    pscore = precision_score(labels_test, y_pred)
    rscore = recall_score(labels_test, y_pred)
    print('Accuracy: %s' % (ascore))
    print('Precision: %s' % (pscore))
    print('Recall: %s' % (rscore))

    fnr, fprs = calc_one_2_one(labels_test_full, y_pred)
    print('False negative (eating -> others): %s' % (fnr))
    print('False positive (others -> eating): %s' % (fprs))

def find_others_indices_test(timeseries, avg, windowsize):
    # calculate variance of silence data
    start = 0
    end = windowsize
    feature = []
    for i in range(len(timeseries) // windowsize):
        feature.append(feature_calculators.kurtosis(timeseries[start:end]))
        start = end
        end += windowsize
    
    # find silence by avg
    return np.where(np.asarray(feature) < avg)

def load_params():
    config = configparser.ConfigParser()
    config.read('config.ini')

    global DECIMAL_PLACE
    DECIMAL_PLACE = int(config['DATA']['decimal_place'])

    global COLLECTION_RATE
    COLLECTION_RATE = int(config['FEATURES']['collection_rate'])
    global SAMPLING_RATE
    SAMPLING_RATE = int(config['FEATURES']['sampling_rate'])
    global USE_EMG
    USE_EMG = True if config['FEATURES']['use_emg'] == 'True' else False
    global TEN_FEATURES
    TEN_FEATURES = True if config['FEATURES']['ten_features'] == 'True' else False

    # mv|sw
    global OPTIMIZATION_METHOD
    OPTIMIZATION_METHOD = config['FEATURES']['opt_method']
    global windowsize
    if OPTIMIZATION_METHOD == 'sw':
        windowsize = int(config['SLIDING']['window_size'])
        global stepsize
        stepsize = int(config['SLIDING']['step_size'])
    else:
        windowsize = SAMPLING_RATE // 5
    

if __name__ == '__main__':
    main()