#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
It would be slow for 8khz data. So, downsample to 1Khz
'''

import os
from scipy import signal
import sys
import configparser
import itertools
import operator
import csv
import numpy as np
import pandas as pd

from combine import combine
from convert import convert, sw_convert
from highpass import highpass
# from two_stage_crossval_orangeKitten import two_stage_crossval
from two_stage_crossval_ragdoll import two_stage_crossval
from extractor import extract_10_features_rfe, extract_10_features_tsfresh
from tsfresh.feature_extraction import EfficientFCParameters

from tqdm import tqdm
from tsfresh import extract_features
from tsfresh.feature_extraction import feature_calculators
from tsfresh import select_features
from sklearn.preprocessing import normalize
from sklearn import preprocessing
from balance_generator import balance_data_generate
from rfe_selector import rfe_select, balance_select
from sklearn.ensemble import RandomForestClassifier
from sklearn import linear_model


REQUIRED_EAT_FILES = None
REQUIRED_EAT_FILES_CRISPY = None
REQUIRED_OTHER_FILES = None
ALL_REQUIRED_FILES = None
ALL_REQUIRED_FILES_FIELD = None
USE_OTHERS = False

OPTIMIZATION_METHOD = None

DECIMAL_PLACE = None

COLLECTION_RATE = None
SAMPLING_RATE = None
TIME_WINDOW = None
time_window_label = None
windowsize = None
stepsize = None

USE_EMG = False
TEN_FEATURES = False
BALANCE_DATA_TRAIN = False
BALANCE_DATA_TEST = False
SELECT_WEIGHT = False
LAB_DATA = False

ONLY_GET_FEATURES= True

REGRESSION = True

clf = linear_model.LassoLars(alpha=0.01)#!!!!


def main():
    if len(sys.argv) < 2:
        print('Usage: ./black_Mamba.py folder_name_1 folder_name_2 ...')
        exit(1)

    load_params()
    print('Is %susing emg' % ('NOT ' if not USE_EMG else ''))
    print('Is %susing others' % ('NOT ' if not USE_OTHERS else ''))

    folders = sys.argv[1:]

    num_people = len(folders)

    for folder in folders:
        files = os.listdir(folder)
        for required in ALL_REQUIRED_FILES_FIELD:
            if not required in files:
                print('%s is missing "%s"' % (folder, required))
                exit(1)
    file_params = str(num_people) + 'p'
    # shrink and concatenate files
    timeseries, labels, person_len, silence_indices, silence_indices_len = concat_files(folders)

    makeDir(os.getcwd() + '/cat_food')
    makeDir(os.getcwd() + '/cat_food/orange_kitten')
    makeDir(os.getcwd() + '/cat_food/orange_kitten/' + file_params)
    # np.savetxt('silence_indices_orangekitten_' + file_params + '.csv', silence_indices, fmt='%d', delimiter=',')
    # np.savetxt('silence_indices_len_orangekitten_' + file_params + '.csv', silence_indices_len, fmt='%d', delimiter=',')

    np.savetxt('cat_food/orange_kitten/'+file_params+'/labels_orangekitten_' + file_params + '.csv', labels, fmt='%f', delimiter=',')
    np.savetxt('cat_food/orange_kitten/'+file_params+'/person_len_orangekitten_' + file_params + '.csv', person_len, fmt='%d', delimiter=',')

    # Whether extract all features
    print('Extracting features...')

    raw_features = extract_features(timeseries, column_id='id', column_sort='time',default_fc_parameters=EfficientFCParameters())
    raw_features.to_csv('cat_food/orange_kitten/'+file_params+'/features_all_orangekitten_' + file_params + '.csv', index=True, header=True)

    raw_features.dropna(axis=1, inplace=True) # remove columns with NaN
    extracted_features = select_features(raw_features, labels)
    extracted_features.to_csv('cat_food/orange_kitten/'+file_params+'/features_select_orangekitten_' + file_params + '.csv', index=True, header=True)

    # print(extracted_features)
    # print(extracted_features_balanced)

    np.savetxt('cat_food/orange_kitten/'+file_params+'/labels_orangekitten_' + file_params + '.csv', labels, fmt='%f', delimiter=',')
    np.savetxt('cat_food/orange_kitten/'+file_params+'/person_len_orangekitten_' + file_params + '.csv', person_len, fmt='%d', delimiter=',')

    # print(person_len)
    # print(person_len_balanced)

    if ONLY_GET_FEATURES:
        return 0

    scores_avg_rows = []
    # 2 stage cross validation
    # Choose the number of output features from selection (from big to small)
    feature_test = [60, 55, 50, 45, 40, 35, 30, 25, 20, 15, 10, 5]
    for num in feature_test:
        # Use rfe method to select features from balanced features
        extracted_features = rfe_select(extracted_features, labels, num, extracted_features,estimator=clf)
        scores,  scores_avg, ypred = two_stage_crossval(extracted_features,
                                                          pd.Series(labels),
                                                          [],
                                                          pd.Series([]), None,
                                                          None,
                                                          person_len, [],
                                                          silence_indices,
                                                          [],
                                                          silence_indices_len,
                                                          [],
                                                          num_people, 0.5,
                                                          TIME_WINDOW, SELECT_WEIGHT,
                                                          BALANCE_DATA_TRAIN,
                                                          BALANCE_DATA_TEST, LAB_DATA,REGRESSION,clf)
        # print(scores_avg)
        # print(ypred)
        pd.DataFrame(ypred).T.to_csv('result/mouthfultimes/ypred_'+str(num)+'.csv', index=False)
        extracted_features.to_csv('result/mouthfultimes/features_' + str(num) + '.csv')
        scores_avg_rows.append([num] + [scores_avg] + scores)




    scores_avg_rows = pd.DataFrame(scores_avg_rows)
    print(scores_avg_rows)
    file_params = str(num_people) + 'p'
    columns = ['feature_num', 'avg_score']
    for i in range(len(scores)):
        columns.append('score'+str(i))
    scores_avg_rows.columns = columns
    scores_avg_rows.to_csv('result/mouthfultimes/results_crossv_avg_' + file_params + '.csv', index=False)




def find_others_indices(timeseries, labels, windowsize):
    # calculate variance of silence data
    start = 0
    end = windowsize
    feature1 = []


    for i in range(len(timeseries) // windowsize):
        feature1.append(np.var(timeseries[start:end]))

        start = end
        end += windowsize

    # calculate variance and average
    feature1 = np.asarray(feature1)

    avg1 = np.loadtxt('threshold.txt')
    all_obvious_others = np.where(feature1 < avg1)
    return all_obvious_others


# return np.intersect1d(all_obvious_others, others_indices)


def concat_files(folders):
    all_data = []
    all_label = []
    person_len = []
    all_silence_indices = []
    silence_indices_len = []
    timeseries_lab=[]
    timeseries_list=[]
    timeseries_lab_list=[]
    for folder in folders:
        person_data = []
        person_label = []
        person_data = combine(folder, ['data.csv'], COLLECTION_RATE, SAMPLING_RATE)
        person_data = RMS(person_data)

        with open(os.path.join(folder, 'labels_chewnumber_1s.csv'), 'r') as datafile:
            print(os.path.join(folder, 'labels_chewnumber_1s.csv'))
            for row in csv.reader(datafile, delimiter=','):
                person_label.append(row)
        for i in range(len(person_label)):
            person_label[i] = float(person_label[i][0])
        # person_data_balanced, person_label_balanced = balance_data_generate(person_data, person_label, SAMPLING_RATE)
        time_window_label = 60
        person_label = merge_label(person_label, time_window_label, time_window_step=time_window_label)


        # person_data = preprocessing.robust_scale(person_data, axis=0, with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0), copy=True)
        # person_data_balanced = preprocessing.robust_scale(person_data_balanced, axis=0, with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0), copy=True)
        # silence_indices = find_others_indices(person_data, person_label, int(SAMPLING_RATE * time_window_label))[0]
        print('Converting data...')

        samples_per_window = int(SAMPLING_RATE * time_window_label)
        samples_per_step = int(SAMPLING_RATE)
        timeseries = sw_convert(person_data, samples_per_window, samples_per_window, use_emg=USE_EMG)

        person_len.append(int(len(person_label)))
        all_data.append(person_data)
        all_label.append(person_label)
        # all_silence_indices.append(silence_indices)
        # silence_indices_len.append(len(silence_indices))
        timeseries_list.append(timeseries)
        timeseries_lab_list.append(timeseries_lab)


    all_data = np.concatenate(all_data)
    all_label = np.concatenate(all_label)
    # all_silence_indices = np.concatenate(all_silence_indices)
    timeseries = pd.concat(timeseries_list,axis=0,ignore_index=True)
    if LAB_DATA: timeseries_lab = pd.concat(timeseries_lab_list,axis=0,ignore_index=True)



    ids = []
    for i in range(len(timeseries)):
        if OPTIMIZATION_METHOD == 'mv':
            ids.append(i // windowsize + 1)
        else:
            ids.append(i // samples_per_window + 1)
    timeseries['id'] = ids
    timeseries['contact'] = preprocessing.robust_scale(timeseries['contact'], axis=0, with_centering=True, with_scaling=True,quantile_range=(25.0, 75.0), copy=True)


    return timeseries, all_label, person_len, all_silence_indices, silence_indices_len


def load_params():
    config = configparser.ConfigParser()
    config.read('config.ini')

    global REQUIRED_EAT_FILES
    REQUIRED_EAT_FILES = config['CONSTANTS']['required_eat_files'].split(',')
    global REQUIRED_EAT_FILES_CRISPY
    REQUIRED_EAT_FILES_CRISPY = config['CONSTANTS'][
        'required_eat_files_crispy'].split(',')
    global REQUIRED_OTHER_FILES
    REQUIRED_OTHER_FILES = config['CONSTANTS']['required_other_files'].split(
        ',')
    global ALL_REQUIRED_FILES
    ALL_REQUIRED_FILES = config['CONSTANTS']['all_required_files'].split(',')
    global ALL_REQUIRED_FILES_FIELD
    ALL_REQUIRED_FILES_FIELD = config['CONSTANTS']['all_required_files_field'].split(',')

    global DECIMAL_PLACE
    DECIMAL_PLACE = int(config['DATA']['decimal_place'])
    global BALANCE_DATA_TRAIN
    BALANCE_DATA_TRAIN = True if config['DATA']['balance_data_train'] == 'True' else False
    global BALANCE_DATA_TEST
    BALANCE_DATA_TEST = True if config['DATA']['balance_data_test'] == 'True' else False
    global LAB_DATA
    LAB_DATA = True if config['DATA']['lab_data'] == 'True' else False

    global COLLECTION_RATE
    COLLECTION_RATE = int(config['FEATURES']['collection_rate'])
    global SAMPLING_RATE
    SAMPLING_RATE = int(config['FEATURES']['sampling_rate'])
    global TIME_WINDOW
    TIME_WINDOW = int(config['FEATURES']['time_window'])
    global time_window_label
    time_window_label = int(config['FEATURES']['time_window_label'])

    global USE_EMG
    USE_EMG = True if config['FEATURES']['use_emg'] == 'True' else False
    global TEN_FEATURES
    TEN_FEATURES = True if config['FEATURES']['ten_features'] == 'True' else False
    global USE_OTHERS
    USE_OTHERS = True if config['FEATURES']['all_classes'] == 'True' else False

    global SELECT_WEIGHT
    SELECT_WEIGHT = True if config['FEATURES']['select_weight'] == 'True' else False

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


def merge_label(label, time_window_label, time_window_step):
    if time_window_label < 0:
        print('error')
        exit(1)
        return -1
    windows = []
    onewindow = []
    j = 0
    label_adjusted = []

    start = 0
    end = start + time_window_step
    while end <= len(label):
        for i in range(start, end):
            onewindow.append(label[i])
        windows.append(sum(onewindow))
        onewindow = []
        start += time_window_step
        end = start + time_window_label
    return windows

def RMS(data):
    # res = []
    # def window_rms(a,window_size):
    #     a2 = np.power(a, 2)
    #     window = np.ones(window_size) / float(window_size)
    #     return np.sqrt(np.convolve(a2, window, 'valid'))
    # for index,rms in enumerate(window_rms(data,100)):
    #     res.append(a[index]/rms)
    data_f =reject_outliers(data)
    data_p2 = np.power(data_f,2)
    rms = np.sqrt(np.mean(data_p2))
    data = [e/rms for e in data]
    return data

def reject_outliers(data, m=2):
    u = np.mean(data)
    s = np.std(data)
    filtered = [e for e in data if (u - m * s < e < u + m * s)]
    return filtered

# return the most common element of the list
def most_common(L):
  # get an iterable of (item, iterable) pairs
  SL = sorted((x, i) for i, x in enumerate(L))
  # print 'SL:', SL
  groups = itertools.groupby(SL, key=operator.itemgetter(0))
  # auxiliary function to get "quality" for an item
  def _auxfun(g):
    item, iterable = g
    count = 0
    min_index = len(L)
    for _, where in iterable:
      count += 1
      min_index = min(min_index, where)
    # print 'item %r, count %r, minind %r' % (item, count, min_index)
    return count, -min_index
  # pick the highest-count/earliest item
  return max(groups, key=_auxfun)[0]

def shrink(X, num):
    X_temp = []
    for i in range(len(X)):
        if (i % 2 == 0):
            X_temp.append(X[i])

    return X_temp

def makeDir(Path):
    # curPath=os.getcwd()
    # targetPath=curPath+os.path.sep+relativePath
    if not os.path.exists(Path):
        os.makedirs(Path)
    else:
        print('The Directory already exists！')

if __name__ == '__main__':
    main()
