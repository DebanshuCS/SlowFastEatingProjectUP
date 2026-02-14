#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import tsfresh
import configparser

import numpy as np
import pandas as pd

from combine import combine
from convert import convert
from convert import sw_convert
from highpass import highpass

from tsfresh import extract_features
from tsfresh import select_features
from tsfresh.utilities.dataframe_functions import impute
from tsfresh.feature_extraction import feature_calculators
from extractor import extract_10_features_rfe, extract_10_features_tsfresh

from sklearn.preprocessing import normalize

def main():
    if len(sys.argv) < 2:
        print('Usage: ./mantis_shrimp.py folder_name_1 folder_name_2 ...')
        exit(1)

    load_params()
    print('Using %d eating files' % (3 if USE_CRISPY_ONLY else 6))
    print('Is %susing emg' % ('NOT ' if not USE_EMG else ''))
    print('Does %sinclude others' % ('NOT ' if not ALSO_TRAIN_OTHERS else ''))

    folders = sys.argv[1:]
    # check if all files are present
    for folder in folders:
        files = os.listdir(folder)
        for required in ALL_REQUIRED_FILES:
            if not required in files:
                print('%s is missing "%s"' % (folder, required))
                exit(1)
    
    # shrink and concatenate files
    class_data = concat_files(folders)

    # filter low frequency noises
    filtered_data = []
    for data in class_data:
        # normalize function may be useful later
        # filtered_data.append(normalize(highpass(data, sampling_rate=SAMPLING_RATE, use_emg=USE_EMG), axis=0))
        filtered_data.append(highpass(data, sampling_rate=SAMPLING_RATE, use_emg=USE_EMG))

    del class_data                          # remove used

    timeseries = pd.DataFrame()           # converted, [DataFrame]
    labels = pd.Series()
    for index, data in enumerate(filtered_data):        # index ranges from 1 to 7
        if OPTIMIZATION_METHOD == 'mv':
            converted = convert(data, SAMPLING_RATE, use_emg=USE_EMG)
            labels = labels.append(pd.Series([index] * (len(converted) // windowsize)))
        else:
            samples_per_window = int(SAMPLING_RATE * (windowsize / 1000.0))
            samples_per_step = int(SAMPLING_RATE * (stepsize / 1000.0))
            converted = sw_convert(data, samples_per_window, samples_per_step, use_emg=USE_EMG)
            labels = labels.append(pd.Series([index] * (len(converted) // samples_per_window)))      # window_size is in ms

        timeseries = timeseries.append(converted)

    del filtered_data                       # remove unused

    # rename the features
    ids = []
    for i in range(len(timeseries)):
        if OPTIMIZATION_METHOD == 'mv':
            ids.append(i // windowsize + 1)
        else:
            ids.append(i // samples_per_window + 1)
    timeseries['id'] = ids

    # find indices of confident silence windows
    print('Finding silence...')
    contact = timeseries[timeseries.columns[2]]
    if OPTIMIZATION_METHOD == 'mv':
        silence_indices = find_others_indices(contact, labels, windowsize)
    else:
        silence_indices = find_others_indices(contact, labels, samples_per_window)
    np.savetxt('others_indices_train.csv', silence_indices, fmt='%d', delimiter=',')

    # extract features
    print('Extracting features...')
    if TEN_FEATURES:
        # extracted_features = extract_10_features_tsfresh(timeseries, samples_per_window)
        extracted_features = extract_10_features_rfe(timeseries, samples_per_window)
    else:
        extracted_features = extract_features(timeseries, column_id='id', column_sort='time')
    
    del timeseries                       # remove unused

    # account for potential miscommunication between workers and managers
    extracted_features.sort_index(0, inplace=True)

    # remove columns with NaN
    # extracted_features.dropna(axis=1, inplace=True)

    if len(extracted_features) > len(labels):
        extracted_features = extracted_features[:len(labels)]
    elif len(labels) > len(extracted_features):
        labels = labels[:len(extracted_features)]

    labels.index = range(0, len(labels))            # set index to requirement
    labels.to_csv('labels_train.csv', index=False)                   # save labels

    extracted_features.to_csv('features_extracted.csv')

    for feature in extracted_features.columns.values:
        if 'index' in feature:
            extracted_features.drop(feature, axis=1, inplace=True)

    extracted_features.reset_index(drop=True, inplace=True)
    labels.reset_index(drop=True, inplace=True)

    # filter irrelevant
    impute(extracted_features)
    features_filtered = select_features(extracted_features, labels)

    print(features_filtered)
    features_filtered.to_csv('features_train.csv')

def find_others_indices(timeseries, labels, windowsize):
    # calculate variance of silence data
    start = 0
    end = windowsize
    feature = []
    for i in range(len(timeseries) // windowsize):
        feature.append(feature_calculators.kurtosis(timeseries[start:end]))
        start = end
        end += windowsize

    # calculate variance and average
    feature = np.asarray(feature)
    silence_indices = np.where(labels > 0)      # non-eating
    avg = np.average(feature[silence_indices])

    with open('threshold.txt', 'w') as output:
        output.write(str(avg))
    print('Cut off threshold is %s' % avg)

    # find all silence labels that meet the requirement, ignore other labels
    all_indices_less_than_avg = np.where(feature < avg)
    return np.intersect1d(all_indices_less_than_avg, silence_indices)

def concat_files(folders):
    all_eat = []
    all_talk = []
    all_silence = []
    for folder in folders:
        # eat data
        all_eat += combine(folder, REQUIRED_EAT_FILES_CRISPY if USE_CRISPY_ONLY else REQUIRED_EAT_FILES, COLLECTION_RATE, SAMPLING_RATE)
        # talk data
        all_talk += combine(folder, ['talk.csv'], COLLECTION_RATE, SAMPLING_RATE)
        # silence data
        all_silence += combine(folder, ['silence.csv'], COLLECTION_RATE, SAMPLING_RATE)
    
    if DECIMAL_PLACE <= 7:
        all_eat = np.around(np.array(all_eat, dtype=np.float), decimals=DECIMAL_PLACE).tolist()
        all_talk = np.around(np.array(all_talk, dtype=np.float), decimals=DECIMAL_PLACE).tolist()
        all_silence = np.around(np.array(all_silence, dtype=np.float), decimals=DECIMAL_PLACE).tolist()

    if ALSO_TRAIN_OTHERS:
        all_drink = []
        all_dbreath = []
        all_cough = []
        all_sniffle = []
        all_laugh = []
        
        for folder in folders:
            all_drink += combine(folder, ['other_drink.csv'], COLLECTION_RATE, SAMPLING_RATE)
            all_dbreath += combine(folder, ['other_dbreath.csv'], COLLECTION_RATE, SAMPLING_RATE)
            all_cough += combine(folder, ['other_cough.csv'], COLLECTION_RATE, SAMPLING_RATE)
            all_sniffle += combine(folder, ['other_sniffle.csv'], COLLECTION_RATE, SAMPLING_RATE)
            all_laugh += combine(folder, ['other_laugh.csv'], COLLECTION_RATE, SAMPLING_RATE)
        
        if DECIMAL_PLACE <= 7:
            all_drink = np.around(np.array(all_drink, dtype=np.float), decimals=DECIMAL_PLACE).tolist()
            all_dbreath = np.around(np.array(all_dbreath, dtype=np.float), decimals=DECIMAL_PLACE).tolist()
            all_cough = np.around(np.array(all_cough, dtype=np.float), decimals=DECIMAL_PLACE).tolist()
            all_sniffle = np.around(np.array(all_sniffle, dtype=np.float), decimals=DECIMAL_PLACE).tolist()
            all_laugh = np.around(np.array(all_laugh, dtype=np.float), decimals=DECIMAL_PLACE).tolist()
            
        return [all_eat, all_talk, all_silence, all_drink, all_dbreath, all_cough, all_sniffle, all_laugh]
    else:
        return [all_eat, all_talk, all_silence]

def load_params():
    config = configparser.ConfigParser()
    config.read('config.ini')

    global REQUIRED_EAT_FILES
    REQUIRED_EAT_FILES = config['CONSTANTS']['required_eat_files'].split(',')
    global REQUIRED_EAT_FILES_CRISPY
    REQUIRED_EAT_FILES_CRISPY = config['CONSTANTS']['required_eat_files_crispy'].split(',')
    global REQUIRED_OTHER_FILES
    REQUIRED_OTHER_FILES = config['CONSTANTS']['required_other_files'].split(',')
    global ALL_REQUIRED_FILES
    ALL_REQUIRED_FILES = config['CONSTANTS']['all_required_files'].split(',')

    global DECIMAL_PLACE
    DECIMAL_PLACE = int(config['DATA']['decimal_place'])

    global COLLECTION_RATE
    COLLECTION_RATE = int(config['FEATURES']['collection_rate'])
    global SAMPLING_RATE
    SAMPLING_RATE = int(config['FEATURES']['sampling_rate'])
    global USE_CRISPY_ONLY
    USE_CRISPY_ONLY = True if int(config['FEATURES']['eat_file_number']) == 3 else False
    global ALSO_TRAIN_OTHERS
    ALSO_TRAIN_OTHERS = True if config['FEATURES']['all_classes'] == 'True' else False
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