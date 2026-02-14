#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import configparser

import numpy as np
import pandas as pd

from combine import combine
from convert import convert, sw_convert
from highpass import highpass

from tsfresh import extract_features

REQUIRED_EAT_FILES = None
REQUIRED_EAT_FILES_CRISPY = None
REQUIRED_OTHER_FILES = None
ALL_REQUIRED_FILES = None

OPTIMIZATION_METHOD = None

DECIMAL_PLACE = None

COLLECTION_RATE = None
SAMPLING_RATE = None
windowsize = None
stepsize = None

USE_EMG = False

def main():
    if len(sys.argv) < 2:
        print('Usage: ./siberian_tiger.py folder_name_1 folder_name_2 ...')
        exit(1)
    
    load_params()
    print('Is %susing emg' % ('NOT ' if not USE_EMG else ''))

    folders = sys.argv[1:]
    for folder in folders:
        files = os.listdir(folder)
        for required in ALL_REQUIRED_FILES:
            if not required in files:
                print('%s is missing "%s"' % (folder, required))
                exit(1)
    
    # shrink and concatenate files
    class_data = concat_files(folders)

    # filter low frequency noises
    filtered_data = highpass(class_data, sampling_rate=SAMPLING_RATE)
    
    del class_data                          # remove unused

    if OPTIMIZATION_METHOD == 'mv':
        converted = convert(filtered_data, SAMPLING_RATE, use_emg=USE_EMG)
    else:
        samples_per_window = int(SAMPLING_RATE * (windowsize / 1000.0))
        samples_per_step = int(SAMPLING_RATE * (stepsize / 1000.0))
        converted = sw_convert(filtered_data, samples_per_window, samples_per_step, use_emg=USE_EMG)

    del filtered_data                       # remove unused

    ids = []
    for i in range(len(converted)):
        if OPTIMIZATION_METHOD == 'mv':
            ids.append(i // windowsize + 1)
        else:
            ids.append(i // samples_per_window + 1)
    converted['id'] = ids

    # extract features
    extracted_features = extract_features(converted, column_id='id', column_sort='time')

    # account for potential miscommunication between workers and managers
    extracted_features.sort_index(0, inplace=True)

    # remove columns with NaN
    # extracted_features.dropna(axis=1, inplace=True)

    # remove index related features
    for feature in extracted_features.columns.values:
        if 'index' in feature:
            extracted_features.drop(feature, axis=1, inplace=True)

    print(extracted_features)
    extracted_features.to_csv('features_extracted_crossv.csv')

def concat_files(folders):
    all_data = []
    for folder in folders:
        # eat data
        all_data += combine(folder, REQUIRED_EAT_FILES, COLLECTION_RATE, SAMPLING_RATE)
        # talk data
        all_data += combine(folder, ['talk.csv'], COLLECTION_RATE, SAMPLING_RATE)
        # all_data += combine(folder, ['talk.csv', 'other_cough.csv', 'other_laugh.csv'], COLLECTION_RATE, SAMPLING_RATE)
        # silence data
        all_data += combine(folder, ['silence.csv'], COLLECTION_RATE, SAMPLING_RATE)
        # all_data += combine(folder, ['silence.csv', 'other_drink.csv', 'other_dbreath.csv', 'other_sniffle.csv'], COLLECTION_RATE, SAMPLING_RATE)

        if DECIMAL_PLACE <= 7:
            all_data = np.around(np.array(all_data, dtype=np.float), decimals=DECIMAL_PLACE).tolist()
    
    return all_data
    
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

    global USE_EMG
    USE_EMG = True if config['FEATURES']['use_emg'] == 'True' else False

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