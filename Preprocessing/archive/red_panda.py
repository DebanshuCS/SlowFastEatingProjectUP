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
from label_generator import generate_label
from two_stage_crossval import two_stage_crossval

from tsfresh import extract_features
from tsfresh.feature_extraction import feature_calculators

REQUIRED_EAT_FILES = None
REQUIRED_EAT_FILES_CRISPY = None
REQUIRED_OTHER_FILES = None
ALL_REQUIRED_FILES = None

OPTIMIZATION_METHOD = None

COLLECTION_RATE = None
SAMPLING_RATE = None
windowsize = None
stepsize = None

USE_EMG = False

def main():
    if len(sys.argv) < 3:
        print('Usage: ./giant_panda.py -option parameter_1 parameter_2 ... [labels]')
        exit(1)

    load_params()
    print('Is %susing emg' % ('NOT ' if not USE_EMG else ''))

    # partition`
    if sys.argv[1] == '-p' or sys.argv[1][1:].startswith('p'):
        partition(sys.argv[2:])
    # extract
    elif sys.argv[1] == '-e' or sys.argv[1][1:].startswith('e'):
        extract(sys.argv[2])
    # integrate
    elif sys.argv[1] == '-i' or sys.argv[1][1:].startswith('i'):
        integrate(sys.argv[2:len(sys.argv) - 3], sys.argv[len(sys.argv) - 3], sys.argv[len(sys.argv) - 2], int(sys.argv[len(sys.argv) - 1]))

def partition(folders):
    if not os.path.isdir('partition'):
        os.makedirs('partition')

    num_people = len(folders)
    for folder in folders:
        files = os.listdir(folder)
        for required in ALL_REQUIRED_FILES:
            if not required in files:
                print('%s is missing "%s"' % (folder, required))
                exit(1)

    _, labels = generate_label(num_people, windowsize, stepsize)
    labels = np.array(labels[0].tolist())

    # shrink and concatenate files
    class_data = concat_files(folders)

    # filter low frequency noises
    filtered_data = highpass(class_data)
    print('Finished filtering...')

    del class_data                          # remove unused

    if OPTIMIZATION_METHOD == 'mv':
        timeseries = convert(filtered_data, SAMPLING_RATE, use_emg=USE_EMG)
    else:
        samples_per_window = int(SAMPLING_RATE * (windowsize / 1000.0))
        samples_per_step = int(SAMPLING_RATE * (stepsize / 1000.0))
        timeseries = sw_convert(filtered_data, samples_per_window, samples_per_step, use_emg=USE_EMG)
    print('Finished converting...')

    del filtered_data

    ids = []
    for i in range(len(timeseries)):
        if OPTIMIZATION_METHOD == 'mv':
            ids.append(i // windowsize + 1)
        else:
            ids.append(i // samples_per_window + 1)
    timeseries['id'] = ids

    # find indices of confident silence windows
    contact = timeseries[timeseries.columns[2]]

    if OPTIMIZATION_METHOD == 'mv':
        silence_var_avg, silence_indices = find_silence_indices(contact, labels, windowsize)
    else:
        silence_var_avg, silence_indices = find_silence_indices(contact, labels, samples_per_window)
    print('Cut off threshold is %s' % silence_var_avg)

    file_params = str(num_people) + 'p_' + str(windowsize) + 'ms_' +  str(SAMPLING_RATE) + 'hz_'
    file_params += ('10bit' if DECIMAL_PLACE < 7 else '24bit')
    np.savetxt('partition/silence_indices.csv', silence_indices, fmt='%d', delimiter=',')
    np.savetxt('partition/labels.csv', labels, fmt='%d', delimiter=',')

    partition_length = (len(timeseries) + samples_per_window) // 10
    start = 0
    end = start + partition_length
    for i in range(9):
        to_save = timeseries.iloc[start:end]
        to_save.to_csv(os.path.join('./partition', 'partition_' + str(i + 1) + '.csv'), index=False)
        start = end
        end += partition_length
    last_to_save = timeseries.iloc[start:]
    last_to_save.to_csv(os.path.join('./partition', 'partition_10.csv'), index=False)

def extract(filename):
    print('One at a time')
    timeseries = pd.DataFrame.from_csv(filename, index_col=None)

    # extract features
    extracted_features = extract_features(timeseries, column_id='id', column_sort='time')

    # account for potential miscommunication between workers and managers
    extracted_features.sort_index(0, inplace=True)

    # remove index related features
    for feature in extracted_features.columns.values:
        if 'index' in feature:
            extracted_features.drop(feature, axis=1, inplace=True)

    print(extracted_features)

    extracted_features.to_csv('result_' + filename)

def integrate(parts, label_file, index_file, num_people):
    extracted_features = pd.DataFrame.from_csv(parts[0], index_col=None)
    for i in range(1, len(parts)):
        print('Combining part %s...' % (i))
        extracted_features += pd.DataFrame.from_csv(parts[i], index_col=None)

    scores = two_stage_crossval(extracted_features, pd.Series.from_csv(label_file), np.genfromtxt(index_file, delimiter=','), num_people)
    scores = pd.DataFrame(scores)
    scores.columns = ['accuracy', 'precision', 'recall']
    scores.to_csv('results_crossv_2stage.csv', index=False)

def find_silence_indices(timeseries, labels, windowsize):
    # calculate variance of silence data
    start = 0
    end = windowsize
    variance = []
    for i in range(len(timeseries) // windowsize):
        variance.append(feature_calculators.variance(timeseries[start:end]))
        start = end
        end += windowsize

    # calculate variance and average
    variance = np.asarray(variance)
    silence_indices = np.where(labels == 2)
    avg = np.average(variance[silence_indices])

    # find all silence labels that meet the requirement, ignore other labels
    all_indices_less_than_avg = np.where(variance < avg)
    return avg, np.intersect1d(all_indices_less_than_avg, silence_indices)

def concat_files(folders):
    all_data = []
    for folder in folders:
        # eat data
        all_data += combine(folder, REQUIRED_EAT_FILES, COLLECTION_RATE, SAMPLING_RATE)
        # talk data
        # all_data += combine(folder, ['talk.csv'], COLLECTION_RATE, SAMPLING_RATE)
        all_data += combine(folder, ['talk.csv'] + REQUIRED_OTHER_FILES, COLLECTION_RATE, SAMPLING_RATE)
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
