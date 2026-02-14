#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import configparser

import csv
import numpy as np
import pandas as pd

from combine import combine
from convert import *
from highpass import highpass
from two_stage_crossval_ragdoll import two_stage_crossval
from extractor import extract_10_features_rfe, extract_10_features_tsfresh

from tqdm import tqdm
from tsfresh.feature_extraction import EfficientFCParameters
from tsfresh import extract_features
from tsfresh.feature_extraction import feature_calculators
from tsfresh import select_features
from sklearn.preprocessing import normalize
from sklearn import preprocessing
from balance_generator import balance_data_generate
from rfe_selector import rfe_select, balance_select
from sklearn.ensemble import RandomForestClassifier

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


REGRESSION = True
ONLY_CHEW = True



def main():
    if len(sys.argv) < 2:
        print('Usage: ./black_Mamba.py folder_name_1 folder_name_2 ...')
        exit(1)

    load_params()
    print('Is %susing emg' % ('NOT ' if not USE_EMG else ''))
    print('Is %susing others' % ('NOT ' if not USE_OTHERS else ''))

    folders = sys.argv[1:]

    num_people = len(folders)
    labels = []
    data = []
    lab_label =[]
    for folder in folders:
        files = os.listdir(folder)
        for required in ALL_REQUIRED_FILES_FIELD:
            if not required in files:
                print('%s is missing "%s"' % (folder, required))
                exit(1)
    file_params = str(num_people) + 'p'
    # shrink and concatenate files
    timeseries,timeseries_balanced,timeseries_lab,class_data, labels, balance_data, balance_label, person_len, person_len_balanced, silence_indices, silence_indices_balanced, silence_indices_len, silence_indices_balanced_len = concat_files(
        folders)


    np.savetxt('silence_indices_' + file_params + '.csv', silence_indices, fmt='%d', delimiter=',')
    np.savetxt('silence_indices_balance_' + file_params + '.csv', silence_indices_balanced, fmt='%d', delimiter=',')
    np.savetxt('silence_indices_len_' + file_params + '.csv', silence_indices_len, fmt='%d', delimiter=',')
    np.savetxt('silence_indices_balance_len_' + file_params + '.csv', silence_indices_balanced_len, fmt='%d',
               delimiter=',')

    samples_per_window = int(SAMPLING_RATE * time_window_label)
    samples_per_step = int(SAMPLING_RATE * time_window_label)



    # Whether extract all features
    print('Extracting features...')
    raw_features = extract_features(timeseries, column_id='id', column_sort='time',default_fc_parameters=EfficientFCParameters())



    raw_features.to_csv('features_all_chewtimes_' + file_params + '.csv', index=True, header=True)

    np.savetxt('labels_chewtimes_' + file_params + '.csv', labels, fmt='%d', delimiter=',')
    # np.savetxt('labels_balanced_' + file_params + '.csv', balance_label, fmt='%d', delimiter=',')
    np.savetxt('person_len_chewtimes_' + file_params + '.csv', person_len, fmt='%d', delimiter=',')
    # np.savetxt('person_len_balanced_' + file_params + '.csv', person_len_balanced, fmt='%d', delimiter=',')


    if ONLY_CHEW: # label 0 means no-chewing
        k = 0
        index = 0
        for i in range(num_people):
            person_length =0
            for j in range(person_len[i]):
                if labels[index] != 0:
                    labels[k] = labels[index]
                    raw_features.iloc[k] = raw_features.iloc[index]
                    k +=1
                    person_length += 1
                index += 1
            person_len[i] = person_length
        labels = labels[0:sum(person_len)]
        extracted_features = raw_features.iloc[0:sum(person_len)]
        extracted_features.dropna(axis=1, inplace=True)

    raw_features.dropna(axis=1, inplace=True)  # remove columns with NaN
    extracted_features = select_features(raw_features, labels)
    # print(person_len)
    # print(person_len_balanced)

    scores_rows = []
    # 2 stage cross validation
    # Choose the number of output features from selection (from big to small)
    feature_test = [60, 55, 50, 45, 40, 35, 30, 25, 20, 15, 10, 5]
    for num in feature_test:
        # Use rfe method to select features from balanced features
        extracted_features = rfe_select(extracted_features, labels, num, extracted_features)
        extracted_features_balanced = []
        balance_label = []
        person_len_balanced = []
        silence_indices_balanced = []
        silence_indices_balanced_len = []
        scores, ypred, ytest = two_stage_crossval(extracted_features,
                                                  pd.Series(labels),
                                                  extracted_features_balanced,
                                                  pd.Series(balance_label), None,
                                                  None,
                                                  person_len, person_len_balanced,
                                                  silence_indices,
                                                  silence_indices_balanced,
                                                  silence_indices_len,
                                                  silence_indices_balanced_len,
                                                  num_people, 0.5,
                                                  TIME_WINDOW, SELECT_WEIGHT,
                                                  BALANCE_DATA_TRAIN,
                                                  BALANCE_DATA_TEST, LAB_DATA,REGRESSION=True)
        print([num] + scores)
        print(ypred)
        pd.DataFrame(ypred).to_csv('result/ypred_' + str(num) + '.csv')
        pd.DataFrame(extracted_features).to_csv('result/features_' + str(num) + '.csv')
        scores_rows.append([num] + scores)

    scores_rows = pd.DataFrame(scores_rows)
    print(scores_rows)
    file_params = str(num_people) + 'p'
    scores_rows.columns = ['feature_num', 'score']
    scores_rows.to_csv('result/results_crossv_' + file_params + '.csv', index=False)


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



def concat_files(folders):
    all_data = []
    all_label = []
    all_data_balanced = []
    all_label_balanced = []
    person_len = []
    person_len_balanced = []
    all_silence_indices = []
    all_silence_indices_balanced = []
    all_raw_person_label = []
    silence_indices_len = []
    silence_indices_balanced_len = []
    timeseries=[]
    timeseries_balanced=[]
    timeseries_lab=[]
    timeseries_list=[]
    timeseries_balanced_list=[]
    timeseries_lab_list=[]
    for folder in folders:
        person_data = []
        raw_person_label = []
        person_label = []
        person_data_balanced = []
        person_label_balanced = []
        person_data += combine(folder, ['data.csv'], COLLECTION_RATE, SAMPLING_RATE)
        with open(os.path.join(folder, 'labels_1s.csv'), 'r') as datafile:
            print(os.path.join(folder, 'labels_1s.csv'))
            for row in csv.reader(datafile, delimiter=','):
                raw_person_label.append(row)
        for i in range(len(raw_person_label)):
            person_label.append(int(raw_person_label[i][0]))
        person_data_balanced, person_label_balanced = balance_data_generate(person_data, person_label)
        # person_label = merge_label(person_label, time_window_label, 0)
        # person_label_balanced = merge_label(person_label_balanced, time_window_label, 0)

        person_data = preprocessing.robust_scale(person_data, axis=0, with_centering=True, with_scaling=True,
                                                 quantile_range=(25.0, 75.0), copy=True)
        person_data_balanced = preprocessing.robust_scale(person_data_balanced, axis=0, with_centering=True,
                                                          with_scaling=True, quantile_range=(25.0, 75.0), copy=True)
        silence_indices = find_others_indices(person_data, person_label, int(SAMPLING_RATE * time_window_label))[0]
        silence_indices_balanced = \
            find_others_indices(person_data_balanced, person_label_balanced, int(SAMPLING_RATE * time_window_label))[0]
        # print('Converting data...')
        # if OPTIMIZATION_METHOD == 'mv':
        #     timeseries = convert(person_data, SAMPLING_RATE, use_emg=USE_EMG)
        # else:
        #     samples_per_window = int(SAMPLING_RATE * time_window_label)
        #     samples_per_step = int(SAMPLING_RATE * time_window_label)
        #     timeseries = chew_convert(person_data, samples_per_window, raw_person_label)
        #     timeseries_balanced = sw_convert(person_data_balanced, samples_per_window, samples_per_step)

        if DECIMAL_PLACE <= 7:
            person_data = np.around(np.array(person_data, dtype=np.float), decimals=DECIMAL_PLACE).tolist()
            person_data_balanced = np.around(np.array(person_data_balanced, dtype=np.float),
                                             decimals=DECIMAL_PLACE).tolist()
        person_len.append(int(len(person_label)))
        person_len_balanced.append(int(len(person_label_balanced)))
        all_data.append(person_data)
        all_label.append(person_label)
        all_data_balanced.append(person_data_balanced)
        all_label_balanced.append(person_label_balanced)
        all_silence_indices.append(silence_indices)
        all_silence_indices_balanced.append(silence_indices_balanced)
        all_raw_person_label.append(raw_person_label)
        silence_indices_len.append(len(silence_indices))
        silence_indices_balanced_len.append(len(silence_indices_balanced))


    ids = []
    step = 0
    # for index,tuple in enumerate(timeseries_list):
    #     for i in range(len(tuple)):
    #         tuple['id'] += step
    #     step += row.at[len(tuple)-1, 'id']



    all_data = np.concatenate(all_data)
    all_label = np.concatenate(all_label)
    all_data_balanced = np.concatenate(all_data_balanced)
    all_label_balanced = np.concatenate(all_label_balanced)
    all_silence_indices = np.concatenate(all_silence_indices)
    all_silence_indices_balanced = np.concatenate(all_silence_indices_balanced)
    # timeseries = pd.concat(timeseries_list,axis=0,ignore_index=True)
    # timeseries_balanced = pd.concat(timeseries_balanced_list,axis=0,ignore_index=True)
    print('Converting data...')
    all_raw_person_label = np.concatenate(all_raw_person_label)
    if OPTIMIZATION_METHOD == 'mv':
        timeseries = convert(person_data, SAMPLING_RATE, use_emg=USE_EMG)
    else:
        samples_per_window = SAMPLING_RATE
        samples_per_step = SAMPLING_RATE
        timeseries = chew_convert(all_data, samples_per_window, all_raw_person_label)
        timeseries_balanced = sw_convert(all_data_balanced, samples_per_window, samples_per_step)
    return timeseries,timeseries_balanced,timeseries_lab,all_data, all_label, all_data_balanced, all_label_balanced, person_len, person_len_balanced, all_silence_indices, all_silence_indices_balanced, silence_indices_len, silence_indices_balanced_len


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


def merge_label(label, time_window_label, rate):
    if time_window_label < 0:
        print('error')
        exit(1)
    else:
        window = [[]]
        i = 1
        j = 0
        count = 0
        rate_num = time_window_label * rate
        label_adjusted = []
        for i in range(len(label)):
            if (i + 1) % time_window_label == 0:
                j = j + 1
                window.append([])
            window[j].append(label[i])
        for i in range(j):
            for k in range(len(window[i])):
                if window[i][k] == 0:
                    count = count + 1
            if count > rate_num:
                count = 0
                label_adjusted.append(0)
            else:
                count = 0
                label_adjusted.append(1)

    return label_adjusted


def shrink(X, num):
    X_temp = []
    for i in range(len(X)):
        if (i % 2 == 0):
            X_temp.append(X[i])

    return X_temp


if __name__ == '__main__':
    main()
