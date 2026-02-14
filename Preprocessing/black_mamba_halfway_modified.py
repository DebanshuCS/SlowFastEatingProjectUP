#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import configparser

import csv
import numpy as np
import pandas as pd
from tsfresh import select_features

from two_stage_crossval_black_modified import two_stage_crossval
from rfe_selector import rfe_select, balance_select
from balance_generator import balance_data_generate, balance_feature_generate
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


def main(num_people=1):
    # To start half way

    makeDir(os.getcwd() + '/result')
    load_params()

    extracted_features = pd.read_csv('features_all_' + str(num_people) + 'p.csv', index_col=0, header=0)
    # extracted_features_balanced = pd.read_csv('features_all_crossv_balanced_'+str(num_people)+'p.csv', index_col=0,header=0)
    silence_indices = np.loadtxt('silence_indices_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')
    # silence_indices_balanced = np.loadtxt('silence_indices_balance_' + str(num_people) + 'p.csv', dtype=int,delimiter=',')
    silence_indices_len = np.loadtxt('silence_indices_len_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')
    # silence_indices_balanced_len = np.loadtxt('silence_indices_balance_len_' + str(num_people) + 'p.csv', dtype=int,delimiter=',')

    labels = np.loadtxt('labels_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')
    # balance_label = np.loadtxt('labels_balanced_'+str(num_people)+'p.csv', dtype=int, delimiter=',')
    person_len = np.loadtxt('person_len_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')
    # person_len_balanced = np.loadtxt('person_len_balanced_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')
    # extracted_features_balanced, balance_label = balance_feature_generate(extracted_features, labels)

    labels_eat = [0] * len(labels)
    for i, item in enumerate(labels):
        if item > 0:
            labels_eat[i] = 1
    labels = np.array(labels_eat)

    extracted_features.dropna(axis=1, inplace=True)
    extracted_features = select_features(extracted_features, labels)
    # 2 stage cross validation
    # Choose the number of output features from selection (from big to small)
    feature_test = [60, 55, 50, 45, 40, 35, 30, 25, 20, 15, 10, 5]



    for num in feature_test:
        # Use rfe method to select features from balanced features
        # extracted_features_balanced = rfe_select(extracted_features_balanced, balance_label, num, extracted_features)
        # Select the rest features according the feature names of balanced features
        # extracted_features = balance_select(extracted_features_balanced, extracted_features)
        extracted_features = rfe_select(extracted_features, labels, num, extracted_features)
        extracted_features_balanced = []
        balance_label = []
        person_len_balanced =[]
        silence_indices_balanced = []
        silence_indices_balanced_len = []
        scores, scores_ad, scores_avg, ypred, ypre_ad, ytest = two_stage_crossval(extracted_features,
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
                                                                                      BALANCE_DATA_TEST, LAB_DATA, False)

        scores = pd.DataFrame(scores)
        file_params = str(num_people) + 'p'
        print(scores)
        scores.columns = ['accuracy', 'precision', 'recall', 'f1_score']
        # scores.to_csv('results_crossv_' + file_params + '_2stage.csv', index=False)
        scores.to_csv('result/results_crossv_' + file_params + '_' + str(num) + '.csv', index=False)

        # scores_ad = pd.DataFrame(scores_ad)
        # scores_ad.columns = ['accuracy', 'precision', 'recall', 'weighted_accuracy', 'f1_score']
        # scores_ad.to_csv('result/results_ad_crossv_' + file_params + '_' + str(num) + '.csv', index=False)

        # scores_avg = pd.DataFrame(scores_avg)
        # scores_avg.columns = ['accuracy', 'precision', 'recall', 'weighted_accuracy', 'f1_score']
        # scores_avg.to_csv('result/results_avg_crossv_' + file_params + '_' + str(num) + '.csv', index=False)

    ypred_temp = []
    for i in range(len(ypred)):
        for j in range(len(ypred[i])):
            ypred_temp.append(ypred[i][j])

    # ypred_ad_temp = []
    # for i in range(len(ypre_ad)):
    #     for j in range(len(ypre_ad[i])):
    #         ypred_ad_temp.append(ypre_ad[i][j])

    ytest_temp = []
    for i in range(len(ytest)):
        for j in range(len(ytest[i])):
            ytest_temp.append(ytest[i][j])

    ypred_write = [[0 for col in range(1)] for row in range(len(ypred_temp))]
    for ind, row in enumerate(ypred_temp):
        ypred_write[ind][0] = ypred_temp[ind]
    with open('result/ypred_' + file_params + '.csv', 'w') as csvfile:
        writer = csv.writer(csvfile, lineterminator='\n')
        writer.writerows(ypred_write)
    csvfile.close()

    # ypred_write_ad = [[0 for col in range(1)] for row in range(len(ypred_ad_temp))]
    # for ind, row in enumerate(ypred_ad_temp):
    #     ypred_write_ad[ind][0] = ypred_ad_temp[ind]
    # with open('result/ypred_ad_' + file_params + '.csv', 'w') as csvfile:
    #     writer = csv.writer(csvfile, lineterminator='\n')
    #     writer.writerows(ypred_write_ad)
    # csvfile.close()

    ytest_write = [[0 for col in range(1)] for row in range(len(ytest_temp))]
    for ind, row in enumerate(ytest_temp):
        ytest_write[ind][0] = ytest_temp[ind]
    with open('result/ytest_' + file_params + '.csv', 'w') as csvfile:
        writer = csv.writer(csvfile, lineterminator='\n')
        writer.writerows(ytest_write)
    csvfile.close()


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


def makeDir(Path):
    # curPath=os.getcwd()
    # targetPath=curPath+os.path.sep+relativePath
    if not os.path.exists(Path):
        os.makedirs(Path)
    else:
        print('路径已经存在！')


if __name__ == '__main__':
    peopleNum = 3
    main(peopleNum)
