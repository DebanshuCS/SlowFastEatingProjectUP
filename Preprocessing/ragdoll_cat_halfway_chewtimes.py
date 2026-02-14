#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import configparser
import statistics

import csv
import numpy as np
import pandas as pd
from tsfresh import select_features
from two_stage_crossval_ragdoll import two_stage_crossval
from rfe_selector import rfe_select, balance_select
from balance_generator import balance_data_generate, balance_feature_generate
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



REGRESSION = True
ONLY_CHEW = True

clf = linear_model.Lasso(alpha=0.1)
# clf = linear_model.LassoLars(alpha=0.1)

def main(num_people=1):
    # To start half way

    makeDir(os.getcwd() + '/result')
    load_params()

    extracted_features = pd.read_csv('features_all_chewtimes_' + str(num_people) + 'p.csv', index_col=0, header=0)
    silence_indices = np.loadtxt('silence_indices_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')
    silence_indices_len = np.loadtxt('silence_indices_len_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')
    labels = np.loadtxt('labels_chewtimes_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')
    person_len = np.loadtxt('person_len_chewtimes_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')

    # extracted_features_balanced, balance_label = balance_feature_generate(extracted_features, labels)

    # extracted_features = pd.read_csv('features_all_kitten_' + str(num_people) + 'p.csv', index_col=0, header=0)
    # silence_indices = np.loadtxt('silence_indices_kitten_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')
    # silence_indices_len = np.loadtxt('silence_indices_len_kitten_' + str(num_people) + 'p.csv', dtype=int,delimiter=',')
    # labels = np.loadtxt('labels_chewnumber_kitten_' + str(num_people) + 'p.csv', dtype=float, delimiter=',')
    # person_len = np.loadtxt('person_len_kitten_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')

    # extracted_features = pd.read_csv('features_all_orangekitten_' + str(num_people) + 'p.csv', index_col=0, header=0)
    # silence_indices = np.loadtxt('silence_indices_orangekitten_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')
    # silence_indices_len = np.loadtxt('silence_indices_len_orangekitten_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')
    # labels = np.loadtxt('labels_orangekitten_' + str(num_people) + 'p.csv', dtype=float, delimiter=',')
    # person_len = np.loadtxt('person_len_orangekitten_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')

    if ONLY_CHEW: # label 0 means no-chewing
        k = 0
        index = 0
        for i in range(num_people):
            person_length =0
            for j in range(person_len[i]):
                if labels[index] != 0:
                    labels[k] = labels[index]
                    extracted_features.iloc[k] = extracted_features.iloc[index]
                    k +=1
                    person_length += 1
                index += 1
            person_len[i] = person_length
        labels = labels[0:sum(person_len)]
        extracted_features = extracted_features.iloc[0:sum(person_len)]
    extracted_features.dropna(axis=1, inplace=True)
    # extracted_features.dropna(axis=1, inplace=True)
    # extracted_features = select_features(extracted_features, labels)
    # print(extracted_features)
    extracted_features,labels,person_len,num_people = removePerson([1],extracted_features,labels,person_len,num_people)
    scores_avg_rows = []
    # 2 stage cross validation
    # Choose the number of output features from selection (from big to small)
    feature_test = [60, 55, 50, 45, 40, 35, 30, 25, 20, 15, 10, 5,4,3,2,1]
    for num in feature_test:
        # Use rfe method to select features from balanced features
        if REGRESSION:
            extracted_features = rfe_select(extracted_features, labels, num, extracted_features,estimator= clf)
            # column2 = group_feature(num_people, person_len, labels)
            # extracted_features['Group'] = column2
            # columns = pd.read_csv('result/features_' + str(num) + '.csv', index_col=0, header=0)
            # extracted_features = balance_select(columns,extracted_features)
        else:
            extracted_features = rfe_select(extracted_features, labels, num, extracted_features, estimator=RandomForestClassifier(n_estimators=100))
        extracted_features_balanced = []
        balance_label = []
        person_len_balanced =[]
        silence_indices_balanced = []
        silence_indices_balanced_len = []
        if REGRESSION:
            scores,  scores_avg, ypred = two_stage_crossval(extracted_features,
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
                                                              BALANCE_DATA_TEST, LAB_DATA,REGRESSION,clf)
            # print(scores_avg)
            # print(ypred)
            pd.DataFrame(ypred).T.to_csv('result/ypred_'+str(num)+'.csv', index=False,header=False)
            pd.DataFrame(extracted_features).to_csv('result/features_' + str(num) + '.csv')
            scores_avg_rows.append([num] + [scores_avg] + scores)
        else:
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
                                                      BALANCE_DATA_TEST, LAB_DATA,REGRESSION)
            scores = pd.DataFrame(scores)
            file_params = str(num_people) + 'p'
            # print(scores)
            scores.columns = ['accuracy', 'precision', 'recall', 'f1_score']
            # scores.to_csv('results_crossv_' + file_params + '_2stage.csv', index=False)
            scores.to_csv('result/results_crossv_' + file_params + '_' + str(num) + '.csv', index=False)


    if REGRESSION:
        scores_avg_rows = pd.DataFrame(scores_avg_rows)
        print(scores_avg_rows)
        file_params = str(num_people) + 'p'
        columns = ['feature_num', 'avg_score[R-score/MAE/MAE(AVG)/MSE/MSE(AVG)]']
        for i in range(len(scores)):
            columns.append('score'+str(i))
        scores_avg_rows.columns = columns
        scores_avg_rows.to_csv('result/results_crossv_chewnumber_' + file_params + '.csv', index=False)
    else:
        ypred_temp = []
        for i in range(len(ypred)):
            for j in range(len(ypred[i])):
                ypred_temp.append(ypred[i][j])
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

#removePersonlist should be like: [0,1,2,...]
def removePerson(removePersonlist,extracted_features,labels,person_len,peopleNum):
    if len(removePersonlist) > peopleNum:
        exit(1)
        return extracted_features,labels,person_len,peopleNum
    # peopleNum -= len(removePersonlist)
    idx = 0
    k=0
    for i in range(len(person_len)):
        if i in removePersonlist:
            idx += person_len[i]
            peopleNum -= 1
            continue
        # print(k,idx)
        for j in range(person_len[i]):
            labels[k] = labels[idx]
            extracted_features.iloc[k] = extracted_features.iloc[idx]
            idx += 1
            k += 1
    person_len = np.delete(person_len, removePersonlist)

    labels = labels[0:sum(person_len)]
    extracted_features = extracted_features.iloc[0:sum(person_len)]
    return extracted_features, labels, person_len, peopleNum

def group_feature(num_people,person_len,labels):
    groups = []
    k = 0
    start = 0
    labels_duration = np.loadtxt('labels_chewtimes_mouthful_duration_3p.csv', dtype=int, delimiter=',')
    labels_rate = []
    for i,j in np.stack((labels,labels_duration),axis=-1):
        labels_rate.append(i/j)
    for i in range(num_people):
        for j in range(person_len[i]):
            mid = statistics.median(labels_rate[start:start + person_len[i]])
            groups.append(labels[k]-mid*labels_duration[k])
            k += 1
        if i == num_people - 1:
            while len(groups) < len(labels):
                mid = statistics.median(labels_rate[start:start+person_len[i]])
                groups.append(labels[k]-mid*labels_duration[k])
                k += 1
        start +=person_len[i]
    return groups

def makeDir(Path):
    # curPath=os.getcwd()
    # targetPath=curPath+os.path.sep+relativePath
    if not os.path.exists(Path):
        os.makedirs(Path)
    else:
        print('The Directory already exists！')


if __name__ == '__main__':
    peopleNum = 3
    main(peopleNum)
