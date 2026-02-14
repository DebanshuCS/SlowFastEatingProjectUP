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
from two_stage_crossval_whiteKitten import two_stage_crossval_weight
from rfe_selector import rfe_select, balance_select
from balance_generator import balance_data_generate, balance_feature_generate
from sklearn.ensemble import RandomForestClassifier
from sklearn import linear_model
from sklearn import svm
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.neighbors import RadiusNeighborsRegressor,KNeighborsRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import DotProduct, WhiteKernel
from sklearn import tree
from sklearn import preprocessing

SessionNum = 52

PERSONALITY_flag = True

removePersonlist = [0,1,2,3,4]

def main(num_people=1):
    # To start half way
    makeDir(os.getcwd() + '/result')
    makeDir(os.getcwd() + '/result/kitten_scale/')

    load_params()

    file_params = str(num_people) + 'p'
    for i in range(6):
        raw_num_people = num_people

        extracted_features = pd.read_csv('cat_food/kitten_scale/'+file_params+'/food'+str(i)+'/features_all_scale_' + file_params + '.csv', index_col=0, header=0)
        added_features = pd.read_csv('cat_food/kitten_scale/' + file_params + '/food'+str(i)+'/acoustical_features_all_kitten_' + file_params + '.csv', index_col=0,header=0)

        person_profile = pd.read_csv('cat_food/kitten_scale/'+file_params+'/food'+str(i)+'/person_profile_' + file_params + '.csv',header=None)
        person_profile = [list(x.dropna()) for i,x in person_profile.iterrows()]
        person_profile = [[int(x) for x in suba] for suba in person_profile]

        labels = np.loadtxt('cat_food/kitten_scale/'+file_params+'/food'+str(i)+'/labels_scale_' + file_params + '.csv', dtype=float,
                        delimiter=',')

        person_len = np.loadtxt('cat_food/kitten_scale/'+file_params+'/food'+str(i)+'/person_len_scale_' + file_params + '.csv',
                            dtype=int, delimiter=',')

        raw_person_len = person_len

        extracted_features = pd.concat((added_features, extracted_features), axis=1)

        extracted_features, labels, person_len, num_session, person_profile = removePerson(removePersonlist, extracted_features, labels, person_len, SessionNum,person_profile)

        columns_copy = extracted_features.columns
        extracted_features = preprocessing.robust_scale(extracted_features, axis=0, with_centering=True, with_scaling=True,
                                                        quantile_range=(25.0, 75.0), copy=True)
        extracted_features = pd.DataFrame(extracted_features, columns=columns_copy)
        extracted_features.dropna(axis=1, inplace=True)
        # extracted_features = select_features(extracted_features,labels)

        two_stage_crossval_weight(person_profile,i,extracted_features,
                               pd.Series(labels),
                               person_len,
                               num_session, raw_num_people, raw_person_len, removePersonlist, 0.5,
                               TIME_WINDOW, SELECT_WEIGHT,
                               BALANCE_DATA_TRAIN,
                               BALANCE_DATA_TEST,PERSONALITY=PERSONALITY_flag)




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
def removePerson(removePersonlist,extracted_features_raw,labels_raw,person_len_raw, peopleNum,person_profile_raw):
    if len(removePersonlist) == 0:
        return extracted_features_raw,labels_raw,person_len_raw,peopleNum,person_profile_raw
    extracted_features = extracted_features_raw.copy()
    labels = labels_raw.copy()
    person_len = person_len_raw.copy()
    person_profile = person_profile_raw.copy()
    if len(removePersonlist) > peopleNum:
        exit('Length of the removePersonlist is longer than the people number')
        return extracted_features,labels,person_len,peopleNum,person_profile
    # peopleNum -= len(removePersonlist)
    idx = 0
    k = 0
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
    labels =labels[0:sum(person_len)]
    extracted_features = extracted_features.iloc[0:sum(person_len)]
    extracted_features.dropna(axis=1, inplace=True)

    person_profile_res = []
    for row in person_profile:
        new_row = list(set(row) - set(removePersonlist))
        if len(new_row) > 1:
            new_row = [ e - len(removePersonlist) for e in new_row]
            person_profile_res.append(new_row)

    return extracted_features, labels,person_len,peopleNum,person_profile_res

def eat_ratio_feature(peopleNum,removePersonlist=[]):
    if len(removePersonlist) > peopleNum:
        exit('Length of the removePersonlist is longer than the people number')
        return 0
    column = []
    sum_E = 0
    labels_E = np.loadtxt('labels_Eat_'+str(peopleNum)+'p.csv', dtype=float, delimiter=',')
    person_len_E = np.loadtxt('person_len_Eat_'+str(peopleNum)+'p.csv', dtype=int, delimiter=',')
    if removePersonlist != []:
        idx = 0
        k = 0
        for i in range(len(person_len_E)):
            if i in removePersonlist:
                idx += person_len_E[i]
                continue
            for j in range(person_len_E[i]):
                labels_E[k] = labels_E[idx]
                idx += 1
                k += 1
        person_len_E = np.delete(person_len_E, removePersonlist)
        labels_E = labels_E[0:sum(person_len_E)]

    for personLen in person_len_E:
        for index, row in enumerate(labels_E):
            if index % 60 == 59:
                if int(row) > 0: sum_E += 1
                column.append(sum_E)
                sum_E = 0
            else:
                if int(row) > 0 : sum_E += 1
            if index == int(personLen)-1:
                sum_E = 0
                break
    return column

def group_feature(num_people,person_len,labels):
    groups = []
    k = 0
    start = 0
    for i in range(num_people):
        for j in range(person_len[i]):
            mid= statistics.median(labels[start:start+person_len[i]])
            mean = statistics.mean(labels[start:start+person_len[i]])
            harmonic_mean = statistics.mean(labels[start:start + person_len[i]])
            groups.append(mid)
            k += 1

        if i == num_people - 1:
            while len(groups) < len(labels):
                mid = statistics.median(labels[start:start+person_len[i]])
                mean = statistics.mean(labels[start:start + person_len[i]])
                harmonic_mean = statistics.mean(labels[start:start + person_len[i]])
                groups.append(mid)
                k += 1

        start +=person_len[i]
    return groups
def mean_feature(features,feaures_for_mean,person_len):
    start = 0
    for feature_name in feaures_for_mean:
        column = []
        for i in range(len(person_len)):
            feature_clip = features[feature_name].iloc[start: start+person_len[i]]
            column += [statistics.mean(feature_clip)]*person_len[i]
        features[feature_name+'_mean'] = column


def robust_scale_personalize(raw_features,person_len):
    extracted_features = raw_features.copy()
    columns_copy = extracted_features.columns
    start = 0
    features_res = preprocessing.robust_scale(extracted_features.iloc[start:start+person_len[0]], axis=0, with_centering=True, with_scaling=True,quantile_range=(25.0, 75.0), copy=True)
    for i in range(len(person_len)):
        if i==0 : continue
        features_res = np.vstack((features_res,preprocessing.robust_scale(extracted_features.iloc[start:start+person_len[i]], axis=0, with_centering=True, with_scaling=True,quantile_range=(25.0, 75.0), copy=True)))
        start += person_len[i]
    return pd.DataFrame(features_res,columns = columns_copy)

# Create the Directory
def makeDir(Path):
    # curPath=os.getcwd()
    # targetPath=curPath+os.path.sep+relativePath
    if not os.path.exists(Path):
        os.makedirs(Path)
    else:
        print('The Directory already exists！')


if __name__ == '__main__':

    main(SessionNum)
