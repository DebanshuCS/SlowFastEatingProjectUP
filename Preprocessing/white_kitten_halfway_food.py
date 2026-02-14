#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import configparser
from balance_generator import balance_generate
import csv
import numpy as np
import pandas as pd
from tsfresh import select_features
from two_stage_crossval_whiteKitten import two_stage_crossval,two_stage_crossval_food
from rfe_selector import rfe_select, balance_select
from balance_generator import balance_data_generate, balance_feature_generate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn import linear_model, tree, ensemble, neighbors, svm, gaussian_process, neural_network, ensemble, \
    naive_bayes, discriminant_analysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.multiclass import unique_labels
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors.nearest_centroid import NearestCentroid
from sklearn import neighbors
from sklearn import preprocessing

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

removePersonlist = []


# ! If you want to adjust the food type order, not only to adjust <foodSession>, BUT ALSO to adjust the <get_avg_scores_aux>

def main(num_people=1):
    # To start half way

    makeDir(os.getcwd() + '/result')
    load_params()

    file_params = str(num_people) + 'p'
    added_features = pd.read_csv('cat_food/kitten/'+file_params+'/acoustical_features_all_kitten_' + str(num_people) + 'p.csv', index_col=0, header=0)
    extracted_features = pd.read_csv('cat_food/kitten/'+file_params+'/features_all_kitten_' + str(num_people) + 'p.csv', index_col=0, header=0)
    silence_indices = np.loadtxt('cat_food/kitten/'+file_params+'/silence_indices_kitten_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')
    silence_indices_len = np.loadtxt('cat_food/kitten/'+file_params+'/silence_indices_len_kitten_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')

    labels = np.loadtxt('cat_food/kitten/'+file_params+'/labels_kitten_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')
    labels_chewnumber = np.loadtxt('cat_food/kitten/'+file_params+'/labels_chewnumber_kitten_' + str(num_people) + 'p.csv', dtype=float, delimiter=',')
    person_len = np.loadtxt('cat_food/kitten/'+file_params+'/person_len_kitten_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')

    raw_num_people = num_people
    raw_person_len = person_len

    extracted_features = added_features#pd.concat((added_features,extracted_features), axis=1)
    # extracted_features =added_features

    extracted_features,labels,labels_chewnumber,person_len, silence_indices, silence_indices_len, num_people = removePerson(removePersonlist, extracted_features, labels,labels_chewnumber,person_len,silence_indices,silence_indices_len,peopleNum)

    columns_copy = extracted_features.columns
    extracted_features = preprocessing.robust_scale(extracted_features, axis=0, with_centering=True, with_scaling=True,quantile_range=(25.0, 75.0), copy=True)
    # extracted_features = preprocessing.normalize(extracted_features,norm='l1')
    extracted_features =pd.DataFrame(extracted_features,columns = columns_copy)
    extracted_features.dropna(axis=1, inplace=True)
    # extracted_features = select_features(extracted_features,labels)


    two_stage_crossval_food(extracted_features,
                      pd.Series(labels),
                      person_len,num_people,raw_num_people,raw_person_len,removePersonlist, 0.5,
                      TIME_WINDOW, SELECT_WEIGHT,
                      BALANCE_DATA_TRAIN,
                      BALANCE_DATA_TEST, LAB_DATA, USE_RFE_FOR_FOOD= True,BALANCE_TRAIN = False)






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
def removePerson(removePersonlist,extracted_features_raw,labels,labels_chewnumber,person_len, silence_indicies, silence_indicies_len, peopleNum):
    extracted_features = extracted_features_raw.copy()
    if len(removePersonlist) > peopleNum:
        exit('Length of the removePersonlist is longer than the people number')
        return extracted_features,labels,labels_chewnumber,person_len,peopleNum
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
            labels_chewnumber[k] = labels_chewnumber[idx]
            extracted_features.iloc[k] = extracted_features.iloc[idx]
            idx += 1
            k += 1
    idx = 0
    k = 0
    for i in range(len(silence_indicies_len)):
        if i in removePersonlist:
            idx += silence_indicies_len[i]
            continue
        # print(k,idx)
        for j in range(silence_indicies_len[i]):
            silence_indicies[k] = silence_indicies[idx]
            idx += 1
            k += 1
    person_len = np.delete(person_len, removePersonlist)
    silence_indicies_len = np.delete(silence_indicies_len, removePersonlist)
    labels = labels[0:sum(person_len)]
    labels_chewnumber =labels_chewnumber[0:sum(person_len)]
    extracted_features = extracted_features.iloc[0:sum(person_len)]
    silence_indicies = silence_indicies[0:sum(silence_indicies_len)]
    extracted_features.dropna(axis=1, inplace=True)
    return extracted_features, labels, labels_chewnumber,person_len, silence_indicies, silence_indicies_len,peopleNum

def makeDir(Path):
    # curPath=os.getcwd()
    # targetPath=curPath+os.path.sep+relativePath
    if not os.path.exists(Path):
        os.makedirs(Path)
    else:
        print('The Directory already exists！')


if __name__ == '__main__':
    peopleNum = 5
    main(peopleNum)
