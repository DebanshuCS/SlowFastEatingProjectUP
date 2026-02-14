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
from two_stage_crossval_whiteKitten import two_stage_crossval,two_stage_crossval_food,two_stage_crossval_one_food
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

SessionNum = 54

RFE_FOR_FOOD_flag = True
BALANCE_TRAIN_flag = False
PERSONALITY_flag = False
No_Eat_flag = True
Confusion_Matrix_flag = True

removeSessionlist = [0,1,2,3,4,5,6,7,8,9]
FOOD_SESSION1= [1,2,3]
FOOD_SESSION2= [4,5,6]
# Todo: If you want to adjust the food type order, not only to adjust <foodSession>, BUT ALSO to adjust the <get_avg_scores_aux>

def main(num_people=1):
    # To start half way

    makeDir(os.getcwd() + '/result')
    load_params()

    file_params = str(num_people) + 'p'
    added_features = pd.read_csv('cat_food/kitten/'+file_params+'/acoustical_features_all_kitten_' + str(num_people) + 'p.csv', index_col=0, header=0)
    extracted_features = pd.read_csv('cat_food/kitten/'+file_params+'/features_all_kitten_' + str(num_people) + 'p.csv', index_col=0, header=0)
    silence_indices = np.loadtxt('cat_food/kitten/'+file_params+'/silence_indices_kitten_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')
    silence_indices_len = np.loadtxt('cat_food/kitten/'+file_params+'/silence_indices_len_kitten_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')

    session = np.loadtxt('cat_food/kitten/' + file_params + '/session.csv', dtype=int,delimiter=',')
    labels = np.loadtxt('cat_food/kitten/'+file_params+'/labels_kitten_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')
    person_len = np.loadtxt('cat_food/kitten/'+file_params+'/person_len_kitten_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')

    raw_num_people = num_people
    raw_person_len = person_len

    extracted_features = pd.concat((added_features,extracted_features), axis=1)
    # extracted_features =added_features

    person_profile_0 = pd.read_csv(
        'cat_food/kitten/' + file_params + '/person_profile_0_' + file_params + '.csv',
        header=None)
    person_profile_0 = [list(x.dropna()) for i, x in person_profile_0.iterrows()]
    person_profile_0 = [[int(x) for x in suba] for suba in person_profile_0]
    person_profile_1 = pd.read_csv(
        'cat_food/kitten/' + file_params + '/person_profile_1_' + file_params + '.csv',
        header=None)
    person_profile_1 = [list(x.dropna()) for i, x in person_profile_1.iterrows()]
    person_profile_1 = [[int(x) for x in suba] for suba in person_profile_1]

    extracted_features,labels,person_len, silence_indices, silence_indices_len, num_people,person_profile_0,person_profile_1 = removePerson(removeSessionlist, extracted_features, labels,person_len,silence_indices,silence_indices_len,SessionNum,person_profile_0,person_profile_1)
    session = np.delete(session, removeSessionlist)

    columns_copy = extracted_features.columns
    extracted_features = preprocessing.robust_scale(extracted_features, axis=0, with_centering=True, with_scaling=True,quantile_range=(25.0, 75.0), copy=True)
    extracted_features =pd.DataFrame(extracted_features,columns = columns_copy)
    extracted_features.dropna(axis=1, inplace=True)
    # extracted_features = select_features(extracted_features,labels)

    extracted_features,labels,person_len=foodtype_switch(extracted_features,labels,person_len,foodlist1=FOOD_SESSION1,foodlist2=FOOD_SESSION2)

    sessionlist0 = np.where(session == 0)[0]
    sessionlist1 = np.where(session == 1)[0]

    makeDir(os.getcwd() + '/result')
    makeDir(os.getcwd() + '/result/food')
    makeDir(os.getcwd() + '/result/food/'+str(len(sessionlist0))+'p')
    extracted_features_0,labels_0,person_len_0,silence_indices_0,silence_indices_len_0,num_people_0,person_profile_0,person_profile_1 = removePerson(sessionlist1, extracted_features, labels,person_len,silence_indices,silence_indices_len,num_people,person_profile_0,person_profile_1)
    two_stage_crossval_one_food(extracted_features_0,
                            pd.Series(labels_0),
                            person_len_0, num_people_0, raw_num_people, raw_person_len, removeSessionlist, 0.5,
                            TIME_WINDOW, SELECT_WEIGHT,
                            BALANCE_DATA_TRAIN,
                            BALANCE_DATA_TEST, LAB_DATA, USE_RFE_FOR_FOOD=RFE_FOR_FOOD_flag, BALANCE_TRAIN=BALANCE_TRAIN_flag, PERSONALITY=PERSONALITY_flag, No_Eat= No_Eat_flag,Confusion_Matrix= Confusion_Matrix_flag,person_profile=person_profile_0, session=1)
    makeDir(os.getcwd() + '/result')
    makeDir(os.getcwd() + '/result/food')
    makeDir(os.getcwd() + '/result/food/'+str(len(sessionlist1))+'p')
    extracted_features_1,labels_1,person_len_1,silence_indices_1,silence_indices_len_1,num_people_1,person_profile_0,person_profile_1 = removePerson(sessionlist0, extracted_features, labels,person_len,silence_indices,silence_indices_len,num_people,person_profile_0,person_profile_1)
    two_stage_crossval_one_food(extracted_features_1,
                                pd.Series(labels_1),
                                person_len_1, num_people_1, raw_num_people, raw_person_len, removeSessionlist, 0.5,
                                TIME_WINDOW, SELECT_WEIGHT,
                                BALANCE_DATA_TRAIN,
                                BALANCE_DATA_TEST, LAB_DATA, USE_RFE_FOR_FOOD=RFE_FOR_FOOD_flag, BALANCE_TRAIN=BALANCE_TRAIN_flag, PERSONALITY=PERSONALITY_flag, No_Eat= No_Eat_flag,Confusion_Matrix= Confusion_Matrix_flag,person_profile=person_profile_1, session=2)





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
def removePerson(removePersonlist,extracted_features_raw,labels_raw,person_len_raw, silence_indicies_raw, silence_indicies_len_raw, peopleNum,person_profile_0_raw,person_profile_1_raw):
    if len(removePersonlist) == 0:
        return extracted_features_raw,labels_raw,person_len_raw,peopleNum,person_profile_0_raw,person_profile_1_raw
    extracted_features = extracted_features_raw.copy()
    labels = labels_raw.copy()
    person_len = person_len_raw.copy()
    silence_indicies = silence_indicies_raw.copy()
    silence_indicies_len = silence_indicies_len_raw.copy()
    person_profile_0 = person_profile_0_raw.copy()
    person_profile_1 = person_profile_1_raw.copy()

    if len(removePersonlist) > peopleNum:
        exit('Length of the removePersonlist is longer than the people number')
        return extracted_features,labels,person_len,peopleNum,person_profile_0,person_profile_1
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
    extracted_features = extracted_features.iloc[0:sum(person_len)]
    silence_indicies = silence_indicies[0:sum(silence_indicies_len)]
    extracted_features.dropna(axis=1, inplace=True)

    person_profile_0_res = []
    for row in person_profile_0:
        new_row = list(set(row) - set(removePersonlist))
        if len(new_row) > 1:
            new_row = [ e - len(removePersonlist) for e in new_row]
            person_profile_0_res.append(new_row)
    person_profile_1_res = []
    for row in person_profile_1:
        new_row = list(set(row) - set(removePersonlist))
        if len(new_row) > 1:
            new_row = [ e - len(removePersonlist) for e in new_row]
            person_profile_1_res.append(new_row)


    return extracted_features, labels,person_len, silence_indicies, silence_indicies_len,peopleNum,person_profile_0_res,person_profile_1_res

# foodlist1 = [1,2,3] ---> apple,Mac_and_Cheese,carrot
# foodlist2 = [4,5,6] ---> Gummybear,Goldfish,Grape
# -1,1,2,3,4,5,6 ---> [None/deleted],apple,Mac_and_Cheese,carrot,Gummybear,Goldfish,Grape
# If you want to change the food types for two session, please change the number in the list.
# <Example> Delete one food: [1,2,-1] ---> apple, Mac_and_Cheese
# <Example> Merge food type: [1,2,2] ---> apple, Mac_and_Cheese, Mac_and_Cheese(carrot type is considered as it)
# <Example> Add food type from another session: [1,2,4] ---> apple, Mac_and_cheese, Gummybear
def foodtype_switch(extracted_features_raw,labels_raw,person_len_raw,foodlist1=[1,2,3],foodlist2=[4,5,6]):
    def _aux(foodlist,extracted_features_raw,labels_raw,person_len_raw):
        extracted_features = extracted_features_raw.copy()
        labels = labels_raw.copy()
        person_len = person_len_raw.copy()
        idx = 0
        k = 0
        skip_list = []
        for i in range(len(person_len_raw)):
            for j in range(person_len_raw[i]):
                if foodlist[labels[idx] - 1] == -1: # skip the abandoned food type
                    person_len[i] -= 1
                    idx += 1
                    # skip_list.append(idx)
                    continue
                if labels[idx]!=0 and labels[idx] != foodlist[labels[idx]-1]: # substitution
                    labels[k] = foodlist[labels[idx]-1]
                    extracted_features.iloc[k] = extracted_features.iloc[idx]
                else:
                    labels[k] = labels[idx]
                    extracted_features.iloc[k] = extracted_features.iloc[idx]
                idx += 1
                k += 1

        labels = labels[0:sum(person_len)]
        extracted_features =extracted_features.iloc[0:sum(person_len)]
        extracted_features.dropna(axis=1,inplace=True)
        return extracted_features,labels,person_len

    foodlist = foodlist1 + foodlist2
    if foodlist == [1,2,3,4,5,6]:
        return extracted_features_raw,labels_raw,person_len_raw
    return _aux(foodlist,extracted_features_raw, labels_raw,person_len_raw)

def makeDir(Path):
    # curPath=os.getcwd()
    # targetPath=curPath+os.path.sep+relativePath
    if not os.path.exists(Path):
        os.makedirs(Path)
    else:
        print('The Directory already exists！')


if __name__ == '__main__':
    main(SessionNum)
