#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import configparser
import itertools
import operator
import csv
import numpy as np
import pandas as pd
import librosa

from Preprocessing.combine import combine
from Preprocessing.convert import convert, sw_convert
from Preprocessing.highpass import highpass
from Preprocessing.two_stage_crossval_whiteKitten import two_stage_crossval
from Preprocessing.extractor import extract_10_features_rfe, extract_10_features_tsfresh
from Preprocessing.white_kitten_features import extract_librosa_features, librosa
from tsfresh.feature_extraction import EfficientFCParameters
from tqdm import tqdm
from tsfresh import extract_features
from tsfresh.feature_extraction import feature_calculators
from tsfresh import select_features
from sklearn.preprocessing import normalize
from sklearn import preprocessing
from Preprocessing.balance_generator import balance_data_generate
from Preprocessing.rfe_selector import rfe_select, balance_select
from sklearn.ensemble import RandomForestClassifier


ONLY_GET_FEATURES= True
Tsfresh_Efficient_FEATURES= True
ACOUSTICAL_FEATURES= True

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
        print(os.getcwd())
        files = os.listdir(folder)
        for required in ALL_REQUIRED_FILES_FIELD:
            if not required in files:
                print('%s is missing "%s"' % (folder, required))
                exit(1)
    file_params = str(num_people) + 'p'
    makeDir('/home/sougata/.FastSlow/DataProcessing/output/cat_food')
    makeDir('/home/sougata/.FastSlow/DataProcessing/output/cat_food/kitten')
    makeDir('/home/sougata/.FastSlow/DataProcessing/output/cat_food/kitten/'+file_params)

    person_profile, session = PersonProfile(folders)

    print(person_profile)
    meal_person_profile = []
    snack_person_profile = []
    for x in person_profile:
        print('-->',x)
        if len(person_profile[x]['fast']) > 1:
            meal_person_profile.append(person_profile[x]['fast'])
            snack_person_profile.append(person_profile[x]['slow'])
    meal_person_profile = pd.DataFrame(meal_person_profile)
    snack_person_profile = pd.DataFrame(snack_person_profile)

    meal_person_profile.to_csv(
        '/home/sougata/.FastSlow/DataProcessing/output/cat_food/kitten/' + file_params + '/person_profile_0_' + file_params + '.csv',
        index=False, header=False)

    snack_person_profile.to_csv(
        '/home/sougata/.FastSlow/DataProcessing/output/cat_food/kitten/' + file_params + '/person_profile_1_' + file_params + '.csv',
        index=False, header=False)


    np.savetxt('/home/sougata/.FastSlow/DataProcessing/output/cat_food/kitten/'+file_params+'/session.csv', session, fmt='%d', delimiter=',')

    # shrink and concatenate files
    timeseries,timeseries_balanced,timeseries_lab,class_data, labels, labels_chewnumber,balance_data, balance_label, person_len, person_len_balanced, silence_indices, silence_indices_balanced, silence_indices_len, silence_indices_balanced_len = concat_files(
        folders)
    '''
    Used to see Mfcc features plot
    '''
    # test_timeseries_data = timeseries['contact'].iloc[0:1500].values
    # librosa_features(test_timeseries_data,sr=500)

    '''
    Used to extract added features (Because I do not modify the library file in the remote server)
    '''
    # np.savetxt('cat_food/kitten/'+file_params+'/labels_kitten_' + file_params + '.csv', labels, fmt='%d', delimiter=',')
    # np.savetxt('cat_food/kitten/'+file_params+'/person_len_kitten_' + file_params + '.csv', person_len, fmt='%d', delimiter=',')

    if ACOUSTICAL_FEATURES:
        print(person_profile,folders)
        acoustical_features = extract_librosa_features(timeseries,person_len)
        acoustical_features.to_csv('/home/sougata/.FastSlow/DataProcessing/output/cat_food/kitten/'+file_params+'/acoustical_features_all_kitten_' + file_params + '.csv', index=True, header=True)
        return 0
    # **********************



    np.savetxt('/home/sougata/.FastSlow/DataProcessing/output/cat_food/kitten/'+file_params+'/silence_indices_kitten_' + file_params + '.csv', silence_indices, fmt='%d', delimiter=',')
    np.savetxt('/home/sougata/.FastSlow/DataProcessing/output/cat_food/kitten/'+file_params+'/silence_indices_len_kitten_' + file_params + '.csv', silence_indices_len, fmt='%d', delimiter=',')



    if Tsfresh_Efficient_FEATURES:
        raw_features = extract_features(timeseries, column_id='id', column_sort='time',default_fc_parameters=EfficientFCParameters())
    else:
        raw_features = extract_features(timeseries, column_id='id', column_sort='time')
    raw_features.to_csv('/home/sougata/.FastSlow/DataProcessing/output/cat_food/kitten/'+file_params+'/features_all_kitten_' + file_params + '.csv', index=True, header=True)

    # raw_features.dropna(axis=1, inplace=True) # remove columns with NaN
    # extracted_features = select_features(raw_features, labels)
    # extracted_features.to_csv('features_select_kitten_' + file_params + '.csv', index=True, header=True)


    np.savetxt('/home/sougata/.FastSlow/DataProcessing/output/cat_food/kitten/'+file_params+'/labels_kitten_' + file_params + '.csv', labels, fmt='%d', delimiter=',')
    # np.savetxt('cat_food/kitten/'+file_params+'/labels_chewnumber_kitten_' + file_params + '.csv', labels_chewnumber, fmt='%f', delimiter=',')
    # np.savetxt('cat_food/kitten/'+file_params+'/labels_balanced_kitten_' + file_params + '.csv', balance_label, fmt='%d', delimiter=',')
    np.savetxt('/home/sougata/.FastSlow/DataProcessing/output/cat_food/kitten/'+file_params+'/person_len_kitten_' + file_params + '.csv', person_len, fmt='%d', delimiter=',')
    # np.savetxt('cat_food/kitten/'+file_params+'/person_len_balanced_kitten_' + file_params + '.csv', person_len_balanced, fmt='%d', delimiter=',')


    # print(person_len)
    # print(person_len_balanced)

    if ONLY_GET_FEATURES:
        return 0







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

    avg1 = 0.99 #np.loadtxt('threshold.txt')
    all_obvious_others = np.where(feature1 < avg1)
    return all_obvious_others


# return np.intersect1d(all_obvious_others, others_indices)


def concat_files(folders):
    all_data = []
    all_label = []
    all_label_chewnumber = []
    all_data_balanced = []
    all_label_balanced = []
    person_len = []
    person_len_balanced = []
    all_silence_indices = []
    all_silence_indices_balanced = []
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
        person_label = []
        person_label_chewnumber = []
        person_data_balanced = []
        person_label_balanced = []
        person_data += combine(folder, ['data.csv'], COLLECTION_RATE, SAMPLING_RATE)
        person_data = RMS(person_data)

        with open(os.path.join(folder, 'labels_1s.csv'), 'r') as datafile:
            print(os.path.join(folder, 'labels_1s.csv'))
            for row in csv.reader(datafile, delimiter=','):
                person_label.append(row)
        for i in range(len(person_label)):
            person_label[i] = int(person_label[i][0])
        # person_data_balanced, person_label_balanced = balance_data_generate(person_data, person_label, SAMPLING_RATE)
        person_label = merge_label(person_label, time_window_label, time_window_step=time_window_label)
        person_label_balanced = merge_label(person_label_balanced, time_window_label, time_window_step=time_window_label)
        with open(os.path.join(folder, 'labels_chewnumber_1s.csv'), 'r') as datafile:
            print(os.path.join(folder, 'labels_chewnumber_1s.csv'))
            for row in csv.reader(datafile, delimiter=','):
                person_label_chewnumber.append(row)
        for i in range(len(person_label_chewnumber)):
            person_label_chewnumber[i] = float(person_label_chewnumber[i][0])
        person_label_chewnumber = merge_label_chewnumber(person_label_chewnumber, time_window_label, time_window_step=time_window_label)
        # person_data_manual_scale = preprocessing.robust_scale(person_data, axis=0, with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0), copy=True)
        # person_data_balanced = preprocessing.robust_scale(person_data_balanced, axis=0, with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0), copy=True)
        silence_indices = find_others_indices(person_data, person_label, int(SAMPLING_RATE * time_window_label))[0]
        silence_indices_balanced = \
            find_others_indices(person_data_balanced, person_label_balanced, int(SAMPLING_RATE * time_window_label))[0]
        print('Converting data...')

        samples_per_window = int(SAMPLING_RATE * time_window_label)
        samples_per_step = int(SAMPLING_RATE)
        timeseries = sw_convert(person_data, samples_per_window, samples_per_window, use_emg=USE_EMG)
        timeseries_balanced = sw_convert(person_data_balanced, samples_per_window, samples_per_window, use_emg=USE_EMG)

        if DECIMAL_PLACE <= 7:
            person_data = np.around(np.array(person_data, dtype=np.float), decimals=DECIMAL_PLACE).tolist()
            person_data_balanced = np.around(np.array(person_data_balanced, dtype=np.float),
                                             decimals=DECIMAL_PLACE).tolist()
        person_len.append(int(len(person_label)))
        person_len_balanced.append(int(len(person_label_balanced)))
        all_data.append(person_data)
        all_label.append(person_label)
        all_label_chewnumber.append(person_label_chewnumber)
        all_data_balanced.append(person_data_balanced)
        all_label_balanced.append(person_label_balanced)
        all_silence_indices.append(silence_indices)
        all_silence_indices_balanced.append(silence_indices_balanced)
        silence_indices_len.append(len(silence_indices))
        silence_indices_balanced_len.append(len(silence_indices_balanced))
        timeseries_list.append(timeseries)
        timeseries_balanced_list.append(timeseries_balanced)
        timeseries_lab_list.append(timeseries_lab)

        print(folder,int(len(person_label)))


    all_data = np.concatenate(all_data)
    all_label = np.concatenate(all_label)
    all_label_chewnumber = np.concatenate(all_label_chewnumber)
    all_data_balanced = np.concatenate(all_data_balanced)
    all_label_balanced = np.concatenate(all_label_balanced)
    all_silence_indices = np.concatenate(all_silence_indices)
    all_silence_indices_balanced = np.concatenate(all_silence_indices_balanced)
    timeseries = pd.concat(timeseries_list,axis=0,ignore_index=True)
    if LAB_DATA: timeseries_lab = pd.concat(timeseries_lab_list,axis=0,ignore_index=True)
    timeseries_balanced = pd.concat(timeseries_balanced_list,axis=0,ignore_index=True)




    ids = []
    for i in range(len(timeseries)):
        ids.append(i // samples_per_window + 1)
    timeseries['id'] = ids
    ids_balanced = []
    for i in range(len(timeseries_balanced)):
        ids_balanced.append(i // samples_per_window + 1)
    timeseries_balanced['id'] = ids_balanced

    # timeseries['contact'] = preprocessing.robust_scale(timeseries['contact'], axis=0, with_centering=True,
    #                                                    with_scaling=True, quantile_range=(25.0, 75.0), copy=True)

    # timeseries_balanced['contact'] = preprocessing.robust_scale(timeseries_balanced['contact'], axis=0, with_centering=True,
    #                                                    with_scaling=True, quantile_range=(25.0, 75.0), copy=True)


    return timeseries,timeseries_balanced,timeseries_lab,all_data, all_label, all_label_chewnumber,all_data_balanced, all_label_balanced, person_len, person_len_balanced, all_silence_indices, all_silence_indices_balanced, silence_indices_len, silence_indices_balanced_len


def load_params():
    config = configparser.ConfigParser()
    config.read('config.ini')
    print(config,os.getcwd())

    global REQUIRED_EAT_FILES
    REQUIRED_EAT_FILES = config['CONSTANTS']['required_eat_files'].split(',')
    # global REQUIRED_EAT_FILES_CRISPY
    # REQUIRED_EAT_FILES_CRISPY = config['CONSTANTS']['required_eat_files_crispy'].split(',')
    global REQUIRED_OTHER_FILES
    REQUIRED_OTHER_FILES = config['CONSTANTS']['required_other_files'].split(',')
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
        windows.append(most_common(onewindow))
        onewindow = []
        start += time_window_step
        end = start + time_window_label
    return windows

def merge_label_chewnumber(label, time_window_label, time_window_step):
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


def RMS(data):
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

def makeDir(Path):
    # curPath=os.getcwd()
    # targetPath=curPath+os.path.sep+relativePath
    if not os.path.exists(Path):
        os.makedirs(Path)
    else:
        print('The Directory already exists！')

def PersonProfile(folders):
    person_profile = {}
    index_session0 = 0
    index_session1 = 0
    session = [0 for x in folders]
    for index,folder in enumerate(folders):
        name = folder.replace('_fast/','').replace('_slow/','')
        if name not in person_profile:
            person_profile[name] = {'slow': [], 'fast': []}


        nameslice = folder.split('_')
        if len(nameslice) == 2:
            name = nameslice[0]#.split('-')[0]
            if name not in person_profile:
                person_profile[name] = {'0':[],'1':[]}
                if nameslice[1] == 'slow':
                    person_profile[name][nameslice[1]].append(index_session0)
                    index_session0 += 1
                elif nameslice[1] == 'fast':
                    person_profile[name][nameslice[1]].append(index_session1)
                    index_session1 += 1

            else:
                if nameslice[1] == 'slow':
                    person_profile[name][nameslice[1]].append(index_session0)
                    index_session0 += 1
                elif nameslice[1] == 'fast':
                    person_profile[name][nameslice[1]].append(index_session1)
                    index_session1 += 1
    return person_profile,session

if __name__ == '__main__':
    main()