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

from combine import combine
from convert import convert, sw_convert,scale_convert,scale_convert2unit
from highpass import highpass
from two_stage_crossval_whiteKitten import two_stage_crossval_weight
from extractor import extract_10_features_rfe, extract_10_features_tsfresh
from white_kitten_features import extract_librosa_features, librosa_features
from tsfresh.feature_extraction import EfficientFCParameters
from tqdm import tqdm
from tsfresh import extract_features
from tsfresh.feature_extraction import feature_calculators
from tsfresh import select_features
from sklearn.preprocessing import normalize
from sklearn import preprocessing
from balance_generator import balance_data_generate
from rfe_selector import rfe_select, balance_select
from sklearn.ensemble import RandomForestClassifier

OneSecondSeries_Extraction = False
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
    file_params = str(num_people) + 'p'

    makeDir(os.getcwd() + '/cat_food')
    makeDir(os.getcwd() + '/cat_food/kitten_scale')
    makeDir(os.getcwd() + '/cat_food/kitten_scale/'+file_params)
    makeDir(os.getcwd() + '/cat_food/kitten_scale/'+file_params+'/food0')
    makeDir(os.getcwd() + '/cat_food/kitten_scale/'+file_params+'/food1')
    makeDir(os.getcwd() + '/cat_food/kitten_scale/'+file_params+'/food2')
    makeDir(os.getcwd() + '/cat_food/kitten_scale/'+file_params+'/food3')
    makeDir(os.getcwd() + '/cat_food/kitten_scale/'+file_params+'/food4')
    makeDir(os.getcwd() + '/cat_food/kitten_scale/'+file_params+'/food5')

    person_profile = PersonProfile(folders)
    meal_person_profile = []
    snack_person_profile = []
    for x in person_profile:
        if len(person_profile[x]['0']) >1 :
            meal_person_profile.append(person_profile[x]['0'])
            snack_person_profile.append(person_profile[x]['1'])
    meal_person_profile = pd.DataFrame(meal_person_profile)
    snack_person_profile = pd.DataFrame(snack_person_profile)
    for i in range(0,3):
        meal_person_profile.to_csv('cat_food/kitten_scale/'+file_params+'/food'+str(i)+'/person_profile_' + file_params + '.csv', index=False, header=False)
    for i in range(3,6):
        snack_person_profile.to_csv('cat_food/kitten_scale/'+file_params+'/food'+str(i)+'/person_profile_' + file_params + '.csv', index=False, header=False)



    for folder in folders:
        files = os.listdir(folder)
        for required in ALL_REQUIRED_FILES_FIELD:
            if not required in files:
                print('%s is missing "%s"' % (folder, required))
                exit(1)

    # shrink and concatenate files
    timeseries_6, labels_6, person_len_6 = concat_files(folders)
    '''
    Used to extract added features (Because I do not modify the library file in the remote server)
    '''
    # acoustical_features = extract_librosa_features(timeseries)
    # acoustical_features.to_csv('cat_food/kitten/'+file_params+'/acoustical_features_all_kitten_' + file_params + '.csv', index=True, header=True)
    # return 0
    # **********************




    for i in range(6):
        np.savetxt('cat_food/kitten_scale/'+file_params+'/food'+str(i)+'/labels_scale_' + file_params + '.csv', labels_6[i], fmt='%f', delimiter=',')
        np.savetxt('cat_food/kitten_scale/'+file_params+'/food'+str(i)+'/person_len_scale_' + file_params + '.csv', person_len_6[i], fmt='%d', delimiter=',')
        if ACOUSTICAL_FEATURES:
            acoustical_features = extract_librosa_features(timeseries_6[i],person_len_6[i],windowsize=500)
            acoustical_features.to_csv('cat_food/kitten_scale/' + file_params + '/food'+str(i)+'/acoustical_features_all_kitten_' + file_params + '.csv', index=True,header=True)
            continue
        if Tsfresh_Efficient_FEATURES:
            raw_features = extract_features(timeseries_6[i], column_id='id', column_sort='time',default_fc_parameters=EfficientFCParameters())
        else:
            raw_features = extract_features(timeseries_6[i], column_id='id', column_sort='time')

        raw_features.to_csv('cat_food/kitten_scale/'+file_params+'/food'+str(i)+'/features_all_scale_' + file_params + '.csv', index=True, header=True)

    # raw_features.dropna(axis=1, inplace=True) # remove columns with NaN
    # extracted_features = select_features(raw_features, labels)
    # extracted_features.to_csv('features_select_kitten_' + file_params + '.csv', index=True, header=True)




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

    avg1 = np.loadtxt('threshold.txt')
    all_obvious_others = np.where(feature1 < avg1)
    return all_obvious_others


# return np.intersect1d(all_obvious_others, others_indices)


def concat_files(folders):
    all_data = []
    all_label = []
    all_label_chewnumber = []
    person_len = []
    timeseries_list = [[] for i in range(6)]
    labels_list = [[] for i in range(6)]
    person_len_list = [[] for i in range(6)]
    # timeseries_3 = [[] for i in range(3)]
    for folder in folders:
        if len(folder.split('_')) != 3:
            continue
        session = folder.split('_')[2]
        session_number = 0 if session == '0' else 3

        person_data = []
        person_label = []
        person_label_chewnumber = []

        person_data += combine(folder, ['data.csv'], COLLECTION_RATE, SAMPLING_RATE)
        person_data = RMS(person_data)

        with open(os.path.join(folder, 'labels_1s.csv'), 'r') as datafile:
            print(os.path.join(folder, 'labels_1s.csv'))
            for row in csv.reader(datafile, delimiter=','):
                person_label.append(row)
        for i in range(len(person_label)):
            person_label[i] = int(person_label[i][0])
        time_window_label = 1
        # person_data_balanced, person_label_balanced = balance_data_generate(person_data, person_label, SAMPLING_RATE)
        person_label = merge_label(person_label, time_window_label, time_window_step=time_window_label)
        with open(os.path.join(folder, 'labels_chewnumber_1s.csv'), 'r') as datafile:
            print(os.path.join(folder, 'labels_chewnumber_1s.csv'))
            for row in csv.reader(datafile, delimiter=','):
                person_label_chewnumber.append(row)
        for i in range(len(person_label_chewnumber)):
            person_label_chewnumber[i] = float(person_label_chewnumber[i][0])
        person_label_chewnumber = merge_label_chewnumber(person_label_chewnumber, time_window_label, time_window_step=time_window_label)
        print('computing relation...')
        scale_changes,scale_data = sense_scale_change(folder,len(person_label))
        scale_labels = compute_scale_relation(scale_changes,person_label,scale_data)
        print('Converting data and merging series...')
        samples_per_window = int(SAMPLING_RATE * time_window_label)
        samples_per_step = int(SAMPLING_RATE)
        for i in range(3):
            if OneSecondSeries_Extraction==False:
                series,labels = scale_convert(person_data, scale_labels[i], person_len_list[i+session_number]) # Todo: period (merged) series used to extract features
            else:
                series,labels = scale_convert2unit(person_data, scale_labels[i], person_len_list[i+session_number]) # Todo: 1s-window series used to extract features

            timeseries_list[i+session_number].append(series)
            labels_list[i+session_number].append(labels)
            person_len_list[i+session_number].append(int(len(labels)))


        # person_len.append(int(len(person_label)))
        # all_data.append(person_data)
        # all_label.append(person_label)
        # all_label_chewnumber.append(person_label_chewnumber)
        # timeseries_list[0].append(timeseries)



    # all_data = np.concatenate(all_data)
    # all_label = np.concatenate(all_label)
    # all_label_chewnumber = np.concatenate(all_label_chewnumber)
    for i in range(6):
        timeseries_list[i] = pd.concat(timeseries_list[i],axis=0,ignore_index=True)
        labels_list[i] = np.concatenate(labels_list[i])
    #
    # ids = []
    # for i in range(len(timeseries)):
    #     ids.append(i // samples_per_window + 1)
    # timeseries['id'] = ids

    return timeseries_list, labels_list, person_len_list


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

def sense_scale_change(path,label_length):
    scale_changes = [[] for i in range(3)] # 3 types of food
    scale_food_0 = 0
    scale_food_1 = 0
    scale_food_2 = 0
    scale_data = []
    counter = 0
    flag = 0
    session = path.split('_')[2]
    filename = 'Denoised_meal_output.csv' if session == '0' else 'Denoised_snack_output.csv'
    with open(os.path.join(path, filename), 'r') as datafile:
        print(os.path.join(path, filename))
        for row in csv.reader(datafile, delimiter=','):
            row = list(map(float,row))
            if counter == 0:
                scale_food_0 = float(row[1])
                scale_food_1 = float(row[2])
                scale_food_2 = float(row[3])
            elif float(row[1]) != 0 and scale_food_0 != float(row[1]) and flag == 0:
                scale_changes[0].append([counter-1, scale_food_0])
                scale_food_0 = float(row[1])

            elif float(row[2]) != 0 and scale_food_1 != float(row[2]) and flag == 0:
                scale_changes[1].append([counter-1, scale_food_1])
                scale_food_1 = float(row[2])

            elif float(row[3]) != 0 and scale_food_2 != float(row[3]) and flag == 0:
                scale_changes[2].append([counter-1, scale_food_2])
                scale_food_2 = float(row[3])

            elif round(row[0]) == label_length and flag == 0:
                scale_changes[0].append([counter, row[1]])
                scale_changes[1].append([counter, row[2]])
                scale_changes[2].append([counter, row[3]])
                flag = 1

            scale_data.append(row)
            counter += 1
        if round(row[0]) < label_length and flag == 0:
            scale_changes[0].append([counter - 1, row[1]])
            scale_changes[1].append([counter - 1, row[2]])
            scale_changes[2].append([counter - 1, row[3]])
    return scale_changes,scale_data

def compute_scale_relation(scale_changes,food_label,scale_data):
    scale_labels=[[] for i in range(3)] # 3 types of food
    scale_data = np.array(scale_data)
    def _auxfun(scale_change,person_label,scale_data):
        scale_label = []
        delay = 1
        lastindex = scale_change[0][0]
        time = scale_data[lastindex][0]

        scale_label.append([0,0,_round(time)])

        counter = 1
        duration = []
        weight_change = 0
        for index,weight in scale_change:
            if scale_data[index][0] >= time + delay:
                # print(scale_data[index][0])
                duration = [_round(time),_round(scale_data[index][0])]
                weight_change += scale_data[lastindex][1] - scale_data[index][1]
                weight_change = _relationOfOneWeightChange(duration, weight_change, person_label, scale_label, counter)
                lastindex = index
                time = scale_data[index][0]
                counter += 1
        if _round(time) < len(person_label):
            scale_label.append([counter,0,len(person_label)-_round(time)])
        return scale_label
    def _relationOfOneWeightChange(duration,weight_change,food_label,scale_label,counter):
        food_length = 0
        other_length = 0
        flag = 0
        for i in range(duration[0],duration[1]):
            if food_label[i] == -2:
                food_length +=1
                if other_length != 0:
                    scale_label.append([counter,0,other_length])
                    other_length =0
            else:
                other_length +=1
                if food_length != 0:
                    scale_label.append([counter,weight_change,food_length])
                    flag = 1
                    food_length =0
        if food_length !=0:
            scale_label.append([counter, weight_change, food_length])
            flag = 1
        if other_length !=0:
            scale_label.append([counter, 0, other_length])
        if flag == 1 : weight_change = 0
        return weight_change
    def _round(x):
        return int(round(x))
    def selectLabel(food_label,type):
        res = []
        for i in food_label:
            if i == type or i == type+3:
                i = -2
            res.append(i)
        return res

    scale_labels[0] =_auxfun(scale_changes[0],selectLabel(food_label,type=1),scale_data[:,[0,1]])
    scale_labels[1] =_auxfun(scale_changes[1],selectLabel(food_label,type=2),scale_data[:,[0,2]])
    scale_labels[2] =_auxfun(scale_changes[2],selectLabel(food_label,type=3),scale_data[:,[0,3]])
    # tmp = sum(np.array(scale_labels[0]).T[2])
    return scale_labels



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

def manual_scale_12bit(data):
    f= np.vectorize(lambda x: (float(x) - 2048)/2048)
    return f(data)

def RMS(data):
    # res = []
    # def window_rms(a,window_size):
    #     a2 = np.power(a, 2)
    #     window = np.ones(window_size) / float(window_size)
    #     return np.sqrt(np.convolve(a2, window, 'valid'))
    # for index,rms in enumerate(window_rms(data,100)):
    #     res.append(a[index]/rms)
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

    for index,folder in enumerate(folders):
        nameslice = folder.split('_')
        if len(nameslice) == 3:
            name = nameslice[1].split('-')[0]
            if name not in person_profile:
                person_profile[name] = {'0':[],'1':[]}
                if nameslice[2] == '0':
                    person_profile[name][nameslice[2]].append(index_session0)
                    index_session0 += 1
                elif nameslice[2] == '1':
                    person_profile[name][nameslice[2]].append(index_session1)
                    index_session1 += 1

            else:
                if nameslice[2] == '0':
                    person_profile[name][nameslice[2]].append(index_session0)
                    index_session0 += 1
                elif nameslice[2] == '1':
                    person_profile[name][nameslice[2]].append(index_session1)
                    index_session1 += 1
    return person_profile

if __name__ == '__main__':
    main()
