#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import configparser

import csv
import numpy as np
import pandas as pd

from combine import combine
from convert import convert, sw_convert
from highpass import highpass
from two_stage_crossval_black import two_stage_crossval
from extractor import extract_10_features_rfe, extract_10_features_tsfresh

from tqdm import tqdm
from tsfresh import extract_features
from tsfresh.feature_extraction import feature_calculators
from tsfresh import select_features
from sklearn.preprocessing import normalize
from sklearn import preprocessing
from balance_generator import balance_data_generate, balance_feature_generate
from rfe_selector import rfe_select, balance_select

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


def main():
	if len(sys.argv) < 2:
		print('Usage: ./black_Mamba.py folder_name_1 folder_name_2 ...')
		exit(1)

	load_params()
	print('Is %susing emg' % ('NOT ' if not USE_EMG else ''))
	print('Is %susing others' % ('NOT ' if not USE_OTHERS else ''))

	if LAB_DATA:
		# Read data and labels collected at lab
		folder_data = sys.argv[1]
		folder_label = sys.argv[2]
		folders = sys.argv[3:]
		lab_data = []
		lab_label = []
		files = os.listdir(folder_data)
		for file in files:
			with open(os.path.join(folder_data, str(file)), 'r') as datafile:
				print(os.path.join(folder_data, str(file)))
				for row in csv.reader(datafile, delimiter=','):
					lab_data.append(row)
		for i in range(len(lab_data)):
			lab_data[i][0] = float(lab_data[i][0])
		lab_data = preprocessing.robust_scale(lab_data, axis=0, with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0), copy=True)

		files = os.listdir(folder_label)
		for file in files:
			with open(os.path.join(folder_label, str(file)), 'r') as datafile:
				print(os.path.join(folder_label, str(file)))
				for row in csv.reader(datafile, delimiter=','):
					row[0] = float(row[0])
					lab_label.append(int(row[0]))
		filtered_data_lab = lab_data
	else:
		folders = sys.argv[1:]

	num_people = len(folders)
	labels = []
	data = []
	for folder in folders:
		files = os.listdir(folder)
		for required in ALL_REQUIRED_FILES_FIELD:
			if not required in files:
				print('%s is missing "%s"' % (folder, required))
				exit(1)
	file_params = str(num_people) + 'p'
	# shrink and concatenate files
	class_data, labels, balance_data, balance_label, person_len, person_len_balanced, silence_indices, silence_indices_balanced, silence_indices_len, silence_indices_balanced_len = concat_files(folders)


	# class_data = decimate(class_data, 2)
	# balance_data = decimate(balance_data, 2)
	# global SAMPLING_RATE
	# SAMPLING_RATE /= 2


	np.savetxt('silence_indices_' + file_params + '.csv', silence_indices, fmt='%d', delimiter=',')
	np.savetxt('silence_indices_balance_' + file_params + '.csv', silence_indices_balanced, fmt='%d', delimiter=',')
	np.savetxt('silence_indices_len_' + file_params + '.csv', silence_indices_len, fmt='%d', delimiter=',')
	np.savetxt('silence_indices_balance_len_' + file_params + '.csv', silence_indices_balanced_len, fmt='%d', delimiter=',')
	
	# filter low frequency noises
	filtered_data = class_data
	# filtered_data = highpass(class_data, sampling_rate=SAMPLING_RATE)

	# export csv files for running two-stage C++ experiments
	# pd.Series(np.asarray(filtered_data)[:,0]).to_csv('hpRawData.csv', index=False, header=False)
	# return

	del class_data  # remove unused

	print('Converting data...')
	if OPTIMIZATION_METHOD == 'mv':
		timeseries = convert(filtered_data, SAMPLING_RATE, use_emg=USE_EMG)
		if LAB_DATA:
			timeseries_lab = convert(filtered_data_lab, SAMPLING_RATE, use_emg=USE_EMG)
	else:
		# samples_per_window = int(SAMPLING_RATE * (windowsize / 1000.0))
		# samples_per_step = int(SAMPLING_RATE * (stepsize / 1000.0))
		samples_per_window = int(SAMPLING_RATE * time_window_label)
		samples_per_step = int(SAMPLING_RATE * time_window_label)
		timeseries = sw_convert(filtered_data, samples_per_window, samples_per_step, use_emg=USE_EMG)
		timeseries_balanced = sw_convert(balance_data, samples_per_window, samples_per_step, use_emg=USE_EMG)
		if LAB_DATA:
			timeseries_lab = sw_convert(filtered_data_lab, samples_per_window, samples_per_step, use_emg=USE_EMG)

	del filtered_data

	ids = []
	for i in range(len(timeseries)):
		if OPTIMIZATION_METHOD == 'mv':
			ids.append(i // windowsize + 1)
		else:
			ids.append(i // samples_per_window + 1)
	timeseries['id'] = ids
	ids_balanced = []
	for i in range(len(timeseries_balanced)):
		if OPTIMIZATION_METHOD == 'mv':
			ids_balanced.append(i // windowsize + 1)
		else:
			ids_balanced.append(i // samples_per_window + 1)
	timeseries_balanced['id'] = ids_balanced

	if LAB_DATA:
		ids_lab = []
		for i in range(len(timeseries_lab)):
			if OPTIMIZATION_METHOD == 'mv':
				ids_lab.append(i // windowsize + 1)
			else:
				ids_lab.append(i // samples_per_window + 1)
		timeseries_lab['id'] = ids_lab

	# find indices of confident silence windows
	# print('Finding silence...')
	# contact = timeseries[timeseries.columns[2]]

	# if OPTIMIZATION_METHOD == 'mv':
	# 	silence_indices = find_others_indices(contact, labels, windowsize)[0]
	# else:
	# 	silence_indices = find_others_indices(contact, labels, samples_per_window)[0]

	# silence indices export
	# np.savetxt('silence_indices.csv', silence_indices, fmt='%d', delimiter=',')

	# Whether extract all features
	print('Extracting features...')
	if TEN_FEATURES:
		extracted_features = extract_10_features_tsfresh(timeseries, samples_per_window)
		extracted_features_balanced = extract_10_features_tsfresh(timeseries_balanced, samples_per_window)
		if LAB_DATA:
			extracted_features_lab = extract_10_features_tsfresh(timeseries_lab, samples_per_window)
		# extracted_features = extract_10_features_rfe(timeseries, samples_per_window)
	else:
		raw_features = extract_features(timeseries, column_id='id', column_sort='time')
		# raw_features_balanced = extract_features(timeseries_balanced, column_id='id', column_sort='time')
		# remove columns with NaN
		raw_features.dropna(axis=1, inplace=True)
		# raw_features_balanced.dropna(axis=1, inplace=True)
		extracted_features = select_features(raw_features, labels)
		# extracted_features_balanced = select_features(raw_features_balanced, balance_label)
		extracted_features_balanced, balance_label = balance_feature_generate(extracted_features, labels)
		if LAB_DATA:
			lab_label = np.asarray(lab_label)
			raw_features_lab = extract_features(timeseries_lab, column_id='id', column_sort='time')
			raw_features_lab.dropna(axis=1, inplace=True)
			extracted_features_lab = select_features(raw_features_lab, lab_label)

	# account for potential miscommunication between workers and managers
	# extracted_features.sort_index(0, inplace=True)

	# remove index related features
	"""
	for feature in extracted_features.columns.values:
		if 'index' in feature:
			extracted_features.drop(feature, axis=1, inplace=True)
	"""
	print(extracted_features)
	print(extracted_features_balanced)
	if TEN_FEATURES:
		extracted_features.to_csv('features_subset_crossv_' + file_params + '.csv', index=True, header=True)
		extracted_features_balanced.to_csv('features_subset_crossv_balanced_' + file_params + '.csv', index=True, header=True)
		if LAB_DATA:
			extracted_features_lab.to_csv('features_crossv_lab.csv', index=True, header=True)
	else:
		extracted_features.to_csv('features_all_crossv_' + file_params + '.csv', index=True, header=True)
		extracted_features_balanced.to_csv('features_all_crossv_balanced_' + file_params + '.csv', index=True, header=True)
		if LAB_DATA:
			extracted_features_lab.to_csv('features_crossv_lab.csv', index=True, header=True)
	np.savetxt('labels_' + file_params + '.csv', labels, fmt='%d', delimiter=',')
	np.savetxt('labels_balanced_' + file_params + '.csv', balance_label, fmt='%d', delimiter=',')
	np.savetxt('person_len_' + file_params + '.csv', person_len, fmt='%d', delimiter=',')
	np.savetxt('person_len_balanced_' + file_params + '.csv', person_len_balanced, fmt='%d', delimiter=',')
	if LAB_DATA:
		np.savetxt('labels_lab.csv', lab_label, fmt='%d', delimiter=',')

	# To start half way
	# num_people = 4
	# extracted_features = pd.read_csv('features_crossv_20p_3000ms_500hz_24bit_2stage.csv', index_col=0, header=0)
	# labels = np.loadtxt('labels_20p_3000ms_500hz_24bit.csv', dtype=int, delimiter=',')
	# silence_indices = np.loadtxt('silence_indices_20p_3000ms_500hz_24bit.csv', dtype=int, delimiter=',')
	
	# 2 stage cross validation
	# stats, scores, ypred = two_stage_crossval(extracted_features, pd.Series(labels), silence_indices, num_people)
	# for i in range(len(labels)):
	# 	labels[i] = labels[i][0]

	# stats, scores, ypred = two_stage_crossval(extracted_features, pd.Series(labels), num_people)
	print(person_len)
	print(person_len_balanced)

	# Choose the number of output features from selection (from big to small)
	# feature_test = [30, 25, 20, 15, 10, 5]
	feature_test = [65, 60, 55, 50, 45, 40, 35, 30, 25, 20, 15, 10, 5]
	for num in feature_test:
		print(num)
		# Use rfe method to select features from balanced features
		extracted_features_balanced = rfe_select(extracted_features_balanced, balance_label, num, extracted_features)
		# Select the rest features according the feature names of balanced features
		extracted_features = balance_select(extracted_features_balanced, extracted_features)
		if LAB_DATA:
			extracted_features_lab = balance_select(extracted_features_balanced, extracted_features_lab)
			scores, scores_ad, scores_avg, ypred, ypre_ad, ytest  = two_stage_crossval(extracted_features, pd.Series(labels), 
				extracted_features_balanced, pd.Series(balance_label), extracted_features_lab, pd.Series(lab_label), 
				person_len, person_len_balanced, silence_indices, silence_indices_balanced, silence_indices_len, silence_indices_balanced_len, num_people, 0.5,
				TIME_WINDOW, SELECT_WEIGHT, BALANCE_DATA_TRAIN, BALANCE_DATA_TEST, LAB_DATA)
		else:
			scores, scores_ad, scores_avg, ypred, ypre_ad, ytest  = two_stage_crossval(extracted_features, pd.Series(labels), 
				extracted_features_balanced, pd.Series(balance_label), None, None, 
				person_len, person_len_balanced, silence_indices, silence_indices_balanced, silence_indices_len, silence_indices_balanced_len, num_people, 0.5,
				TIME_WINDOW, SELECT_WEIGHT, BALANCE_DATA_TRAIN, BALANCE_DATA_TEST, LAB_DATA)
		scores = pd.DataFrame(scores)
		scores.columns = ['accuracy', 'precision', 'recall', 'weighted_accuracy', 'f1_score']
		# scores.to_csv('results_crossv_' + file_params + '_2stage.csv', index=False)
		scores.to_csv('results_crossv_' + file_params + '_' + str(num) + '.csv', index=False)

		scores_ad = pd.DataFrame(scores_ad)
		scores_ad.columns = ['accuracy', 'precision', 'recall', 'weighted_accuracy', 'f1_score']
		scores_ad.to_csv('results_ad_crossv_' + file_params + '_' + str(num) + '.csv', index=False)

		scores_avg = pd.DataFrame(scores_avg)
		scores_avg.columns = ['accuracy', 'precision', 'recall', 'weighted_accuracy', 'f1_score']
		scores_avg.to_csv('results_avg_crossv_' + file_params + '_' + str(num) + '.csv', index=False)

	ypred_temp = []
	for i in range(len(ypred)):
		for j in range(len(ypred[i])):
			ypred_temp.append(ypred[i][j])

	ypred_ad_temp = []
	for i in range(len(ypre_ad)):
		for j in range(len(ypre_ad[i])):
			ypred_ad_temp.append(ypre_ad[i][j])

	ytest_temp = []
	for i in range(len(ytest)):
		for j in range(len(ytest[i])):
			ytest_temp.append(ytest[i][j])

	ypred_write = [[0 for col in range(1)] for row in range(len(ypred_temp))]
	for ind, row in enumerate(ypred_temp):
		ypred_write[ind][0] = ypred_temp[ind]
	with open('ypred_'+ file_params +'.csv', 'w') as csvfile:
		writer = csv.writer(csvfile,lineterminator='\n') 
		writer.writerows(ypred_write)
	csvfile.close()

	ypred_write_ad = [[0 for col in range(1)] for row in range(len(ypred_ad_temp))]
	for ind, row in enumerate(ypred_ad_temp):
		ypred_write_ad[ind][0] = ypred_ad_temp[ind]
	with open('ypred_ad_'+ file_params +'.csv', 'w') as csvfile:
		writer = csv.writer(csvfile,lineterminator='\n') 
		writer.writerows(ypred_write_ad)
	csvfile.close()

	ytest_write = [[0 for col in range(1)] for row in range(len(ytest_temp))]
	for ind, row in enumerate(ytest_temp):
		ytest_write[ind][0] = ytest_temp[ind]
	with open('ytest_'+ file_params +'.csv', 'w') as csvfile:
		writer = csv.writer(csvfile,lineterminator='\n') 
		writer.writerows(ytest_write)
	csvfile.close()

def find_others_indices(timeseries, labels, windowsize):
	# calculate variance of silence data
	start = 0
	end = windowsize
	feature1 = []
	# feature2 = []

	for i in range(len(timeseries) // windowsize):

		feature1.append(np.var(timeseries[start:end]))
		# feature1.append(feature_calculators.kurtosis(timeseries[start:end]))
		# feature1.append(feature_calculators.count_above_mean(timeseries[start:end]))
		# feature1.append(feature_calculators.absolute_sum_of_changes(timeseries[start:end]))
		# feature1.append(feature_calculators.skewness(timeseries[start:end]))
		# feature1.append(feature_calculators.last_location_of_maximum(timeseries[start:end]))
		# feature1.append(feature_calculators.longest_strike_below_mean(timeseries[start:end]))
		# feature1.append(feature_calculators.number_peaks(timeseries[start:end], n=1))
		# feature1.append(feature_calculators.number_peaks(timeseries[start:end], n=3))
		# feature1.append(feature_calculators.number_peaks(timeseries[start:end], n=5))
		
		# feature2.append(feature_calculators.absolute_sum_of_changes(timeseries[start:end]))
		start = end
		end += windowsize

	# calculate variance and average
	feature1 = np.asarray(feature1)
	# feature2 = np.asarray(feature2)
	# others_indices = np.where(labels == 2)      # all non-eating
	# others_indices = np.where(np.logical_or(labels == 1, labels == 2))		# talking and silence
	# avg1 = np.average(feature1[others_indices])
	# avg2 = np.average(feature2[others_indices])

	# with open('threshold.txt', 'w') as thresfile:
	# 	thresfile.write(str(avg1))

	avg1 = np.loadtxt('threshold.txt')

	# find all others labels that meet the requirement, ignore other labels
	# all_obvious_others = np.where(np.logical_or(feature1 < avg1, feature2 > avg2))
	all_obvious_others = np.where(feature1 < avg1)
	return all_obvious_others
	# return np.intersect1d(all_obvious_others, others_indices)


def  concat_files(folders):
	all_data = []
	all_label = []
	all_data_balanced = []
	all_label_balanced = []
	person_len = []
	person_len_balanced = []
	all_silence_indices = []
	all_silence_indices_balanced = []
	silence_indices_len = []
	silence_indices_balanced_len = []
	for folder in folders:
		person_data = []
		person_label =[]
		person_data_balanced = []
		person_label_balanced =[]
		person_data += combine(folder, ['data.csv'], COLLECTION_RATE, SAMPLING_RATE)
		with open(os.path.join(folder, 'labels_1s.csv'), 'r') as datafile:
			print(os.path.join(folder, 'labels_1s.csv'))
			for row in csv.reader(datafile, delimiter=','):
				person_label.append(row)
		for i in range(len(person_label)):
			person_label[i] = int(person_label[i][0])
		person_data_balanced, person_label_balanced = balance_data_generate(person_data, person_label)
		person_label = merge_label(person_label, time_window_label, 0)
		person_label_balanced = merge_label(person_label_balanced, time_window_label, 0)
		# if USE_OTHERS:
		# 	person_data += combine(folder, REQUIRED_OTHER_FILES, COLLECTION_RATE, SAMPLING_RATE)

		# normalize before
		# person_data = normalize(np.concatenate(person_data).reshape(1, -1), axis=1).ravel()
		person_data = preprocessing.robust_scale(person_data, axis=0, with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0), copy=True)
		person_data_balanced = preprocessing.robust_scale(person_data_balanced, axis=0, with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0), copy=True)
		silence_indices = find_others_indices(person_data, person_label, int(SAMPLING_RATE * time_window_label))[0]
		silence_indices_balanced = find_others_indices(person_data_balanced, person_label_balanced, int(SAMPLING_RATE * time_window_label))[0]

		if DECIMAL_PLACE <= 7:
			person_data = np.around(np.array(person_data, dtype=np.float), decimals=DECIMAL_PLACE).tolist()
			person_data_balanced = np.around(np.array(person_data_balanced, dtype=np.float), decimals=DECIMAL_PLACE).tolist()
		person_len.append(int(len(person_data)/1500))
		person_len_balanced.append(int(len(person_data_balanced)/1500))
		all_data.append(person_data)
		all_label.append(person_label)
		all_data_balanced.append(person_data_balanced)
		all_label_balanced.append(person_label_balanced)
		all_silence_indices.append(silence_indices)
		all_silence_indices_balanced.append(silence_indices_balanced)
		silence_indices_len.append(len(silence_indices))
		silence_indices_balanced_len.append(len(silence_indices_balanced))

	all_data = np.concatenate(all_data)
	all_label = np.concatenate(all_label)
	all_data_balanced = np.concatenate(all_data_balanced)
	all_label_balanced = np.concatenate(all_label_balanced)
	all_silence_indices = np.concatenate(all_silence_indices)
	all_silence_indices_balanced = np.concatenate(all_silence_indices_balanced)
	return all_data, all_label, all_data_balanced, all_label_balanced, person_len, person_len_balanced, all_silence_indices, all_silence_indices_balanced, silence_indices_len, silence_indices_balanced_len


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
            if (i+1) % time_window_label == 0:
                j = j+1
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


def decimate(X, num):
	X_temp = []
	for i in range(len(X)):
		if (i % 2 == 0):
			X_temp.append(X[i])
	
	return X_temp

if __name__ == '__main__':
	main()