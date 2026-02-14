#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import configparser

import numpy as np
import pandas as pd

from combine import combine
from compare import compare
from convert import convert, sw_convert
from highpass import highpass
from label_generator import generate_label
from two_stage_crossval import two_stage_crossval
from extractor import extract_10_features_rfe, extract_10_features_tsfresh

from tqdm import tqdm
from tsfresh import extract_features
from tsfresh.feature_extraction import feature_calculators
from tsfresh import select_features
from sklearn.preprocessing import normalize, MinMaxScaler

REQUIRED_EAT_FILES = None
REQUIRED_EAT_FILES_CRISPY = None
REQUIRED_OTHER_FILES = None
ALL_REQUIRED_FILES = None
USE_OTHERS = False

OPTIMIZATION_METHOD = None

DECIMAL_PLACE = None

COLLECTION_RATE = None
SAMPLING_RATE = None
windowsize = None
stepsize = None

USE_EMG = False
TEN_FEATURES = False


def main():
	if len(sys.argv) < 2:
		print('Usage: ./giant_panda.py folder_name_1 folder_name_2 ...')
		exit(1)

	load_params()
	print('Is %susing emg' % ('NOT ' if not USE_EMG else ''))
	print('Is %susing others' % ('NOT ' if not USE_OTHERS else ''))

	folders = sys.argv[1:]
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
	filtered_data = class_data
	# filtered_data = highpass(class_data, sampling_rate=SAMPLING_RATE)

	# export csv files for running two-stage C++ experiments
	# pd.Series(np.asarray(filtered_data)[:,0]).to_csv('hpRawData.csv', index=False, header=False)
	# return

	del class_data  # remove unused

	print('Converting data...')
	if OPTIMIZATION_METHOD == 'mv':
		timeseries = convert(filtered_data, SAMPLING_RATE, use_emg=USE_EMG)
	else:
		samples_per_window = int(SAMPLING_RATE * (windowsize / 1000.0))
		samples_per_step = int(SAMPLING_RATE * (stepsize / 1000.0))
		timeseries = sw_convert(filtered_data, samples_per_window, samples_per_step, use_emg=USE_EMG)

	del filtered_data

	ids = []
	for i in range(len(timeseries)):
		if OPTIMIZATION_METHOD == 'mv':
			ids.append(i // windowsize + 1)
		else:
			ids.append(i // samples_per_window + 1)
	timeseries['id'] = ids

	# find indices of confident silence windows
	print('Finding silence...')
	contact = timeseries[timeseries.columns[2]]
	if OPTIMIZATION_METHOD == 'mv':
		silence_indices = find_others_indices(contact, labels, windowsize)[0]
	else:
		silence_indices = find_others_indices(contact, labels, samples_per_window)[0]

	# silence indices export
	"""
	with open('silence_indices.txt', 'w') as ypredfile:
		ypredfile.write(str(silence_indices))
	"""
	
	# extract features
	print('Extracting features...')
	if TEN_FEATURES:
		extracted_features = extract_10_features_tsfresh(timeseries, samples_per_window)
		# extracted_features = extract_10_features_rfe(timeseries, samples_per_window)
	else:
		raw_features = extract_features(timeseries, column_id='id', column_sort='time')
		# remove columns with NaN
		raw_features.dropna(axis=1, inplace=True)
		extracted_features = select_features(raw_features, labels)

	# account for potential miscommunication between workers and managers
	# extracted_features.sort_index(0, inplace=True)

	# remove index related features
	"""
	for feature in extracted_features.columns.values:
		if 'index' in feature:
			extracted_features.drop(feature, axis=1, inplace=True)
	"""
	print(extracted_features)

	# file_params = str(num_people) + 'p_' + str(windowsize) + 'ms_' + str(SAMPLING_RATE) + 'hz_'
	# file_params += ('10bit' if DECIMAL_PLACE < 7 else '24bit')
	# extracted_features.to_csv('features_crossv_' + file_params + '_2stage.csv', index=True, header=True)
	# np.savetxt('silence_indices_' + file_params + '.csv', silence_indices, fmt='%d', delimiter=',')
	# np.savetxt('labels_' + file_params + '.csv', labels, fmt='%d', delimiter=',')
	file_params = str(num_people) + 'p_'

	if TEN_FEATURES:
		extracted_features.to_csv('features_subset_crossv_' + file_params + '.csv', index=True, header=True)
	else:
		extracted_features.to_csv('features_all_crossv_' + file_params + '.csv', index=True, header=True)
	np.savetxt('silence_indices_' + file_params + '.csv', silence_indices, fmt='%d', delimiter=',')
	np.savetxt('labels_' + file_params + '.csv', labels, fmt='%d', delimiter=',')

	# To start half way
	# num_people = 4
	# extracted_features = pd.read_csv('features_crossv_20p_3000ms_500hz_24bit_2stage.csv', index_col=0, header=0)
	# labels = np.loadtxt('labels_20p_3000ms_500hz_24bit.csv', dtype=int, delimiter=',')
	# silence_indices = np.loadtxt('silence_indices_20p_3000ms_500hz_24bit.csv', dtype=int, delimiter=',')

	# 2 stage cross validation
	stats, scores, ypred = two_stage_crossval(extracted_features, pd.Series(labels), silence_indices, num_people)

	compare(ypred, labels, scores, num_people)

	scores = pd.DataFrame(scores)
	scores.columns = ['accuracy', 'precision', 'recall']
	# scores.to_csv('results_crossv_' + file_params + '_2stage.csv', index=False)
	scores.to_csv('results_crossv_' + file_params + '.csv', index=False)

	stats = pd.DataFrame(stats).T
	stats.columns = ['FNR (eating -> others)', 'FPR (? -> eating)']
	# stats.to_csv('stats_crossv_' + file_params + '_2stage.csv', index=False)
	stats.to_csv('stats_crossv_' + file_params + '.csv', index=False)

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
	others_indices = np.where(labels == 2)      # all non-eating
	# others_indices = np.where(np.logical_or(labels == 1, labels == 2))		# talking and silence
	avg1 = np.average(feature1[others_indices])
	# avg2 = np.average(feature2[others_indices])

	with open('threshold.txt', 'w') as thresfile:
		thresfile.write(str(avg1))

	# find all others labels that meet the requirement, ignore other labels
	# all_obvious_others = np.where(np.logical_or(feature1 < avg1, feature2 > avg2))
	all_obvious_others = np.where(feature1 < avg1)
	return all_obvious_others
	# return np.intersect1d(all_obvious_others, others_indices)


def concat_files(folders):
	all_data = []
	for folder in folders:
		person_data = []
		# eat data
		person_data += combine(folder, REQUIRED_EAT_FILES, COLLECTION_RATE, SAMPLING_RATE)
		# talk data
		person_data += combine(folder, ['talk.csv'], COLLECTION_RATE, SAMPLING_RATE)
		# silence data
		person_data += combine(folder, ['silence.csv'], COLLECTION_RATE, SAMPLING_RATE)
		# walk data
		person_data += combine(folder, ['walk.csv'], COLLECTION_RATE, SAMPLING_RATE)

		if USE_OTHERS:
			person_data += combine(folder, REQUIRED_OTHER_FILES, COLLECTION_RATE, SAMPLING_RATE)

		min_max_scaler = MinMaxScaler()
		person_data = np.concatenate(min_max_scaler.fit_transform(np.concatenate(person_data).reshape(-1, 1)))
		# person_data = normalize(np.concatenate(person_data).reshape(1, -1), axis=1, norm='l2').ravel()

		if DECIMAL_PLACE <= 7:
			person_data = np.around(np.array(person_data, dtype=np.float), decimals=DECIMAL_PLACE).tolist()

		all_data.append(person_data)
	all_data = np.concatenate(all_data)
	return all_data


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

	global DECIMAL_PLACE
	DECIMAL_PLACE = int(config['DATA']['decimal_place'])

	global COLLECTION_RATE
	COLLECTION_RATE = int(config['FEATURES']['collection_rate'])
	global SAMPLING_RATE
	SAMPLING_RATE = int(config['FEATURES']['sampling_rate'])

	global USE_EMG
	USE_EMG = True if config['FEATURES']['use_emg'] == 'True' else False
	global TEN_FEATURES
	TEN_FEATURES = True if config['FEATURES']['ten_features'] == 'True' else False
	global USE_OTHERS
	USE_OTHERS = True if config['FEATURES']['all_classes'] == 'True' else False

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