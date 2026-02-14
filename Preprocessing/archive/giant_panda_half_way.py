#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import configparser

import numpy as np
import pandas as pd

from combine import combine
from convert import convert, sw_convert
from highpass import highpass
from label_generator import generate_label
from two_stage_crossval import two_stage_crossval

from tqdm import tqdm
from tsfresh import extract_features
from tsfresh.feature_extraction import feature_calculators
from tsfresh import select_features
from extractor import extract_10_features_rfe, extract_10_features_tsfresh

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
	num_people = 4

	file_params = str(num_people) + 'p_' + str(windowsize) + 'ms_' + str(SAMPLING_RATE) + 'hz_'
	file_params += ('10bit')

	# To start half way
	num_people = 4
	extracted_features = pd.read_csv('features_crossv_4p_3000ms_500hz_10bit_2stage.csv', index_col=0, header=0)
	labels = np.loadtxt('labels_4p_3000ms_500hz_10bit.csv', dtype=int, delimiter=',')
	silence_indices = np.loadtxt('silence_indices_4p_3000ms_500hz_10bit.csv', dtype=int, delimiter=',')

	# 2 stage cross validation
	stats, scores = two_stage_crossval(extracted_features, pd.Series(labels), silence_indices, num_people)

	scores = pd.DataFrame(scores)
	scores.columns = ['accuracy', 'precision', 'recall']
	scores.to_csv('results_crossv_' + file_params + '_2stage.csv', index=False)

	stats = pd.DataFrame(stats).T
	stats.columns = ['FNR (eating -> others)', 'FPR (? -> eating)']
	stats.to_csv('stats_crossv_' + file_params + '_2stage.csv', index=False)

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
		# eat data
		all_data += combine(folder, REQUIRED_EAT_FILES, COLLECTION_RATE, SAMPLING_RATE)
		# talk data
		all_data += combine(folder, ['talk.csv'], COLLECTION_RATE, SAMPLING_RATE)
		# silence data
		all_data += combine(folder, ['silence.csv'], COLLECTION_RATE, SAMPLING_RATE)
		# walk data
		all_data += combine(folder, ['walk.csv'], COLLECTION_RATE, SAMPLING_RATE)

		if USE_OTHERS:
			all_data += combine(folder, REQUIRED_OTHER_FILES, COLLECTION_RATE, SAMPLING_RATE)

		if DECIMAL_PLACE <= 7:
			all_data = np.around(np.array(all_data, dtype=np.float), decimals=DECIMAL_PLACE).tolist()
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