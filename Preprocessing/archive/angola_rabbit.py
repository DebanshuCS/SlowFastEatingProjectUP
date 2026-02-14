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
from two_stage_crossval import two_stage_crossval

from tqdm import tqdm
from tsfresh import extract_features
from tsfresh.feature_extraction import feature_calculators
from extractor import extract_10_features_rfe, extract_10_features_tsfresh

import stackimpact

OPTIMIZATION_METHOD = None

DECIMAL_PLACE = None

COLLECTION_RATE = None
SAMPLING_RATE = None
windowsize = None
stepsize = None

USE_EMG = False
TEN_FEATURES = False


def main():
	if len(sys.argv) < 3:
		print('Usage: ./giant_panda.py data.csv threshold.txt')
		exit(1)

	load_params()

	data = pd.DataFrame.from_csv(sys.argv[1], index_col=None, header=None)
	threshold = 0
	with open(sys.argv[2], 'r') as thresfile:
		for thres in thresfile:
			threshold = float(thres)
			break

	# filter low frequency noises
	filtered_data = highpass(data, sampling_rate=SAMPLING_RATE)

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
		others_indices = find_others_indices(contact, windowsize, threshold)
	else:
		others_indices = find_others_indices(contact, samples_per_window, threshold)
	

def find_others_indices(timeseries, windowsize, threshold):
	# calculate variance of silence data
	start = 0
	end = windowsize
	feature1 = []
	# feature2 = []
	for i in range(len(timeseries) // windowsize):
		feature1.append(feature_calculators.kurtosis(timeseries[start:end]))
		# feature2.append(feature_calculators.absolute_sum_of_changes(timeseries[start:end]))
		start = end
		end += windowsize

	# calculate variance and average
	feature1 = np.asarray(feature1)
	# feature2 = np.asarray(feature2)
	avg1 = threshold
	# avg1 = np.average(feature1[others_indices])
	# avg2 = np.average(feature2[others_indices])

    # find all others labels that meet the requirement, ignore other labels
    # all_obvious_others = np.where(np.logical_or(feature1 < avg1, feature2 > avg2))
	all_obvious_others = np.where(feature1 < avg1)
	return all_obvious_others


def load_params():
	config = configparser.ConfigParser()
	config.read('config.ini')

	global DECIMAL_PLACE
	DECIMAL_PLACE = int(config['DATA']['decimal_place'])

	global COLLECTION_RATE
	COLLECTION_RATE = int(config['FEATURES']['collection_rate'])
	global SAMPLING_RATE
	SAMPLING_RATE = int(config['FEATURES']['sampling_rate'])

	global USE_EMG
	USE_EMG = True if config['FEATURES']['use_emg'] == 'True' else False
	TEN_FEATURES = True if config['FEATURES']['ten_features'] == 'True' else False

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