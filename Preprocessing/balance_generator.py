#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import csv
import sys
import os
import random
import itertools
import operator
"""
Generate balanced data and labels to make the number of 0 and 1 in labels equivalent.
The length of output arrays must be multiples of 3.

:param data: the original input data
:type window_num: list
:param label: the original input label
:type window_num: list
:return data: balanced data
:return type: list
:return label: balanced label
:return type: list
"""
def balance_data_generate(data, label, SAMPLING_RATE=500):
	# length = len(label)
	# data_temp = [[0 for col in range(500)] for row in range(length)]
	# for i in range(length):
	# 	for j in range(500):
	# 		data_temp[i][j] = data[500*i + j]
	# 		j += 1
	# 	i += 1
	# data = data_temp
	#
	# counter_0 = label.count(0)
	# data_0 = []
	# data_1 = []
	# for i in range(len(label)):
	# 	if (label[i] == 0):
	# 		data_0.append(data[i])
	# 	elif (label[i] == 1):
	# 		data_1.append(data[i])
	# 	i += 1
	#
	# data_1 = random.sample(data_1, counter_0)
	# data = data_0 + data_1
	#
	# label_0 = [0 for row in range(counter_0)]
	# label_1 = [1 for row in range(counter_0)]
	# label = label_0 + label_1
	#
	# data_result = []
	# for i in range(len(data)):
	# 	for j in range(len(data[i])):
	# 		data_result.append(data[i][j])
	# 		j += 1
	# 	i += 1
	# data = data_result
	#
	# while(len(data)%1500 != 0):
	# 	data.pop()
	# while(len(label)%3 != 0):
	# 	label.pop()

	return data, label

def balance_feature_generate(X, y):
	# length = len(y)
	# indices_0 = []
	# indices_1 = []
	# y = np.array(y).tolist()
	# counter_0 = y.count(0)
	# for i in range(len(y)):
	# 	if (y[i] == 0):
	# 		indices_0.append(i)
	# for i in range(length):
	# 	if (i not in indices_0):
	# 		indices_1.append(i)
	# indices_1 = random.sample(indices_1, counter_0)
	#
	# balance_feature = pd.DataFrame(columns=(X.columns.values))
	# count = 0
	# for ind, row in enumerate(indices_0):
	# 	balance_feature.loc[ind] = X.iloc[row]
	# 	count += 1
	# for num in indices_1:
	# 	balance_feature.loc[count] = X.iloc[num]
	# 	count += 1
	# balance_feature.to_csv('feature_test.csv', index=True, header=True)
	# balance_labels = []
	# for i in indices_0:
	# 	balance_labels.append(0)
	# for i in indices_1:
	# 	balance_labels.append(1)
	# return balance_feature, balance_labels
	return X,y


#requirement: len(data) == len(labels)
def balance_generate(rawdata, rawlabels):
	data = rawdata.copy()
	labels =rawlabels.copy()
	#caculate the minimum
	# SL = sorted((x, i) for i, x in enumerate(labels))
	# print('SL:', SL)
	# groups = itertools.groupby(SL, key=operator.itemgetter(0))
	# min_len = sys.maxsize
	# for _, iterator in groups:
	# 	len = 0
	# 	for row in iterator:
	# 		len += 1
	# 	min_len = min(min_len, len)
	data['class'] = labels
	g = data.groupby('class')
	data = pd.DataFrame(g.apply(lambda x: x.sample(g.size().min()).reset_index(drop=True)))
	labels = pd.Series(data['class'])
	data = data.drop(['class'],axis=1)
	return data ,labels