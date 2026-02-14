#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import sys

import numpy as np
import pandas as pd

from operator import add

from sklearn import linear_model
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.utils import shuffle

from tsfresh import select_features
from tsfresh.utilities.dataframe_functions import impute

from majorityvoting import MajorityVoting


def calc_one_2_one(yall, ypred):
	yall = yall.as_matrix()
	ypred = np.array(ypred)

	eat_indices = np.where(yall == 0)
	talk_indices = np.where(yall == 1)
	silence_indices = np.where(yall == 2)
	drink_indices = np.where(yall == 3)
	dbreath_indices = np.where(yall == 4)
	cough_indices = np.where(yall == 5)
	sniffle_indices = np.where(yall == 6)
	laugh_indices = np.where(yall == 7)
	walk_indices = np.where(yall == 8)

	fprs = []
	for i in [talk_indices, silence_indices, drink_indices, dbreath_indices, cough_indices, sniffle_indices, laugh_indices, walk_indices]:
		# false positive rate
		fpr = len(np.where(ypred[i] == 0)[0]) / len(i[0])
		fprs.append(fpr)

	fnr = len(np.where(ypred[eat_indices] == 1)[0]) / len(ypred[eat_indices])
	return (fnr, fprs)

def two_stage_crossval(features_train, labels_train, silence_indices, num_people):
	# reduce 3 classes to 2
	labels_binary = labels_train.copy()
	labels_binary.replace(2, 1, inplace=True)
	labels_binary.replace(3, 1, inplace=True)
	labels_binary.replace(4, 1, inplace=True)
	labels_binary.replace(5, 1, inplace=True)
	labels_binary.replace(6, 1, inplace=True)
	labels_binary.replace(7, 1, inplace=True)
	labels_binary.replace(8, 1, inplace=True)

	clf = linear_model.LogisticRegression(C=1e5)

	kf = KFold(n_splits=num_people, shuffle=False)
	kf.get_n_splits(features_train)

	accuracy = []
	scores = []
	one2one = []
	ypred_all = []

	#y_result = []

	for train_index, test_index in kf.split(features_train):
		#intersect = np.intersect1d(train_index, silence_indices)

		# remove those ones that were removed
		#train_index = np.delete(train_index, intersect)

		# remember the confident silence indices in test_index
		replace_indices = []
		for i in silence_indices:
		 	if len(np.where(test_index == i)[0]) >= 1:
		 		replace_indices.append(np.where(test_index == i)[0][0])

		xtrain, xtest = features_train.iloc[train_index], features_train.iloc[test_index]
		ytrain, ytest = labels_binary.iloc[train_index], labels_binary.iloc[test_index]
		yall = labels_train.iloc[test_index]
		
		# remove 0's and NaN's
		impute(xtrain)
		impute(xtest)

		xtrain.reset_index(drop=True, inplace=True)
		ytrain.reset_index(drop=True, inplace=True)
		# xtrain = select_features(xtrain, ytrain)

		xtest = xtest[xtrain.columns]
		# xtrain, ytrain = shuffle(xtrain, ytrain, random_state=0)

		clf.fit(xtrain, ytrain)
		ypred = clf.predict(xtest)

		ypred = np.array(ypred)
		np.put(ypred, replace_indices, [1])

		# for num in ypred:
		#	y_result.append(num)

		ascore = accuracy_score(ytest, ypred)
		pscore = precision_score(ytest, ypred)
		rscore = recall_score(ytest, ypred)
		scores.append([ascore, pscore, rscore])

		accuracy.append(ascore)
		print(str(ascore) + '\n')

		one2one.append(calc_one_2_one(yall, ypred))

		ypred_all.append(ypred.tolist())

	# two-stage (1st: var; 2nd: lr) result
	"""
	with open('y_result_b.txt', 'w') as y_resultfile:
		for i in range(len(y_result)):
			y_resultfile.write(str(y_result[i]))
			y_resultfile.write("\n")
	"""
	
	# temp
	print(accuracy)
	print('Average scroe %s' % str(sum(accuracy) / len(accuracy)))

	fnr_sum = 0
	fpr_sums = [0, 0, 0, 0, 0, 0, 0, 0]
	for i in one2one:
		fnr_sum += i[0]
		fpr_sums = map(add, fpr_sums, i[1])
	
	fnr_sum /= num_people
	fpr_sums = [fpr_sum / num_people for fpr_sum in fpr_sums]

	# return [[fnr_sum] * 8, fpr_sums], scores
	return [[fnr_sum] * 8, fpr_sums], scores, ypred_all