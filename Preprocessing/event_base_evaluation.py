#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import sys
import numpy as np
import pandas as pd
from adjust import adjust, adjust_mid
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN

import wardmetrics
from wardmetrics.core_methods import eval_events
from wardmetrics.utils import *
from wardmetrics.visualisations import *

def main():
	if len(sys.argv) < 4:
		print('Usage: ./event_base_evaluation.py ypred_xp.csv ytest_xp.csv person_len_xp.csv')
		exit(1)

	ypred = pd.read_csv(sys.argv[1], index_col=0, header=None)
	ytest = pd.read_csv(sys.argv[2], index_col=0, header=None)
	plen = pd.read_csv(sys.argv[3], index_col=0, header=None)

	ypred = np.array(ypred.index).tolist()
	ytest = np.array(ytest.index).tolist()

	# original label: 0: eat; 1:non-eat
	# yiyang label: 1:eatl 0:non-eat
	# need to switch 0 and 1 here to be consistent with the .csv files generated from Yiyang's code
	helper = len(ypred) * [1]
	ypred = [helper - ypred for helper, ypred in zip(helper, ypred)]
	ytest = [helper - ytest for helper, ytest in zip(helper, ytest)] 

	plen = np.array(plen.index).tolist()
	num_people = len(plen)

	print("3-sec", "eat", len(ytest)-sum(ytest), "non-eat:", sum(ytest))

	ypred_split = []
	ytest_split = []
	for num in range(num_people):
		p_start = sum(plen[0:num])
		p_end = sum(plen[0:num+1])
		ypred_split.append(ypred[p_start:p_end+1])
		ytest_split.append(ytest[p_start:p_end+1])

	# gap_len, drop_rate = param_optimize(ypred_split, ytest_split, num_people)

	ypred_all = []
	ytest_all = []
	gap_len = 15
	drop_rate = 0

	event_test_count_all = 0
	event_pred_count_all = 0
	event_false_detect_all = 0
	dur_ypred_all = []
	dur_ytest_all = []
	dur_false_detect_all = []
	ward_test = []
	ward_pred = []
	ward_fd = []

	noneat = 0
	eat = 0

	for num in range(num_people):

		# use overlapping method to merge labels
		# ****** need to double check adjust.py; whether 1:eating and 0:non-eating 
		ypred_temp = adjust_mid(20, 0.1, ypred_split[num])
		ytest_temp = adjust_mid(20, 0.1, ytest_split[num])

		noneat += sum(ytest_temp)
		eat += len(ytest_temp) - sum(ytest_temp)
		
		# Whether filter the peaks of different lengths (1, 2, 3, 4, 5)
		# ypred_temp = filter_1(ypred_temp)
		# ytest_temp = filter_1(ytest_temp)
		# ypred_temp = filter_2(ypred_temp)
		# ytest_temp = filter_2(ytest_temp)
		# ypred_temp = filter_3(ypred_temp)
		# ytest_temp = filter_3(ytest_temp)
		# ypred_temp = filter_4(ypred_temp)
		# ytest_temp = filter_4(ytest_temp)
		# ypred_temp = filter_5(ypred_temp)
		# ytest_temp = filter_5(ytest_temp)

		ypred_temp_origin = ypred_temp.copy()

		# # Plot ytest and ypred before event_trans
		# x = []
		# i = 0
		# for row in range(len(ytest_temp)):
		# 	x.append(i)
		# 	i = i+1
		# plt.figure()
		# plt.plot(x,ytest_temp, 'red')
		# plt.plot(x,ypred_temp)
		# plt.title('Before')
		# plt.show()

		# Generate events using ypred and ytest labels of each experiment
		ypred_temp = event_generate(ypred_temp, gap_len, drop_rate)
		ytest_temp = event_generate(ytest_temp, 15, 0)
		y_gt = event_generate(ytest_split, 300, 0)

		# print(ypred_temp, ytest_temp)

		# Generate intersection part and union part of two events
		y_intersec, y_union = event_union_generate(ypred_temp, ytest_temp)

		# # Plot ytest and ypred after event_trans
		# x = []
		# i = 0
		# for row in range(len(ytest_temp)):
		# 	x.append(i)
		# 	i = i+1
		# plt.figure()
		# plt.plot(x,ytest_temp, 'red')
		# plt.plot(x,ypred_temp, 'green')
		# plt.title('After')
		# plt.show()

		# event_test_count, event_pred_count, dur_ypred, dur_ytest = correct_detect(ypred_temp, ytest_temp)
		# event_test_count, event_pred_count = correct_detect(y_intersec, y_union)
		_, _, dur_ypred, dur_ytest = correct_detect(ypred_temp, ytest_temp)
		event_test_count, event_pred_count = correct_detect_union(y_intersec, y_union, ytest_temp)

		for item in dur_ypred:
			dur_ypred_all.append(item)
			w_item = [x + 239*num for x in item]
			ward_pred.append(w_item)

		for item in dur_ytest:
			dur_ytest_all.append(item)
			w_item = [x + 239*num for x in item]
			ward_test.append(w_item)

		# # Plot union and intersection parts of two events 
		# x = []
		# i = 0
		# for row in range(len(y_union)):
		# 	x.append(i)
		# 	i = i+1
		# plt.figure()
		# plt.plot(x,y_union, 'red')
		# plt.plot(x,y_intersec)
		# plt.show()

		event_false_detect, dur_false_detect = false_detect(ypred_temp, ytest_temp)
		for item in dur_false_detect:
			dur_false_detect_all.append(item)
			w_item = [x + 239*num for x in item]
			ward_fd.append(w_item)

		print('Number of test events_' + str(num+1) + ':', event_test_count)
		print('Number of pred events_' + str(num+1) + ':', event_pred_count)
		print('Number of false detect events_' + str(num+1) + ':', event_false_detect)
		event_test_count_all += event_test_count
		event_pred_count_all += event_pred_count
		event_false_detect_all += event_false_detect



		ytest_all += ytest_temp

	# ypred = event_generate(ypred)
	# ytest = event_generate(ytest)
	# event_test, event_pred = correct_detect(ypred, ytest)
	# print(event_test)
	# print(event_pred)
	# x_ = []
	# i = 0
	# for row in range(len(ytest)):
	# 	x_.append(i)
	# 	i = i+1
	# plt.figure()
	# plt.plot(x_,ytest, 'red')
	# plt.plot(x_,ytest_all)
	# plt.show()

	acc = event_pred_count_all/event_test_count_all if (event_test_count_all != 0) else 0
	print(event_pred_count_all, event_test_count_all)

	# print(event_test_count_all)
	# print(event_pred_count_all)
	# print(event_false_detect_all)
	
	# print(dur_ypred_all)
	# print(len(dur_ypred_all))
	# print(dur_ytest_all)
	# print(len(dur_ytest_all))
	# print(dur_false_detect_all)
	# print(len(dur_false_detect_all))

	np.savetxt('dur_ypred.csv', dur_ypred_all, fmt='%d', delimiter=',')
	np.savetxt('dur_ytest.csv', dur_ytest_all, fmt='%d', delimiter=',')
	# np.savetxt('dur_false_detect.csv', dur_false_detect_all, fmt='%d', delimiter=',')

	# np.savetxt('ward_test.csv', ward_test, fmt='%d', delimiter=',')
	# np.savetxt('ward_pred.csv', ward_pred, fmt='%d', delimiter=',')
	# np.savetxt('ward_fd.csv', ward_fd, fmt='%d', delimiter=',')


	# ****** ToDo: include the overlapping effect of window into considerations when calculate statistics of duration ******
	# Calculate the mean and standard deviation of delay and difference between ytest_events and ypred_events,
	dur_diff_mean, dur_diff_std, delay_mean, delay_std = duration_diff_and_delay(dur_ypred_all, dur_ytest_all)
	print('dur_diff_mean', dur_diff_mean)
	print('dur_diff_std', dur_diff_std)
	# print('delay_mean', delay_mean)
	# print('delay_std', delay_std)

	print("1-min","non-eat:", noneat, "eat:", eat)


"""
Generate events to make the gap between two adjoining events more than a specific time length.

:param X: the labels to generate events
:type X: list
:param gap_length: the gap lenth between two nearest events
:type gap_length: int
:param drop_rate: if the ratio of eating periods to the whole length in a event is smaller than drop_rate, drop this event
:type drop_rate: float
:return X: the events list generated from input labels
:return type: list
"""
def event_generate(X, gap_length, drop_rate):
	start_index = 0
	end_index = 0
	# If using non-overlapping method to merge labels the event_len = gap_length,
	# else if using pverlapping method the event_len = gap_length*2 - 1 to fit the overlapped evnet length
	# event_len = gap_length
	event_len = gap_length*2 - 1
	length = len(X)
	flag = 0
	flag_b = 0
	for num in range(event_len):
		X.append(1)
	i = 0
	# Find the index of first 0 in X
	while(i < length):
		if (X[0]==0 and flag == 0):
			flag = 1
			break
		if (X[i]==1 and X[i+1]==0 and flag == 0):
			flag = 1
			i+=1
			break
		else:
			i += 1
	while(i < length):
		# Choose thee next event_len numbers in X as sublist
		sublist = X[i:i+event_len]
		if (sublist.count(0) < len(sublist)*drop_rate):
			i += 1
			continue
		if (0 in sublist):
			if (flag_b == 0):
				start_index = i
				i = i + sublist.index(0)+1
				end_index = i
			else:
				i = i + sublist.index(0)+1
				flag_b = 0
		else:
			i += event_len
			flag_b = 1
		
		while(start_index<end_index):
			X[start_index] = 0
			start_index += 1
	X = X[:-event_len]

	return X

def correct_detect(ypred, ytest):
	start_index = 0
	end_index = 0

	start_ytest = 0
	end_ytest = 0
	start_ypred = 0
	end_ypred = 0
	
	event_all_count = 0
	evnet_pred_count = 0
	flag = 0
	dur_ytest = []
	dur_ypred = []

	length = len(ytest)
	ypred.append(1)
	ytest.append(1)
	i = 0
	while(i<length):
		if ((ytest[i]==1 and ytest[i+1]==0) or (ytest[0]==0 and flag ==0)):
			if (ytest[0]==0 and flag ==0):
				ytest_len = 1
				start_ytest = 0
			else:
				ytest_len = 0
				start_ytest = i+1
			if (ypred[0]==0 and flag ==0):
				ypred_len = 1
				start_ypred = 0
			else:
				ypred_len = 0
				if (ypred[i] == 0):
					start_ypred = find_former_index(ypred, i+1, 1) - 1
				elif (ypred[i] == 1):
					start_ypred = find_next_index(ypred, i+1, 0)

			flag = 1
			event_all_count += 1
			while(ytest[i+1] != 1):
				ytest_len += 1
				if (ypred[i+1] ==0):
					ypred_len += 1
				i+=1
			end_ytest = i
			if (ypred[i] == 0):
				end_ypred = find_next_index(ypred, i, 1) - 1 if (find_next_index(ypred, i, 1) != -1) else length
			elif (ypred[i] == 1):
				end_ypred = find_former_index(ypred, i, 0) if (find_former_index(ypred, i, 0) != -1) else 0

			dur_ypred.append([start_ypred, end_ypred])
			dur_ytest.append([start_ytest, end_ytest])

			# if (ypred_len > 0.76*ytest_len):
			if (ypred_len > 0.55*ytest_len):
				evnet_pred_count+=1
				dur_ypred.append([start_ypred, end_ypred])
				dur_ytest.append([start_ytest, end_ytest])
			i+=1
		else:
			i += 1


	return event_all_count, evnet_pred_count, dur_ypred, dur_ytest

def false_detect(ypred, ytest):
	start_index = 0
	end_index = 0
	length = len(ypred)
	count = 0
	flag = 0
	i = 0
	dur_ypred = []
	while(i < length):
		if (ypred[i] == 0):
			if (1 in ypred[i:]):
				ypred_temp = ypred[i:]
				start_index = ypred_temp.index(0) + i
				end_index = ypred_temp.index(1) + i
				i = ypred[i:].index(1) + i
			else:
				ypred_temp = ypred[i:]
				start_index = ypred_temp.index(0) + i
				end_index = length
				i = length

			ytest_sub = ytest[start_index:end_index]
			if ((0 in ytest_sub) == False):
				dur_ypred.append([start_index, end_index])
				count += 1
		else:
			i += 1

	return count, dur_ypred

def event_union_generate(ypred, ytest):
	y_union = []
	y_intersec = []
	for i in range(len(ypred)):
		if (ypred[i] == 0 and ytest[i] == 0):
			y_union.append(0)
			y_intersec.append(0)
		elif (ypred[i] == 0 and ytest[i] == 1):
			y_union.append(0)
			y_intersec.append(1)
		elif (ypred[i] == 1 and ytest[i] == 0):
			y_union.append(0)
			y_intersec.append(1)
		elif (ypred[i] == 1 and ytest[i] == 1):
			y_union.append(1)
			y_intersec.append(1)
	return y_intersec, y_union
	

def correct_detect_union(y_intersec, y_union, ytest):
	event_union_num = event_count(y_union)
	event_ytest_num = event_count(ytest)
	event_test_count, event_pred_count, _, _ = correct_detect(y_intersec, y_union)
	if (event_union_num != event_ytest_num):
		event_test_count = event_ytest_num

	return event_test_count, event_pred_count

def event_count(X):
	count = 0
	flag = 0
	length = len(X)
	X.append(1)
	i = 0
	while(i<length):
		if ((X[i]==1 and X[i+1]==0) or (X[0]==0 and flag ==0)):
			flag = 1
			count += 1
			while(X[i+1] != 1):
				i+=1
			i+=1
		else:
			i += 1
	X.pop()
	return count

def filter_1(X):
	length = len(X)
	if ((X[1]==X[2]) and (X[0]!=X[1])):
		X[0] = X[1]
	if ((X[-2]==X[-3]) and (X[-1]!=X[-2])):
		X[-1] = X[-2]
	i = 2
	while(i < length-1):
		if ((X[i-1]==X[i+1]) and (X[i]!=X[i+1])):
			X[i] = X[i+1]
		i += 1
	return X

def filter_2(X):
	length = len(X)
	if ((X[0]==X[1]) and (X[2]==X[3]==X[4]) and (X[1]!=X[2])):
		X[0] = X[2]
		X[1] = X[2]
	if ((X[-1]==X[-2]) and (X[-3]==X[-4]==X[-5]) and (X[-2]!=X[-3])):
		X[-1] = X[-3]
		X[-2] = X[-3]
	i = 2
	while(i < length-1):
		if ((X[i-2]==X[i+1]) and (X[i-1]==X[i]) and (X[i-2]!=X[i-1])):
			X[i-1] = X[i+1]
			X[i] = X[i+1]
		i += 1
	return X

def filter_3(X):
	length = len(X)
	if ((X[0]==X[1]==X[2]) and (X[3]==X[4]==X[5]==X[6]) and (X[2]!=X[3])):
		X[0] = X[3]
		X[1] = X[3]
		X[2] = X[3]
	if ((X[-1]==X[-2]==X[-3]) and (X[-4]==X[-5]==X[-6]==X[-7]) and (X[-3]!=X[-4])):
		X[-1] = X[-4]
		X[-2] = X[-4]
		X[-3] = X[-4]
	i = 2
	while(i < length-2):
		if ((X[i-2]==X[i+2]) and (X[i-1]==X[i]==X[i+1]) and (X[i-2]!=X[i-1])):
			X[i-1] = X[i+2]
			X[i] = X[i+2]
			X[i+1] = X[i+2]
		i += 1
	return X

def filter_4(X):
	length = len(X)
	if ((X[0]==X[1]==X[2]==X[3]) and (X[4]==X[5]==X[6]==X[7]==X[8]) and (X[3]!=X[4])):
		X[0] = X[4]
		X[1] = X[4]
		X[2] = X[4]
		X[3] = X[4]
	if ((X[-1]==X[-2]==X[-3]==X[-4]) and (X[-5]==X[-6]==X[-7]==X[-8]==X[-9]) and (X[-4]!=X[-5])):
		X[-1] = X[-5]
		X[-2] = X[-5]
		X[-3] = X[-5]
		X[-4] = X[-5]
	i = 2
	while(i < length-3):
		if ((X[i-2]==X[i+3]) and (X[i-1]==X[i]==X[i+1]==X[i+2]) and (X[i-2]!=X[i-1])):
			X[i-1] = X[i+3]
			X[i] = X[i+3]
			X[i+1] = X[i+3]
			X[i+2] = X[i+3]
		i += 1
	return X

def filter_5(X):
	length = len(X)
	if ((X[0]==X[1]==X[2]==X[3]==X[4]) and (X[5]==X[6]==X[7]==X[8]==X[9]==X[10]) and (X[4]!=X[5])):
		X[0] = X[5]
		X[1] = X[5]
		X[2] = X[5]
		X[3] = X[5]
		X[4] = X[5]
	if ((X[-1]==X[-2]==X[-3]==X[-4]==X[-5]) and (X[-6]==X[-7]==X[-8]==X[-9]==X[-10]==X[11]) and (X[-5]!=X[-6])):
		X[-1] = X[-6]
		X[-2] = X[-6]
		X[-3] = X[-6]
		X[-4] = X[-6]
		X[-5] = X[-6]
	i = 3
	while(i < length-3):
		if ((X[i-3]==X[i+3]) and (X[i-2]==X[i-1]==X[i]==X[i+1]==X[i+2]) and (X[i-3]!=X[i-2])):
			X[i-2] = X[i+3]
			X[i-1] = X[i+3]
			X[i] = X[i+3]
			X[i+1] = X[i+3]
			X[i+2] = X[i+3]
		i += 1
	return X

def param_optimize(ypred_split, ytest_split, num_people):
	gap_len_ytest = 1
	result_all = []
	counter = 0
	gap_len = 1
	while (gap_len<=15):
		drop_rate = 0
		while (drop_rate<1):
			event_test_count_all = 0
			event_pred_count_all = 0
			event_false_detect_all = 0
			for num in range(num_people):
				ypred_temp = adjust_mid(20, 0.1, ypred_split[num])
				ytest_temp = adjust_mid(20, 0.1, ytest_split[num])
				# ypred_temp = filter_1(ypred_temp)
				# ytest_temp = filter_1(ytest_temp)
				# ypred_temp = filter_2(ypred_temp)
				# ytest_temp = filter_2(ytest_temp)
				# ypred_temp = filter_3(ypred_temp)
				# ytest_temp = filter_3(ytest_temp)
				# ypred_temp = filter_4(ypred_temp)
				# ytest_temp = filter_4(ytest_temp)
				# ypred_temp = filter_5(ypred_temp)
				# ytest_temp = filter_5(ytest_temp)
				ypred_temp = event_generate(ypred_temp, gap_len, drop_rate)
				ytest_temp = event_generate(ytest_temp, 15, 0)
				y_intersec, y_union = event_union_generate(ypred_temp, ytest_temp)

				event_test_count, event_pred_count = correct_detect_union(y_intersec, y_union, ytest_temp)
				event_false_detect = false_detect(ypred_temp, ytest_temp)
				event_test_count_all += event_test_count
				event_pred_count_all += event_pred_count
				event_false_detect_all += event_false_detect
				counter += 1
			acc = 2*event_pred_count_all/(2*event_pred_count_all + (event_test_count_all-event_pred_count_all) + event_false_detect_all)
			result_temp = [gap_len, drop_rate, acc]
			result_all.append(result_temp)
			drop_rate += 0.05
		gap_len += 1
	acc_all = []
	for item in result_all:
		acc_all.append(item[2])
		if (item[2] > 0.6):
			print(item)
	print(result_all[acc_all.index(max(acc_all))])
	print("counter:", counter)
	gap_len_best = result_all[acc_all.index(max(acc_all))][0]
	drop_rate_best = result_all[acc_all.index(max(acc_all))][1]

	return gap_len_best, drop_rate_best

def find_former_index(X, index, num):
	while (index >= 0):
		if (X[index] == num):
			return index
		else:
			index -= 1
	return -1

def find_next_index(X, index, num):
	while (index < len(X)):
		if (X[index] == num):
			return index
		else:
			index += 1
	return -1

def duration_diff_and_delay(dur_ypred, dur_ytest):
	start_diff = []
	end_diff = []
	diff = []
	for i in range(len(dur_ypred)):
		start_diff.append(abs(dur_ypred[i][0]-dur_ytest[i][0]))
		end_diff.append(abs(dur_ypred[i][1]-dur_ytest[i][1]))
		diff.append(abs(dur_ypred[i][0]-dur_ytest[i][0]) + abs(dur_ypred[i][1]-dur_ytest[i][1]))
	dur_diff_mean = np.mean(diff)
	dur_diff_std = np.std(diff)
	delay_mean = np.mean(start_diff)
	delay_std = np.std(start_diff)

	return dur_diff_mean, dur_diff_std, delay_mean, delay_std

if __name__ == '__main__':
	main()
