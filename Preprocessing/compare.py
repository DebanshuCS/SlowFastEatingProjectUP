#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv
import numpy as np
import pandas as pd

def compare(ypred, labels, scores, num_people):
	compare_result = []
	for num in range(num_people):
		start_compare = 0
		end_compare = 1160

		eat_counter = 0
		talk_counter = 0
		silence_counter = 0
		drink_counter = 0
		dbreath_counter = 0
		cough_counter = 0
		sniffle_counter = 0
		laugh_counter = 0
		walk_counter = 0

		eat_num = 0
		talk_num = 0
		silence_num = 0
		drink_num = 0
		dbreath_num = 0
		cough_num = 0
		sniffle_num = 0
		laugh_num = 0
		walk_num = 0

		label_compare = labels[start_compare:end_compare]

		if (num == num_people - 1):
			length = len(label_compare) -1
		else:
			length = len(label_compare)
		for i in range(length):
			if (label_compare[i] == 0):
				eat_counter += 1;
				if (ypred[num][i] == 0):
					eat_num += 1;
			if (label_compare[i] == 1):
				talk_counter += 1;
				if (ypred[num][i] == 1):
					talk_num += 1;
			if (label_compare[i] == 2):
				silence_counter += 1;
				if (ypred[num][i] == 1):
					silence_num += 1;
			if (label_compare[i] == 3):
				drink_counter += 1;
				if (ypred[num][i] == 1):
					drink_num += 1;
			if (label_compare[i] == 4):
				dbreath_counter += 1;
				if (ypred[num][i] == 1):
					dbreath_num += 1;
			if (label_compare[i] == 5):
				cough_counter += 1;
				if (ypred[num][i] == 1):
					cough_num += 1;
			if (label_compare[i] == 6):
				sniffle_counter += 1;
				if (ypred[num][i] == 1):
					sniffle_num += 1;
			if (label_compare[i] == 7):
				laugh_counter += 1;
				if (ypred[num][i] == 1):
					laugh_num += 1;
			if (label_compare[i] == 8):
				walk_counter += 1;
				if (ypred[num][i] == 1):
					walk_num += 1;

		if(eat_counter == 0):
			eat_counter = 1
		if(talk_counter == 0):
			talk_counter = 1
		if(silence_counter == 0):
			silence_counter = 1
		if(drink_counter == 0):
			drink_counter = 1
		if(dbreath_counter == 0):
			dbreath_counter = 1
		if(cough_counter == 0):
			cough_counter = 1
		if(sniffle_counter == 0):
			sniffle_counter = 1
		if(laugh_counter == 0):
			laugh_counter = 1
		if(walk_counter == 0):
			walk_counter = 1

		temp_result = []
		temp_result.append(scores[num][0])
		temp_result.append(eat_num/eat_counter)
		temp_result.append(talk_num/talk_counter)
		temp_result.append(silence_num/silence_counter)
		temp_result.append(drink_num/drink_counter)
		temp_result.append(dbreath_num/dbreath_counter)
		temp_result.append(cough_num/cough_counter)
		temp_result.append(sniffle_num/sniffle_counter)
		temp_result.append(laugh_num/laugh_counter)
		temp_result.append(walk_num/walk_counter)

		compare_result.append(temp_result)

		if (num == num_people-2):
			start_compare = end_compare
			end_compare += 1159
	
	# np.savetxt("compare_result.csv", compare_result, delimiter=',')
	compare_result = pd.DataFrame(compare_result)
	compare_result.columns = ['ascore', 'eat', 'talk', 'silence', 'drink', 'dbreath', 'cough', 'sniffle', 'laugh', 'walk']
	compare_result.to_csv('compare_result.csv', index=False)