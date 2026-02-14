#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Calculate the weighted accuracy.
def weighted_accuracy(ytest, ypred):
	tp = 0
	tn = 0
	fp = 0
	fn = 0
	eat_counter = 0
	all_counter = 0
	for i in range(len(ypred)):
		if (ypred[i] == 0):
			if (ytest[i] == 0):
				tp += 1
			elif (ytest[i] == 1):
				fp += 1
		elif (ypred[i] == 1):
			if (ytest[i] == 0):
				fn += 1
			elif (ytest[i] == 1):
				tn += 1
		if (ytest[i] == 0):
			eat_counter += 1
		all_counter += 1

	w = (all_counter - eat_counter)/eat_counter
	w_acc = (w*tp + tn)/(w*(tp+fn) + fp + tn)
	return w_acc