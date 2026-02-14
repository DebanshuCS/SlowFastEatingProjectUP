#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import sys

import numpy as np
import pandas as pd

from operator import add

from sklearn import linear_model, tree, ensemble, neighbors, svm, gaussian_process, neural_network, ensemble, \
    naive_bayes, discriminant_analysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.utils import shuffle
from tsfresh import select_features
from tsfresh.utilities.dataframe_functions import impute

from adjust import adjust, adjust_mid
from weighted_accuracy import weighted_accuracy
USED_SILENCE = True

def calc_one_2_one(yall, ypred):
    yall = yall.as_matrix()
    ypred = np.array(ypred)

    eat_indices = np.where(yall == 0)
    other_indices = np.where(yall == 1)

    fprs = []
    for i in [other_indices]:
        # false positive rate
        fpr = len(np.where(ypred[i] == 0)[0]) / len(i[0])
        fprs.append(fpr)

    fnr = len(np.where(ypred[eat_indices] == 1)[0]) / len(ypred[eat_indices])
    return (fnr, fprs)


def two_stage_crossval(features_train, labels_train, features_train_balanced, labels_train_balanced, features_train_lab,
                       labels_train_lab, person_len, person_len_balanced, silence_indices, silence_indices_balanced,
                       silence_indices_len, silence_indices_balanced_len, num_people, weight, timeWindow, SELECT_WEIGHT,
                       BALANCE_DATA_TRAIN, BALANCE_DATA_TEST, LAB_DATA, FOODFLAG):


    accuracy = []
    accuracy_ad = []
    precison = []
    precison_ad = []
    recall = []
    recall_ad = []
    weighted_acc = []
    weighted_acc_ad = []
    f1score = []
    f1score_ad = []

    scores = []
    scores_ad = []
    scores_avg = []
    ypred_all = []
    ypred_all_ad = []
    ytest_all = []

    # Rate for merging arrays
    rate = 0.1

    #  establish group array(index k indicate the group the data point belonged to) for balance or unbalanced

    # groups_balanced = []
    # k = 1
    # for i in range(num_people):
    #     for j in range(person_len_balanced[i]):
    #         groups_balanced.append(k)
    #     if i == num_people - 1:  # handle the  out-of-alignment situation
    #         while len(groups_balanced) < len(features_train_balanced):
    #             groups_balanced.append(k)
    #     k += 1

    groups = []
    k = 1
    for i in range(num_people):
        for j in range(person_len[i]):
            groups.append(k)
        if i == num_people - 1:
            while len(groups) < len(features_train):
                groups.append(k)
        k += 1

    # num = 100
    # groups = []
    # k = 1
    # Anum = 0
    # Bnum = 0
    # Cnum = 0
    # Dnum = 0
    # Enum = 0
    # Fnum = 0
    # for i in range(len(labels_train)):
    #     if labels_train[i] == 1 and Anum < num:
    #         groups.append(k)
    #         Anum += 1
    #     elif labels_train[i] == 2 and Bnum < num:
    #         groups.append(k)
    #         Bnum += 1
    #     elif labels_train[i] == 3 and Cnum < num:
    #         groups.append(k)
    #         Cnum += 1
    #     elif labels_train[i] == 4 and Dnum < num:
    #         groups.append(k)
    #         Dnum += 1
    #     elif labels_train[i] == 5 and Enum < num:
    #         groups.append(k)
    #         Enum += 1
    #     elif labels_train[i] == 6 and Fnum < num:
    #         groups.append(k)
    #         Fnum += 1
    #     else:
    #         groups.append(k + 2)
    #     if i == len(labels_train) // 2 - 1:
    #         Anum = 0
    #         Bnum = 0
    #         Cnum = 0
    #         Dnum = 0
    #         Enum = 0
    #         Fnum = 0
    # Split (balance or unbalanced)silence data according to different participant
    # return nested list [[silence_indices,...],[...],...]
    silence_indices_temp_1 = []
    start_index = 0
    for num in silence_indices_len:
        silence_indices_temp_2 = []
        i = 0
        while i < num:
            silence_indices_temp_2.append(silence_indices[start_index])
            start_index += 1
            i += 1
        silence_indices_temp_1.append(silence_indices_temp_2)
    silence_indices_split = silence_indices_temp_1
    for i in range(len(silence_indices_split)):
        for j in range(len(silence_indices_split[i])):
            silence_indices_split[i][j] += person_len[i] * i

    # silence_indices_balanced_temp_1 = []
    # start_index = 0
    # for num in silence_indices_balanced_len:
    #     silence_indices_balanced_temp_2 = []
    #     i = 0
    #     while i < num:
    #         silence_indices_balanced_temp_2.append(silence_indices_balanced[start_index])
    #         start_index += 1
    #         i += 1
    #     silence_indices_balanced_temp_1.append(silence_indices_balanced_temp_2)
    # silence_indices_balanced_split = silence_indices_balanced_temp_1
    # for i in range(len(silence_indices_balanced_split)):
    #     for j in range(len(silence_indices_balanced_split[i])):
    #         silence_indices_balanced_split[i][j] += person_len[i] * i

    #  !!! The following code may have problem about the behaviour of np.delete： so i add the axis =0 to the last parameter
    #  Get Remove_silence_indices before training for different train_index
    silence_indices_temp = []
    silence_indices_split_copy = silence_indices_split.copy()
    for i in range(len(silence_indices_split)):
        silence_indices_temp.append(np.concatenate(np.delete(silence_indices_split_copy, i,0)).tolist())
    silence_indices_split_rest = silence_indices_temp

    # silence_indices_balanced_temp = []
    # silence_indices_balanced_split_copy = silence_indices_balanced_split.copy()
    # for i in range(len(silence_indices_balanced_split)):
    #     silence_indices_balanced_temp.append(np.concatenate(np.delete(silence_indices_balanced_split_copy, i)).tolist())
    # silence_indices_split_balanced_rest = silence_indices_balanced_temp

    # groups = np.array([1, 2, 1, 3, 4, 5, 6, 7, 8, 9, 10, 10, 11, 12])
    logo = LeaveOneGroupOut()
    logo.get_n_splits(features_train, labels_train, groups)
    # logo_balanced = LeaveOneGroupOut()
    # logo_balanced.get_n_splits(features_train_balanced, labels_train_balanced, groups_balanced)

    # if SELECT_WEIGHT:
    #     weight = weight_optimize(features_train, labels_train, features_train_balanced, labels_train_balanced,
    #                              features_train_lab, timeWindow, SELECT_WEIGHT, BALANCE_DATA_TRAIN, BALANCE_DATA_TEST,
    #                              LAB_DATA, logo_balanced, groups_balanced, logo, groups, rate, labels_train_lab,
    #                              silence_indices_split, silence_indices_balanced_split, silence_indices_split_rest,
    #                              silence_indices_split_balanced_rest)

    # train_index_balanced = []
    # test_index_balanced = []
    # for train_index_temp, test_index_temp in logo_balanced.split(features_train_balanced, labels_train_balanced,
    #                                                              groups_balanced):
    #     train_index_balanced.append(train_index_temp)
    #     test_index_balanced.append(test_index_temp)
    person_counter = 0
    participants = [2, 3, 4, 6, 7, 12, 13, 14, 15, 16, 19, 20, 21, 22]
    for train_index, test_index in logo.split(features_train, labels_train, groups):
        clf = linear_model.LogisticRegression(C=1e5, class_weight={0: weight, 1: 1 - weight}, solver='saga')
        # clf = svm.SVC(gamma='scale')
        # clf = RandomForestClassifier(n_estimators=50)
        # clf = linear_model.SGDClassifier(loss="hinge", penalty="l2", max_iter=5)
        # clf = naive_bayes.GaussianNB()

        xtrain = features_train.iloc[train_index]
        ytrain = labels_train.iloc[train_index]

        xtest = features_train.iloc[test_index]
        ytest = labels_train.iloc[test_index]


        intersect = np.intersect1d(train_index, silence_indices_split_rest[person_counter])

        # remove those ones that were removed
        train_index = np.delete(train_index, intersect)

        # remember the confident silence indices in test_index
        replace_indices = []

        for i in silence_indices_split[person_counter]:
            if len(np.where(test_index == i)[0]) >= 1:
                replace_indices.append(np.where(test_index == i)[0][0])


        # remove 0's and NaN's
        impute(xtrain)
        impute(xtest)

        xtrain.reset_index(drop=True, inplace=True)
        ytrain.reset_index(drop=True, inplace=True)

        clf.fit(xtrain, ytrain)

        ypred = clf.predict(xtest)

        ypred = ypred.tolist()
        ytest = ytest.tolist()

        if USED_SILENCE:
            np.put(np.asarray(ypred), replace_indices, [1])

        #temp:
        yt_ad = adjust_mid(timeWindow, rate, ytest)
        ypred_ad = adjust_mid(timeWindow, rate, ypred)
        #.................................................................................


        # Results before merging
        ascore = accuracy_score(ytest, ypred)
        pscore = precision_score(ytest, ypred, average=None)
        rscore = recall_score(ytest, ypred, average=None)
        # wscore = weighted_accuracy(ytest, ypred, average=None)
        fscore = f1_score(ytest, ypred, average=None)
        scores.append([ascore, pscore, rscore, fscore])

        # Results after merging
        # rscore_ad = recall_score(yt_ad, ypred_ad, pos_label=0)
        # ascore_ad = accuracy_score(yt_ad, ypred_ad)
        # pscore_ad = precision_score(yt_ad, ypred_ad, pos_label=0)
        # wscore_ad = weighted_accuracy(yt_ad, ypred_ad)
        # fscore_ad = f1_score(yt_ad, ypred_ad, pos_label=0)
        # scores_ad.append([ascore_ad, pscore_ad, rscore_ad, wscore_ad, fscore_ad])

        #temp:
        rscore_ad = 1
        ascore_ad = 1
        pscore_ad = 1
        wscore_ad = 1
        fscore_ad = 1
        scores_ad.append([ascore_ad, pscore_ad, rscore_ad, wscore_ad, fscore_ad])
        #.................................................................................

        accuracy.append(ascore)
        accuracy_ad.append(ascore_ad)
        precison.append(pscore)
        precison_ad.append(pscore_ad)
        recall.append(rscore)
        recall_ad.append(rscore_ad)
        # weighted_acc.append(wscore)
        weighted_acc_ad.append(wscore_ad)
        f1score.append(fscore)
        f1score_ad.append(fscore_ad)

        ypred = np.array(ypred)
        ytest = np.array(ytest)

        ypred_ad = np.array(ypred_ad)
        yt_ad = np.array(yt_ad)

        ypred_all.append(ypred.tolist())
        ypred_all_ad.append(ypred_ad.tolist())
        ytest_all.append(ytest.tolist())

        # Get moments when ytest are different from ypred after merging
        diff_time_ad = get_diff_time(yt_ad, ypred_ad)
        diff_time_ad = list(map(lambda x: [x], diff_time_ad))
        with open('result/diff_time_' + str(participants[person_counter]) + '_ad.csv', 'w') as csvfile:
            writer = csv.writer(csvfile, lineterminator='\n')
            writer.writerows(diff_time_ad)
        csvfile.close()

        person_counter += 1

    print(f1score_ad)
    print('Average adjusted f1score %s' % str(sum(f1score_ad) / len(f1score_ad)), '\n')

    scores_avg.append(
        [sum(accuracy_ad) / len(accuracy_ad), sum(precison_ad) / len(precison_ad), sum(recall_ad) / len(recall_ad),
         sum(weighted_acc_ad) / len(weighted_acc_ad), sum(f1score_ad) / len(f1score_ad)])

    return scores, scores_ad, scores_avg, ypred_all, ypred_all_ad, ytest_all


# Find the moments when ytest is different from ypred.
def get_diff_time(ytest, ypred):
    diff_temp = []
    for i in range(len(ytest)):
        if (ytest[i] != ypred[i]):
            diff_temp.append(i)
    for num in diff_temp:
        num = ((num + 1) / len(ytest)) * 2 * 60
    return diff_temp


# Traversal all the weights of the classifier to find the weight which leads to the hightest F1 score.
def weight_optimize(features_train, labels_train, features_train_balanced, labels_train_balanced, features_train_lab,
                    timeWindow, SELECT_WEIGHT, BALANCE_DATA_TRAIN, BALANCE_DATA_TEST, LAB_DATA, logo_balanced,
                    groups_balanced, logo, groups, rate, labels_train_lab, silence_indices_split,
                    silence_indices_balanced_split, silence_indices_split_rest, silence_indices_split_balanced_rest):
    test_start = 0.4
    start_point = test_start
    test_end = 0.85
    test_fscore = []
    test_fscore_ad = []
    while (test_start <= test_end):
        f1score = []
        f1score_ad = []

        train_index_balanced = []
        test_index_balanced = []
        for train_index_temp, test_index_temp in logo_balanced.split(features_train_balanced, labels_train_balanced,
                                                                     groups_balanced):
            train_index_balanced.append(train_index_temp)
            test_index_balanced.append(test_index_temp)
        person_counter = 0
        for train_index, test_index in logo.split(features_train, labels_train, groups):
            clf = linear_model.LogisticRegression(C=1e5, class_weight={0: test_start, 1: (1 - test_start)},
                                                  solver='saga')
            if BALANCE_DATA_TRAIN:
                xtrain = features_train_balanced.iloc[train_index_balanced[person_counter]]
                ytrain = labels_train_balanced.iloc[train_index_balanced[person_counter]]
            else:
                xtrain = features_train.iloc[train_index]
                ytrain = labels_train.iloc[train_index]
            if BALANCE_DATA_TEST:
                xtest = features_train_balanced.iloc[test_index_balanced[person_counter]]
                ytest = labels_train_balanced.iloc[test_index_balanced[person_counter]]
            else:
                xtest = features_train.iloc[test_index]
                ytest = labels_train.iloc[test_index]

            if BALANCE_DATA_TEST:
                intersect = np.intersect1d(train_index, silence_indices_split_balanced_rest[person_counter])
            else:
                intersect = np.intersect1d(train_index, silence_indices_split_rest[person_counter])

            replace_indices = []
            if BALANCE_DATA_TEST:
                for i in silence_indices_balanced_split[person_counter]:
                    if len(np.where(test_index == i)[0]) >= 1:
                        replace_indices.append(np.where(test_index == i)[0][0])
            else:
                for i in silence_indices_split[person_counter]:
                    if len(np.where(test_index == i)[0]) >= 1:
                        replace_indices.append(np.where(test_index == i)[0][0])

            if LAB_DATA:
                xtrain = xtrain.append(features_train_lab)
                ytrain = ytrain.append(labels_train_lab)

            # remove 0's and NaN's
            impute(xtrain)
            impute(xtest)

            xtrain.reset_index(drop=True, inplace=True)
            ytrain.reset_index(drop=True, inplace=True)

            clf.fit(xtrain, ytrain)
            ypred = clf.predict(xtest)

            ypred = ypred.tolist()
            ytest = ytest.tolist()

            np.put(np.asarray(ypred), replace_indices, [1])

            yt_ad = adjust_mid(timeWindow, rate, ytest)
            ypred_ad = adjust_mid(timeWindow, rate, ypred)

            fscore = f1_score(ytest, ypred, pos_label=0)

            fscore_ad = f1_score(yt_ad, ypred_ad, pos_label=0)

            f1score_ad.append(fscore_ad)

        test_fscore.append(sum(f1score) / len(f1score))
        test_fscore_ad.append(sum(f1score_ad) / len(f1score_ad))

        del clf

        test_start += 0.01

    # Calculate the weight when the F1 socre is hightest before merging
    result = (test_fscore.index(max(test_fscore))) / 100 + start_point
    print(max(test_fscore))
    print(result)
    # Calculate the weight when the F1 socre is hightest after  merging
    result_ad = (test_fscore_ad.index(max(test_fscore_ad))) / 100 + start_point
    print(max(test_fscore_ad))
    print(result_ad)

    return result_ad
