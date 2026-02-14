#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import sys
import os
import statistics
import numpy as np
import pandas as pd
import xgboost as xgb
from operator import add
from balance_generator import balance_generate
from sklearn import linear_model, tree, ensemble, neighbors, svm, gaussian_process, neural_network, ensemble, \
    naive_bayes, discriminant_analysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors.nearest_centroid import NearestCentroid
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score,mean_squared_error,mean_absolute_error
from sklearn.utils import shuffle
from tsfresh import select_features
from tsfresh.utilities.dataframe_functions import impute
from sklearn.utils.multiclass import unique_labels
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from adjust import adjust, adjust_mid
from weighted_accuracy import weighted_accuracy
from rfe_selector import rfe_select, balance_select
# USE_SILENCE = False
# USE_RFE_FOR_FOOD = False
# from tslearn.neighbors import KNeighborsTimeSeriesClassifier
from sklearn.ensemble import GradientBoostingClassifier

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


def two_stage_crossval(features_train, labels_train, labels_train_chewnumber,features_train_balanced, labels_train_balanced, features_train_lab,
                       labels_train_lab, person_len, person_len_balanced, silence_indices, silence_indices_balanced,
                       silence_indices_len, silence_indices_balanced_len, num_people, weight, timeWindow, SELECT_WEIGHT,
                       BALANCE_DATA_TRAIN, BALANCE_DATA_TEST, LAB_DATA, FOODFLAG,USE_SILENCE = False, USE_RFE_FOR_FOOD = False):
    rfe_estimator_eat = linear_model.LassoLars(0.1)
    clf_eat = linear_model.LogisticRegression(C=1e5, class_weight={0: weight, 1: 1 - weight}, solver='saga')

    # clf_eat = svm.SVC(gamma='scale')
    # clf_eat = RandomForestClassifier(n_estimators=50)
    # clf_eat = linear_model.SGDClassifier(loss="hinge", penalty="l2", max_iter=5)
    # clf_eat = naive_bayes.GaussianNB()

    if USE_RFE_FOR_FOOD:
        rfe_estimator_food = RandomForestClassifier(n_estimators=50)
        # clf_food = neighbors.KNeighborsClassifier(n_neighbors=3, weights='uniform')
        # clf_food = linear_model.LogisticRegression(C=1e5, class_weight={0: weight, 1: 1 - weight}, solver='saga')
        # clf_food = svm.SVC(gamma='scale')
        clf_food = RandomForestClassifier(n_estimators=50)
        # clf_food = linear_model.SGDClassifier(loss="hinge", penalty="l2", max_iter=10)
        # clf_food = naive_bayes.GaussianNB()
    else:
        clf_food = NearestCentroid()


    rfe_estimator_chewnumber =  linear_model.Lasso(alpha=0.1)
    clf_chewnumber = linear_model.Lasso(0.1)



    rate = 0.1    # Rate for merging arrays

    file_params = str(num_people) + 'p'

    groups = []
    k = 1
    for i in range(num_people):
        for j in range(person_len[i]):
            groups.append(k)
        if i == num_people - 1:
            while len(groups) < len(features_train):
                groups.append(k)
        k += 1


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
    silence_indices_temp = []
    silence_indices_split_copy = silence_indices_split.copy()
    for i in range(len(silence_indices_split)):
        silence_indices_temp.append(np.concatenate(np.delete(silence_indices_split_copy, i,0)).tolist())
    silence_indices_split_rest = silence_indices_temp

    labels_eat = [0] * len(labels_train)
    for i, item in enumerate(labels_train):
        if item > 0:
            labels_eat[i] = 1
    # raw_features = features_train.copy()

    features_train.dropna(axis=1, inplace=True)
    features_train = select_features(features_train, np.array(labels_eat))

    scores_avg_chewnumber = []

    labels_eat = pd.Series(np.array(labels_eat))
    logo = LeaveOneGroupOut()
    logo.get_n_splits(features_train, labels_train, groups)

    rfe_numlist = [60, 55, 50, 45, 40, 35, 30, 25, 20, 15, 10, 5]
    # rfe_numlist = [60]
    for rfe_number in rfe_numlist:
        person_counter = 0
        accuracy_eat = []
        accuracy_ad_eat = []
        precison_eat = []
        precison_ad_eat = []
        recall_eat = []
        recall_ad_eat = []
        weighted_acc = []
        weighted_acc_ad_eat = []
        f1score_eat = []
        f1score_ad_eat = []
        scores_eat = []
        scores_ad_eat = []
        scores_avg_eat = []
        scores_ad_avg_eat = []
        ypred_all_eat = []
        ypred_all_ad_eat = []
        ytest_all_eat = []

        accuracy_food_session1, precision_food_session1, recall_food_session1, f1score_food_session1, ypred_all_food_session1, ytest_all_food_session1, scores_food_session1 = [], [], [], [], [], [], []
        accuracy_food_session2, precision_food_session2, recall_food_session2, f1score_food_session2, ypred_all_food_session2, ytest_all_food_session2, scores_food_session2 = [], [], [], [], [], [], []

        accuracy_chewnumber = []
        precison_chewnumber = []
        recall_chewnumber = []
        f1score_chewnumber = []
        scores_chewnumber = []
        ypred_all_chewnumber = []
        ytest_all_chewtnumber = []
        # participants = [2, 3, 4, 6, 7, 12, 13, 14, 15, 16, 19, 20, 21, 22]
        if USE_RFE_FOR_FOOD:
            rfe_features_train_food = rfe_select(features_train, labels_train, rfe_number, features_train, rfe_estimator_food)
        rfe_features_train_eat = rfe_select(features_train, labels_eat, rfe_number, features_train, rfe_estimator_eat)
        rfe_features_train_chewnumber = rfe_select(features_train, labels_train_chewnumber, rfe_number, features_train, rfe_estimator_chewnumber)
        # columns = pd.read_csv('result/features_' + str(rfe_number) + '.csv', index_col=0, header=0)
        # rfe_features_train_chewnumber = balance_select(columns,raw_features)
        #EAT DETECTION and FOOD DETECTION
        for train_index, test_index in logo.split(features_train, labels_eat, groups):

            xtrain_eat = rfe_features_train_eat.iloc[train_index]
            ytrain_eat = labels_eat.iloc[train_index]
            # xtrain_eat = rfe_select(xtrain_eat, ytrain_eat, rfe_number, xtrain_eat, rfe_estimator)

            xtest_eat = rfe_features_train_eat.iloc[test_index]
            ytest_eat = labels_eat.iloc[test_index]
            # xtest_eat = rfe_select(xtest_eat, ytest_eat, rfe_number, xtest_eat, rfe_estimator)

            if not USE_RFE_FOR_FOOD:
                xtrain_food = features_train.iloc[train_index]
            else:
                xtrain_food = rfe_features_train_food.iloc[train_index]
            ytrain_food = labels_train.iloc[train_index]
            if not USE_RFE_FOR_FOOD:
                xtest_food = features_train.iloc[test_index]
            else:
                xtest_food = rfe_features_train_food.iloc[train_index]
            ytest_food = labels_train.iloc[test_index]
            if not USE_RFE_FOR_FOOD:
                lda = LinearDiscriminantAnalysis()
                # lda = LinearDiscriminantAnalysis().fit(features_train, labels_train)
                xtrain_food = pd.DataFrame(lda.fit_transform(xtrain_food,ytrain_food))
                # xtrain_food = pd.DataFrame(lda.transform(xtrain_food))
                xtest_food = pd.DataFrame(lda.transform(xtest_food))

            xtrain_chewnumber = rfe_features_train_chewnumber.iloc[train_index]
            ytrain_chewnumber = labels_train_chewnumber.iloc[train_index]
            xtest_chewnumber = rfe_features_train_chewnumber.iloc[test_index]
            ytest_chewnumber = labels_train_chewnumber.iloc[test_index]


            # remove No-eat from the train_food(chewnumber) data
            xtrain_food,ytrain_food = removeNoEat(xtrain_food, ytrain_food, ytrain_eat)
            xtrain_chewnumber,ytrain_chewnumber = removeNoEat(xtrain_chewnumber, ytrain_chewnumber,ytrain_eat)



            # intersect = np.intersect1d(train_index, silence_indices_split_rest[person_counter])
            # remove those ones that were removed
            # train_index = np.delete(train_index, intersect)

# EAT DETECTION
            # remember the confident silence indices in test_index
            replace_indices = []
            for i in silence_indices_split[person_counter]:
                if len(np.where(test_index == i)[0]) >= 1:
                    replace_indices.append(np.where(test_index == i)[0][0])

            # remove 0's and NaN's
            impute(xtrain_eat)
            impute(xtest_eat)
            xtrain_eat.reset_index(drop=True, inplace=True)
            ytrain_eat.reset_index(drop=True, inplace=True)

            clf_eat.fit(xtrain_eat, ytrain_eat)

            ypred_eat = clf_eat.predict(xtest_eat)

            if USE_SILENCE:
                np.put(ypred_eat, replace_indices, [0])
            ypred_eat = ypred_eat.tolist()
            ytest_eat = ytest_eat.tolist()

            # remove No-eat from the test_food data
            xtest_food,ytest_food = removeNoEat(xtest_food, ytest_food, pd.Series(ypred_eat))
            xtest_chewnumber,ytest_chewnumber = removeNoEat(xtest_chewnumber, ytest_chewnumber, pd.Series(ypred_eat))




            #temp:
            yt_ad = adjust_mid(timeWindow, rate, ytest_eat)
            ypred_ad = adjust_mid(timeWindow, rate, ypred_eat)
            #.................................................................................
            # Results before merging
            ascore = accuracy_score(ytest_eat, ypred_eat)
            pscore = precision_score(ytest_eat, ypred_eat, average=None)
            rscore = recall_score(ytest_eat, ypred_eat, average=None)
            # wscore = weighted_accuracy(ytest_eat, ypred_eat, average=None)
            fscore = f1_score(ytest_eat, ypred_eat, average=None)
            scores_eat.append([ascore, pscore, rscore, fscore])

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
            scores_ad_eat.append([ascore_ad, pscore_ad, rscore_ad, wscore_ad, fscore_ad])
            #.................................................................................
            accuracy_eat.append(ascore)
            accuracy_ad_eat.append(ascore_ad)
            precison_eat.append(pscore)
            precison_ad_eat.append(pscore_ad)
            recall_eat.append(rscore)
            recall_ad_eat.append(rscore_ad)
            # weighted_acc.append(wscore)
            weighted_acc_ad_eat.append(wscore_ad)
            f1score_eat.append(fscore)
            f1score_ad_eat.append(fscore_ad)

            ypred_eat = np.array(ypred_eat)
            ytest_eat = np.array(ytest_eat)

            ypred_ad = np.array(ypred_ad)
            yt_ad = np.array(yt_ad)

            ypred_all_eat.append(ypred_eat.tolist())
            ypred_all_ad_eat.append(ypred_ad.tolist())
            ytest_all_eat.append(ytest_eat.tolist())

            # Get moments when ytest_eat are different from ypred_eat after merging
            # diff_time_ad = get_diff_time(yt_ad, ypred_ad)
            # diff_time_ad = list(map(lambda x: [x], diff_time_ad))
            # with open('result/diff_time_eat' + str(participants[person_counter]) + '_ad.csv', 'w') as csvfile:
            #     writer = csv.writer(csvfile, lineterminator='\n')
            #     writer.writerows(diff_time_ad)
            # csvfile.close()



# FOOD DETECTION
            xtrain_food_session1, ytrain_food_session1 = foodSession(True, xtrain_food, ytrain_food)
            xtest_food_session1, ytest_food_session1 = foodSession(True, xtest_food, ytest_food)
            clf_food.fit(xtrain_food_session1, ytrain_food_session1)
            ypred_food_session1 = clf_food.predict(xtest_food_session1)

            ypred_food_session1, ytest_food_session1 = removeNoEat(pd.Series(ypred_food_session1), ytest_food_session1)

            np.set_printoptions(precision=2)
            class_names = np.array(['No_eat', 'apple', 'cheese', 'carrot', 'gummyBear', 'goldfish', 'grape'])
            # Plot non-normalized confusion matrix
            # plot_confusion_matrix(ytest_food_session1, ypred_food_session1, classes=class_names, title='Confusion matrix, without normalization')
            # Plot normalized confusion matrix
            plot_confusion_matrix(ytest_food_session1, ypred_food_session1, classes=class_names, normalize=True, title='Normalized confusion matrix_session1_'+str(rfe_number)+'_'+str(person_counter))
            plt.savefig('result/food/Normalized_confusionmatrix_session1_'+file_params+'_'+str(rfe_number)+'_'+str(person_counter)+'.png')
            # plt.show()

            xtrain_food_session2, ytrain_food_session2 = foodSession(False, xtrain_food, ytrain_food)
            xtest_food_session2, ytest_food_session2 = foodSession(False, xtest_food, ytest_food)
            clf_food.fit(xtrain_food_session2, ytrain_food_session2)
            ypred_food_session2 = clf_food.predict(xtest_food_session2)

            ypred_food_session2, ytest_food_session2 = removeNoEat(pd.Series(ypred_food_session2), ytest_food_session2)

            # Plot non-normalized confusion matrix
            # plot_confusion_matrix(ytest_food_session2, ypred_food_session2, classes=class_names, title='Confusion matrix, without normalization')
            # Plot normalized confusion matrix
            plot_confusion_matrix(ytest_food_session2, ypred_food_session2, classes=class_names, normalize=True,title='Normalized confusion matrix_session2_'+str(rfe_number)+'_'+str(person_counter))
            plt.savefig('result/food/Normalized_confusionmatrix_session2_'+file_params+'_'+str(rfe_number)+'_'+str(person_counter)+'.png')
            # plt.show()
            Scores(ytest_food_session1, ypred_food_session1, scores_food_session1, accuracy_food_session1,
                   precision_food_session1, recall_food_session1,
                   f1score_food_session1, ypred_all_food_session1, ytest_all_food_session1)
            Scores(ytest_food_session2, ypred_food_session2, scores_food_session2, accuracy_food_session2,
                   precision_food_session2, recall_food_session2,
                   f1score_food_session2, ypred_all_food_session2, ytest_all_food_session2)

            person_counter += 1

# CHEWNUMBER PREDICTION
            clf_chewnumber.fit(xtrain_chewnumber, ytrain_chewnumber)
            ypred_all_chewnumber.append(clf_chewnumber.predict(xtest_chewnumber))
            scores_chewnumber.append(clf_chewnumber.score(xtest_chewnumber, ytest_chewnumber))

# EAT RESULT TO FILE
        scores_ad_avg_eat.append(
            [sum(accuracy_ad_eat) / len(accuracy_ad_eat), sum(precison_ad_eat) / len(precison_ad_eat), sum(recall_ad_eat) / len(recall_ad_eat),
             sum(weighted_acc_ad_eat) / len(weighted_acc_ad_eat), sum(f1score_ad_eat) / len(f1score_ad_eat)])
        scores_avg_eat.append(
            [sum(accuracy_eat) / len(accuracy_eat), sum(precison_eat) / len(precison_eat), sum(recall_eat) / len(recall_eat),
            sum(f1score_eat) / len(f1score_eat)])

        scores_eat = pd.DataFrame(scores_eat)
        scores_eat.columns = ['accuracy', 'precision', 'recall', 'f1_score']
        scores_eat.to_csv('result/eat/results_crossv_' + file_params + '_' + str(rfe_number) + '_eat.csv', index=False)

        scores_avg_eat = pd.DataFrame(scores_avg_eat)
        scores_avg_eat.columns = ['accuracy', 'precision', 'recall', 'f1_score']
        scores_avg_eat.to_csv('result/eat/results_avg_crossv_' + file_params + '_' + str(rfe_number) + '_eat.csv', index=False)

        ypred_temp = []
        for i in range(len(ypred_all_eat)):
            for j in range(len(ypred_all_eat[i])):
                ypred_temp.append(ypred_all_eat[i][j])
        ytest_temp = []
        for i in range(len(ytest_all_eat)):
            for j in range(len(ytest_all_eat[i])):
                ytest_temp.append(ytest_all_eat[i][j])
        ypred_write = [[0 for col in range(1)] for row in range(len(ypred_temp))]
        for ind, row in enumerate(ypred_temp):
            ypred_write[ind][0] = ypred_temp[ind]
        with open('result/eat/ypred_' + file_params + '_' + str(rfe_number) + '_eat.csv', 'w') as csvfile:
            writer = csv.writer(csvfile, lineterminator='\n')
            writer.writerows(ypred_write)
        csvfile.close()
        ytest_write = [[0 for col in range(1)] for row in range(len(ytest_temp))]
        for ind, row in enumerate(ytest_temp):
            ytest_write[ind][0] = ytest_temp[ind]
        with open('result/eat/ytest_' + file_params + '_' + str(rfe_number) + '_eat.csv', 'w') as csvfile:
            writer = csv.writer(csvfile, lineterminator='\n')
            writer.writerows(ytest_write)
        csvfile.close()
# FOOD RESULT TO FILE
        scores_food_session1 = pd.DataFrame(scores_food_session1)
        scores_food_session1.columns = ['accuracy', 'precision', 'recall', 'f1_score']
        scores_food_session2 = pd.DataFrame(scores_food_session2)
        scores_food_session2.columns = ['accuracy', 'precision', 'recall', 'f1_score']
        scores_food_session1.to_csv('result/food/results_crossv_AppleCheeseCarrots_' + file_params + '_' + str(rfe_number) + '_food.csv',
                          index=False)
        scores_food_session2.to_csv('result/food/results_crossv_GummybearGoldfishGrape_' + file_params + '_' + str(rfe_number) + '_food.csv',
                          index=False)
        savePredict_Test(ytest_all_food_session1,ypred_all_food_session1,file_params,rfe_number, 'food', 'session1')
        savePredict_Test(ytest_all_food_session2,ypred_all_food_session2,file_params,rfe_number, 'food', 'session2')
# CHEWNUMBER RESULT TO FILE
        pd.DataFrame(ypred_all_chewnumber).to_csv('result/chewnumber/ypred_' + str(rfe_number) + '.csv', index=False)
        # pd.DataFrame(rfe_features_train_chewnumber).to_csv('result/chewnumber/features_' + str(rfe_number) + '.csv')
        scores_avg_chewnumber.append([rfe_number] + scores_chewnumber)
    scores_avg_rows = pd.DataFrame(scores_avg_chewnumber)
    file_params = str(num_people) + 'p'
    columns = ['feature_num']
    for i in range(len(scores_chewnumber)):
        columns.append('score' + str(i))
    scores_avg_rows.columns = columns
    scores_avg_rows.to_csv('result/chewnumber/results_crossv_avg_' + file_params + '.csv', index=False)

def two_stage_crossval_eat(features, labels, person_len,  silence_indices,
                       silence_indices_len, num_people,raw_num_people,raw_person_len,removePersonlist, weight, timeWindow, SELECT_WEIGHT,
                       BALANCE_DATA_TRAIN, BALANCE_DATA_TEST, LAB_DATA, USE_SILENCE = False):
    makeDir(os.getcwd() + '/result')
    makeDir(os.getcwd() + '/result/eat')
    makeDir(os.getcwd() + '/result/eat/'+str(num_people)+'p')

    rfe_estimator_eat = RandomForestClassifier(n_estimators=42,n_jobs=-1)
    # rfe_estimator_eat = xgb.XGBClassifier(objective="binary:logistic",n_jobs=-1,random_state=0)
    # clf_eat = RandomForestClassifier(n_estimators=42)
    # clf_eat = xgb.XGBRFClassifier(random_state=42)
    clf_eat = xgb.XGBClassifier(objective="binary:logistic",n_estimators=100,n_jobs=-1,random_state=0)

    # rfe_estimator_eat = linear_model.LassoLars(0.1)
    # clf_eat = linear_model.LogisticRegression(C=1e5, class_weight={0: weight, 1: 1 - weight}, solver='saga')

    rate = 0.1    # Rate for merging arrays
    file_params = str(num_people) + 'p'

    groups = []
    k = 1
    for i in range(num_people):
        for j in range(person_len[i]):
            groups.append(k)
        if i == num_people - 1:
            while len(groups) < len(features):
                groups.append(k)
        k += 1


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
    silence_indices_temp = []
    silence_indices_split_copy = silence_indices_split.copy()
    for i in range(len(silence_indices_split)):
        silence_indices_temp.append(np.concatenate(np.delete(silence_indices_split_copy, i,0)).tolist())
    silence_indices_split_rest = silence_indices_temp

    labels_eat = [0] * len(labels)
    for i, item in enumerate(labels):
        if item > 0:
            labels_eat[i] = 1
    # raw_features = features_train.copy()

    # features.dropna(axis=1, inplace=True)
    # features = select_features(features, np.array(labels_eat))
    rfe_features_train_eat =features
    labels_eat = pd.Series(np.array(labels_eat))
    features_balance, labels_balance = balance_generate(rfe_features_train_eat, labels_eat)

    logo = LeaveOneGroupOut()
    logo.get_n_splits(features, labels, groups)
    rfe_numlist = [480,360,240,120,90,60, 55, 50, 45, 40, 35, 30, 25, 20, 15, 10, 5,3,1]
    scores_avg_eat = []
    scores_ad_avg_eat = []

    for rfe_number in rfe_numlist:
        person_counter = 0
        accuracy_eat = []
        accuracy_ad_eat = []
        precison_eat = []
        precison_ad_eat = []
        recall_eat = []
        recall_ad_eat = []
        weighted_acc = []
        weighted_acc_ad_eat = []
        f1score_eat = []
        f1score_ad_eat = []
        scores_eat = []
        scores_ad_eat = []
        ypred_all_eat = []
        ypred_all_ad_eat = []
        ytest_all_eat = []
        # rfe_features_train_eat = rfe_select(rfe_features_train_eat, labels_eat, rfe_number, rfe_features_train_eat, rfe_estimator_eat)

        ### features_balance = pd.read_csv('/Users/auracle/Desktop/YiyangLu/reference/sj_test/features/eat_features_' + str(rfe_number) + '.csv',
        ###                                           index_col=0, header=0)

        features_balance = rfe_select(features_balance,labels_balance,rfe_number, features_balance, rfe_estimator_eat)
        rfe_features_train_eat = balance_select(features_balance, rfe_features_train_eat)

        for train_index, test_index in logo.split(features, labels_eat, groups):

            xtrain_eat = rfe_features_train_eat.iloc[train_index]
            ytrain_eat = labels_eat.iloc[train_index]
            # xtrain_eat = rfe_select(xtrain_eat, ytrain_eat, rfe_number, xtrain_eat, rfe_estimator)
            # xtrain_eat, ytrain_eat = balance_generate(xtrain_eat, ytrain_eat)

            xtest_eat = rfe_features_train_eat.iloc[test_index]
            ytest_eat = labels_eat.iloc[test_index]
            # xtest_eat = rfe_select(xtest_eat, ytest_eat, rfe_number, xtest_eat, rfe_estimator)
# EAT DETECTION
            # remember the confident silence indices in test_index
            replace_indices = []
            for i in silence_indices_split[person_counter]:
                if len(np.where(test_index == i)[0]) >= 1:
                    replace_indices.append(np.where(test_index == i)[0][0])

            # remove 0's and NaN's
            impute(xtrain_eat)
            impute(xtest_eat)
            xtrain_eat.reset_index(drop=True, inplace=True)
            ytrain_eat.reset_index(drop=True, inplace=True)

            clf_eat.fit(xtrain_eat, ytrain_eat)

            ypred_eat = clf_eat.predict(xtest_eat)

            if USE_SILENCE:
                np.put(ypred_eat, replace_indices, [0])
            ypred_eat = ypred_eat.tolist()
            ytest_eat = ytest_eat.tolist()


            #temp:
            yt_ad = adjust_mid(timeWindow, rate, ytest_eat)
            ypred_ad = adjust_mid(timeWindow, rate, ypred_eat)
            #.................................................................................
            # Results before merging
            ascore = accuracy_score(ytest_eat, ypred_eat)
            pscore = precision_score(ytest_eat, ypred_eat, average=None)
            rscore = recall_score(ytest_eat, ypred_eat, average=None)
            # wscore = weighted_accuracy(ytest_eat, ypred_eat, average=None)
            fscore = f1_score(ytest_eat, ypred_eat, average=None)
            scores_eat.append([ascore, pscore, rscore, fscore])

            # Results after merging
            rscore_ad = recall_score(yt_ad, ypred_ad)
            ascore_ad = accuracy_score(yt_ad, ypred_ad)
            pscore_ad = precision_score(yt_ad, ypred_ad)
            # wscore_ad = weighted_accuracy(yt_ad, ypred_ad)
            fscore_ad = f1_score(yt_ad, ypred_ad)
            scores_ad_eat.append([ascore_ad, pscore_ad, rscore_ad, fscore_ad])

            # #temp:
            # rscore_ad = 1
            # ascore_ad = 1
            # pscore_ad = 1
            # wscore_ad = 1
            # fscore_ad = 1
            # scores_ad_eat.append([ascore_ad, pscore_ad, rscore_ad, wscore_ad, fscore_ad])
            #.................................................................................
            accuracy_eat.append(ascore)
            accuracy_ad_eat.append(ascore_ad)
            precison_eat.append(pscore)
            precison_ad_eat.append(pscore_ad)
            recall_eat.append(rscore)
            recall_ad_eat.append(rscore_ad)
            # weighted_acc.append(wscore)
            # weighted_acc_ad_eat.append(wscore_ad)
            f1score_eat.append(fscore)
            f1score_ad_eat.append(fscore_ad)

            ypred_eat = np.array(ypred_eat)
            ytest_eat = np.array(ytest_eat)

            ypred_ad = np.array(ypred_ad)
            yt_ad = np.array(yt_ad)

            ypred_all_eat.append(ypred_eat.tolist())
            ypred_all_ad_eat.append(ypred_ad.tolist())
            ytest_all_eat.append(ytest_eat.tolist())

            # Get moments when ytest_eat are different from ypred_eat after merging
            # diff_time_ad = get_diff_time(yt_ad, ypred_ad)
            # diff_time_ad = list(map(lambda x: [x], diff_time_ad))
            # with open('result/diff_time_eat' + str(participants[person_counter]) + '_ad.csv', 'w') as csvfile:
            #     writer = csv.writer(csvfile, lineterminator='\n')
            #     writer.writerows(diff_time_ad)
            # csvfile.close()

        # EAT RESULT TO FILE

        scores_ad_avg_eat.append(
            [rfe_number, sum(accuracy_ad_eat) / len(accuracy_ad_eat), sum(precison_ad_eat) / len(precison_ad_eat),
            sum(recall_ad_eat) / len(recall_ad_eat),
            sum(f1score_ad_eat) / len(f1score_ad_eat)])
        scores_avg_eat.append(
            [rfe_number,sum(accuracy_eat) / len(accuracy_eat), sum(precison_eat) / len(precison_eat),
             sum(recall_eat) / len(recall_eat),
             sum(f1score_eat) / len(f1score_eat)])

        scores_eat = pd.DataFrame(scores_eat)
        scores_eat.columns = ['accuracy', 'precision', 'recall', 'f1_score']
        scores_eat.to_csv('result/eat/'+file_params+'/results_crossv_' + file_params + '_' + str(rfe_number) + '_eat.csv',
                          index=False)


        ypred_temp = []
        for i in range(len(ypred_all_eat)):
            for j in range(len(ypred_all_eat[i])):
                ypred_temp.append(ypred_all_eat[i][j])
        ytest_temp = []
        for i in range(len(ytest_all_eat)):
            for j in range(len(ytest_all_eat[i])):
                ytest_temp.append(ytest_all_eat[i][j])
        ypred_write = [[0 for col in range(1)] for row in range(len(ypred_temp))]
        for ind, row in enumerate(ypred_temp):
            ypred_write[ind][0] = ypred_temp[ind]
        with open('result/eat/'+file_params+'/ypred_' + file_params + '_' + str(rfe_number) + '_eat.csv', 'w') as csvfile:
            writer = csv.writer(csvfile, lineterminator='\n')
            writer.writerows(ypred_write)
        csvfile.close()
        ytest_write = [[0 for col in range(1)] for row in range(len(ytest_temp))]
        for ind, row in enumerate(ytest_temp):
            ytest_write[ind][0] = ytest_temp[ind]
        with open('result/eat/'+file_params+'/ytest_' + file_params + '_' + str(rfe_number) + '_eat.csv', 'w') as csvfile:
            writer = csv.writer(csvfile, lineterminator='\n')
            writer.writerows(ytest_write)
        csvfile.close()
    scores_avg_eat = pd.DataFrame(scores_avg_eat)
    scores_avg_eat.columns = ['rfe','accuracy', 'precision', 'recall', 'f1_score']
    scores_avg_eat.to_csv('result/eat/'+file_params+'/results_avg_crossv_' + file_params + '_eat.csv',index=False)
    scores_ad_avg_eat = pd.DataFrame(scores_ad_avg_eat)
    scores_ad_avg_eat.columns = ['rfe', 'accuracy', 'precision', 'recall', 'f1_score']
    scores_ad_avg_eat.to_csv('result/eat/'+file_params+'/results_ad_avg_crossv_' + file_params + '_eat.csv',index=False)


def two_stage_crossval_food(features, labels, person_len, num_people,raw_num_people,raw_person_len,removePersonlist, weight, timeWindow, SELECT_WEIGHT,
                       BALANCE_DATA_TRAIN, BALANCE_DATA_TEST, LAB_DATA, USE_RFE_FOR_FOOD = False,BALANCE_TRAIN = False,PERSONALITY= False):

    makeDir(os.getcwd() + '/result')
    makeDir(os.getcwd() + '/result/food')
    makeDir(os.getcwd() + '/result/food/'+str(num_people)+'p')

    features_1,labels_1,person_len_1=foodSession(features,labels,num_people,person_len,APPLE_CHEESE_CARROTS=True)
    two_stage_crossval_one_food(features_1, labels_1, person_len_1, num_people,raw_num_people,raw_person_len,removePersonlist, weight, timeWindow, SELECT_WEIGHT,
                       BALANCE_DATA_TRAIN, BALANCE_DATA_TEST, LAB_DATA, USE_RFE_FOR_FOOD ,BALANCE_TRAIN, PERSONALITY, session =1)

    features_2,labels_2,person_len_2=foodSession(features,labels,num_people,person_len,APPLE_CHEESE_CARROTS=False)
    two_stage_crossval_one_food(features_2, labels_2, person_len_2, num_people, raw_num_people, raw_person_len,
                                removePersonlist, weight, timeWindow, SELECT_WEIGHT,
                                BALANCE_DATA_TRAIN, BALANCE_DATA_TEST, LAB_DATA, USE_RFE_FOR_FOOD,BALANCE_TRAIN, PERSONALITY, session=2)

def two_stage_crossval_one_food(features, labels, person_len, num_people,raw_num_people,raw_person_len,removePersonlist, weight, timeWindow, SELECT_WEIGHT,
                       BALANCE_DATA_TRAIN, BALANCE_DATA_TEST, LAB_DATA, USE_RFE_FOR_FOOD=False,BALANCE_TRAIN=False,PERSONALITY=False,No_Eat=True,Confusion_Matrix=True,person_profile=[],session=1):
    if USE_RFE_FOR_FOOD:
        rfe_estimator_food = RandomForestClassifier(n_estimators=42,n_jobs=-1,oob_score=True)
        # rfe_estimator_food = xgb.XGBClassifier(objective="multi:softprob", random_state=42,n_estimators=42,n_jobs=-1)
        # rfe_estimator_food = GradientBoostingClassifier(n_estimators=100, learning_rate=1.0)
        # rfe_estimator_food = linear_model.LassoLars(alpha=0.01)
        # rfe_estimator_food = xgb.XGBRFClassifier(objective="multi:softprob",n_estimators=100,random_state=0,n_jobs=-1)

        # clf_food = neighbors.KNeighborsClassifier(n_neighbors=3, weights='uniform')
        # clf_food = svm.SVC(gamma='scale')
        # clf_food = RandomForestClassifier(n_estimators=42)
        clf_food = xgb.XGBClassifier(objective="multi:softprob",n_estimators=100,random_state=0,n_jobs=-1)

        # clf_food = GradientBoostingClassifier(n_estimators=100, learning_rate=1.0)
        # clf_food = linear_model.SGDClassifier(loss="hinge", penalty="l2", max_iter=10)
        # clf_food = naive_bayes.GaussianNB()
        # clf_food = LinearDiscriminantAnalysis()
        # clf_food = linear_model.LogisticRegression(random_state=0, solver='lbfgs',multi_class='multinomial')
        # clf_food = xgb.XGBRFClassifier(random_state=42)
    else:
        clf_food = NearestCentroid()
        # clf_food = KNeighborsTimeSeriesClassifier(metric="dtw")


    # features.dropna(axis=1, inplace=True)
    # features = select_features(features, np.array(labels_eat))

    file_params = str(num_people) + 'p'
    person_counter = 0
    groups = []
    k = 1
    for i in range(num_people):
        for j in range(person_len[i]):
            groups.append(k)
        if i == num_people - 1:
            while len(groups) < len(features):
                groups.append(k)
        k += 1

    if PERSONALITY:
        RepeatedExperiments_list =[]
        removeNestedlist(person_profile,RepeatedExperiments_list)

    labels_eat = [0] * len(labels)
    for i, item in enumerate(labels):
        if item > 0:
            labels_eat[i] = 1

    # get the record of person who don't eat anything for one type of food
    picky_person = [[], [], []]
    start = 0
    for i in range(len(person_len)):
        if session == 1:
            for food_type in range(1, 4):
                if food_type not in list(labels.iloc[start:start + person_len[i]]):
                    picky_person[food_type - 1].append(i)
        elif session == 2:
            for food_type in range(4, 7):
                if food_type not in list(labels.iloc[start:start + person_len[i]]):
                    picky_person[food_type - 4].append(i)
        start += person_len[i]

    # features.dropna(axis=1, inplace=True)
    # features = select_features(features, np.array(labels))

    features_balance, labels_balance = balance_generate(features, labels_eat)

    logo = LeaveOneGroupOut()
    logo.get_n_splits(features, labels, groups)

    avg_score_session1 = []
    avg_score_session2 = []
    if USE_RFE_FOR_FOOD:
        rfe_numlist = [480,360,240,120,90,60, 55, 50, 45, 40, 35, 30, 25, 20, 15, 10, 5]
    else:
        rfe_numlist = [5]
    for rfe_number in rfe_numlist:
        accuracy_food_session1, precision_food_session1, recall_food_session1, f1score_food_session1, ypred_all_food_session1, ytest_all_food_session1, scores_food_session1 = [], [], [], [], [], [], []
        person_counter = 0
        test_person_list = []
        if USE_RFE_FOR_FOOD:
            # features = features[np.array(['contact__acoustical__chroma_stft_mean_3', 'contact__acoustical__chroma_stft_mean_4', 'contact__acoustical__mfccs_std_0', 'contact__acoustical__mfccs_std_1', 'contact__acoustical__spectral_bandwidth_2_mean_0'])]
            features_balance = rfe_select(features_balance,labels_balance,rfe_number,features_balance,rfe_estimator_food)
            rfe_features_train_food = balance_select(features_balance,features)

            # features = rfe_select(features, labels, rfe_number, features, rfe_estimator_food)
            # rfe_features_train_food = features
        for train_index, test_index in logo.split(features, labels, groups):



            if PERSONALITY:
                groups = np.array(groups)
                if groups[test_index[0]] - 1 not in RepeatedExperiments_list:
                    continue
                else:
                    test_person_list.append(groups[test_index[0]]-1)
                    for row in person_profile:
                        if groups[test_index[0]]-1 in row:
                            break
                    # print(row)
                    train_index = np.array([e for e in train_index if groups[e]-1 in row])
            else:
                test_person_list.append(groups[test_index[0]]-1)

            if not USE_RFE_FOR_FOOD:
                xtrain_food = features.iloc[train_index]
            else:
                pd.DataFrame(rfe_features_train_food.columns).to_csv(
                    'result/food/' + file_params + '/features' + str(session) + '_' + str(rfe_number) + '.csv')
                xtrain_food = rfe_features_train_food.iloc[train_index]
            ytrain_food = labels.iloc[train_index]
            if not USE_RFE_FOR_FOOD:
                xtest_food = features.iloc[test_index]
            else:
                xtest_food = rfe_features_train_food.iloc[test_index]
            ytest_food = labels.iloc[test_index]
            if not USE_RFE_FOR_FOOD:
                lda = LinearDiscriminantAnalysis()
                # lda = LinearDiscriminantAnalysis().fit(features, labels)
                xtrain_food = pd.DataFrame(lda.fit_transform(xtrain_food, ytrain_food))
                # xtrain_food = pd.DataFrame(lda.transform(xtrain_food))
                xtest_food = pd.DataFrame(lda.transform(xtest_food))


            if No_Eat:
                # ypred_eat = np.loadtxt('result/eat/ypred_'+str(raw_num_people)+'p_'+str(rfe_number)+'_eat.csv', dtype=int, delimiter=',')
                # ypred_eat = removePerson(removePersonlist,ypred_eat,raw_person_len,raw_num_people)
                # ypred_eat = ypred_eat[test_index]
                xtrain_food, ytrain_food = removeNoEat(xtrain_food, ytrain_food)
                # xtest_food, ytest_food = removeNoEat(xtest_food, ytest_food, pd.Series(ypred_eat))
                xtest_food, ytest_food = removeNoEat(xtest_food, ytest_food)

            if BALANCE_TRAIN:
                xtrain_food, ytrain_food = balance_generate(pd.DataFrame(xtrain_food), ytrain_food)

            # FOOD DETECTION
            clf_food.fit(xtrain_food.values, ytrain_food.values)
            ypred_food = clf_food.predict(xtest_food.values)

            # ypred_food_session1, ytest_food_session1 = removeNoEat(pd.Series(ypred_food_session1), ytest_food_session1)

            if Confusion_Matrix:
                np.set_printoptions(precision=2)
                class_names = np.array(['No_eat', 'apple', 'cheese', 'carrot', 'gummyBear', 'goldfish', 'grape'])
                if session ==1:
                    plot_confusion_matrix(ytest_food, ypred_food, classes=class_names, normalize=True,
                                          title='Normalized confusion matrix_session1_' + str(rfe_number) + '_' + str(
                                              person_counter))
                    plt.savefig(
                        'result/food/'+str(num_people)+'p'+'/Normalized_confusionmatrix_session1_' + file_params + '_' + str(rfe_number) + '_' + str(
                            person_counter) + '.png')
                else:
                    plot_confusion_matrix(ytest_food, ypred_food, classes=class_names, normalize=True,
                                          title='Normalized confusion matrix_session2_' + str(rfe_number) + '_' + str(
                                              person_counter))
                    plt.savefig(
                        'result/food/'+str(num_people)+'p'+'/Normalized_confusionmatrix_session2_' + file_params + '_' + str(rfe_number) + '_' + str(
                            person_counter) + '.png')

            Scores(ytest_food, ypred_food, scores_food_session1, accuracy_food_session1,
                   precision_food_session1, recall_food_session1,
                   f1score_food_session1, ypred_all_food_session1, ytest_all_food_session1,np.unique(labels)[1:])
            person_counter += 1
        # FOOD RESULT TO FILE
        print(precision_food_session1)
        get_avg_scores(accuracy_food_session1, precision_food_session1, recall_food_session1, f1score_food_session1,
                       picky_person, avg_score_session1, rfe_number,session,test_person_list=test_person_list)

        scores_food_session1 = pd.DataFrame(scores_food_session1,
                                            columns=['accuracy', 'precision', 'recall', 'f1_score'])
        if session ==1:
            scores_food_session1.to_csv(
            'result/food/'+str(num_people)+'p'+'/results_crossv_AppleCheeseCarrots_' + file_params + '_' + str(rfe_number) + '_food.csv',
            index=False)
            savePredict_Test(ytest_all_food_session1, ypred_all_food_session1, file_params, rfe_number, 'food',num_people,
                             'session1')

        else:
            scores_food_session1.to_csv(
            'result/food/'+str(num_people)+'p'+'/results_crossv_GummybearGoldfishGrape_' + file_params + '_' + str(rfe_number) + '_food.csv',
            index=False)
            savePredict_Test(ytest_all_food_session1, ypred_all_food_session1, file_params, rfe_number, 'food',num_people,
                             'session2')
    avg_score_session1 = pd.DataFrame(avg_score_session1,
                                      columns=['rfe', 'accuracy', 'precision', 'recall', 'f1_score','f1_score_overall'])
    if session == 1:

        avg_score_session1.to_csv('result/food/'+str(num_people)+'p'+'/results_avg_AppleCheeseCarrots_' + file_params + '_' + '_food.csv',
                              index=False)
    else:
        avg_score_session1.to_csv('result/food/'+str(num_people)+'p'+'/results_avg_GummybearGoldfishGrape_' + file_params + '_' + '_food.csv',
                              index=False)
    print(avg_score_session1)


def two_stage_crossval_weight(person_profile,foodtype_folder, features, labels, person_len, num_people,raw_num_people,raw_person_len,removePersonlist, weight, timeWindow, SELECT_WEIGHT,
                       BALANCE_DATA_TRAIN, BALANCE_DATA_TEST, USE_RFE_FOR_FOOD = False,BALANCE_TRAIN = False,session = 1,PERSONALITY=False):
    # clf = linear_model.Lasso(0.1)
    # clf = linear_model.SGDRegressor(max_iter=1000, tol=1e-3)
    # clf = linear_model.Ridge(alpha=.5)
    # clf = svm.SVR(kernel="linear")
    # clf = ensemble.GradientBoostingRegressor(n_estimators=100, learning_rate=0.1,max_depth = 1, random_state = 0, loss = 'ls')
    # clf = xgb.XGBRegressor(objective='reg:squarederror')
    clf = xgb.XGBRFRegressor()
    # clf = tree.DecisionTreeRegressor()

    file_params = str(num_people) + 'p'
    makeDir('result/kitten_scale/'+file_params)
    path ='result/kitten_scale/'+file_params+'/food'+str(foodtype_folder)
    makeDir(path)

    groups = []
    k = 1
    for i in range(len(person_len)):
        if person_len[i] != 0:
            for j in range(person_len[i]):
                groups.append(k)
            if i == len(person_len) - 1:
                while len(groups) < len(features):
                    groups.append(k)
        else:
            for row in person_profile:
                if k - 1 in row:
                    row.remove(k - 1)
                    if len(row) == 1:
                        person_profile.remove(row)
                    break
        k += 1

    if PERSONALITY:
        RepeatedExperiments_list =[]
        removeNestedlist(person_profile,RepeatedExperiments_list)

    #baseline
    avg = sum(labels) / (k-1)


    features.dropna(axis=1, inplace=True)
    scores_avg_rows = []
    meal_weight_rows = []

    feature_test = [480,360,240,120,60, 50, 45, 40, 35, 30, 25, 20, 15, 10, 5, 4, 3, 2, 1]
    for num in feature_test:
        features = rfe_select(features, labels, num, features, estimator=clf)
        logo = LeaveOneGroupOut()
        logo.get_n_splits(features, labels, groups)

        scores = []
        scores_avg = []
        meal_weight_list = []
        ypred_all = []

        for train_index, test_index in logo.split(features, labels, groups):
            # print('train_index,test_index:'+str(train_index)+','+str(test_index))
            if PERSONALITY:
                groups = np.array(groups)
                if groups[test_index[0]] - 1 not in RepeatedExperiments_list:
                    continue
                else:
                    for row in person_profile:
                        if groups[test_index[0]]-1 in row:
                            break
                    # print(row)

                    train_index = np.array([e for e in train_index if groups[e]-1 in row])



            xtrain = features.iloc[train_index]
            ytrain = labels.iloc[train_index]
            xtest = features.iloc[test_index]
            ytest = labels.iloc[test_index]

            clf.fit(xtrain, ytrain)

            result_scores = []
            result_meal_weight = []

            ypred = clf.predict(xtest)
            result_scores.append(clf.score(xtest, ytest))


            ypred_all.append(ytest.values)
            ypred_all.append(ypred)
            ypred_all.append(np.subtract(ytest,ypred).values)
            ypred_all.append([])




            pred_bias = abs(sum(np.subtract(ytest,ypred).values))
            true_whole_meal_delta = sum(ytest.values)
            baseline_bias = abs(true_whole_meal_delta - avg)

            result_scores.append(pred_bias)
            result_scores.append(pred_bias/true_whole_meal_delta)
            result_scores.append(baseline_bias/true_whole_meal_delta)

            result_meal_weight.append(true_whole_meal_delta)
            result_meal_weight.append(sum(ypred))
            result_meal_weight.append(sum(np.subtract(ytest,ypred).values))

            # result_scores.append(mean_absolute_error(ytest,ypred))
            # result_scores.append(mean_absolute_error(ytest,[statistics.mean(ytest)]*len(ytest)))
            # result_scores.append(mean_squared_error(ytest,ypred))
            # result_scores.append(mean_squared_error(ytest,[statistics.mean(ytest)]*len(ytest)))
            scores.append(result_scores)
            meal_weight_list.append(result_meal_weight)
        for i in range(len(scores[0])):
            scores_avg.append(statistics.mean([e[i] for e in scores]))
        pd.DataFrame(ypred_all).T.to_csv(path+'/Truth_pred_delta' + str(num) + '.csv', index=False, header=False)

        # features.to_csv(path+'/features_' + str(num) + '.csv')
        scores_avg_rows.append([num] + [scores_avg] + scores)
        meal_weight_rows.append([num] + meal_weight_list)


    scores_avg_rows = pd.DataFrame(scores_avg_rows)
    print(scores_avg_rows)

    columns = ['feature_num', 'avg_score[R-score/Whole-Meal/Error-rate/Error-rate(Avg-baseline)]']
    for i in range(len(scores)):
        columns.append('Subject' + str(i))
    scores_avg_rows.columns = columns
    scores_avg_rows.to_csv(path+'/results_crossv_avg_' + file_params + '.csv',  float_format='%.3f',index=False)

    columns2 = ['feature_num']
    columns2.extend(['[whole-meal-change, pred-whole-meal-change, delta]' ]* len(meal_weight_list))
    meal_weight_rows = pd.DataFrame(meal_weight_rows)
    meal_weight_rows.columns = columns2
    meal_weight_rows.to_csv(path+'/mealweight_crossv_avg_' + file_params + '.csv',  float_format='%.3f',index=False)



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

def plot_confusion_matrix(y_true, y_pred, classes,
                          normalize=False,
                          title=None,
                          cmap=plt.cm.Blues):
    """
    This function prints and plots the confusion matrix.
    Normalization can be applied by setting `normalize=True`.
    """
    if not title:
        if normalize:
            title = 'Normalized confusion matrix'
        else:
            title = 'Confusion matrix, without normalization'

    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    # Only use the labels that appear in the data
    index =unique_labels(y_true, y_pred)
    classes = classes[index]
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        print("Normalized confusion matrix")
    else:
        print('Confusion matrix, without normalization')

    print(cm)

    fig, ax = plt.subplots()
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.figure.colorbar(im, ax=ax)
    # We want to show all ticks...
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           # ... and label them with the respective list entries
           xticklabels=classes, yticklabels=classes,
           title=title,
           ylabel='True label',
           xlabel='Predicted label')

    # Rotate the tick labels and set their alignment.
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")

    # Loop over data dimensions and create text annotations.
    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    return ax

def foodSession(extracted_features_raw,labels_raw,num_people,person_len_raw,APPLE_CHEESE_CARROTS=True):
    extracted_features = extracted_features_raw.copy()
    labels = labels_raw.copy()
    person_len = person_len_raw.copy()
    if APPLE_CHEESE_CARROTS:
        k = 0
        index = 0
        for i in range(num_people):
            person_length = 0
            for j in range(person_len[i] if num_people != 1 else person_len):
                if labels[index] == 1 or labels[index] == 2 or labels[index] == 3:
                    labels[k] = labels[index]
                    extracted_features.iloc[k] = extracted_features.iloc[index]
                    k +=1
                    person_length += 1
                index +=1
            if num_people !=1:
                person_len[i] = person_length
            else:
                person_len =person_length
        labels = labels[0:sum(person_len)  if num_people !=1 else person_len]
        extracted_features = extracted_features.iloc[0:sum(person_len) if num_people != 1 else person_len]
    else:
        k = 0
        index =0
        for i in range(num_people):
            person_length = 0
            for j in range(person_len[i]if num_people != 1 else person_len):
                if labels[index] == 4 or labels[index] == 5 or labels[index] == 6:
                    labels[k] = labels[index]
                    extracted_features.iloc[k] = extracted_features.iloc[index]
                    k += 1
                    person_length += 1
                index +=1
            if num_people !=1:
                person_len[i] = person_length
            else:
                person_len =person_length
        labels = labels[0:sum(person_len) if num_people != 1 else person_len]
        extracted_features = extracted_features.iloc[0:sum(person_len) if num_people != 1 else person_len]

    return extracted_features, labels,person_len

def Scores(ytest_food_session1,ypred_food_session1,scores_food,accuracy_food,precision_food,recall_food,f1score_food,ypred_all_food,ytest_all_food,label_list):
    ypred_food_session1 = ypred_food_session1.tolist()
    ytest_food_session1 = ytest_food_session1.tolist()



    # Results before merging
    ascore = accuracy_score(ytest_food_session1, ypred_food_session1)
    pscore = precision_score(ytest_food_session1, ypred_food_session1, average=None,labels = label_list)
    rscore = recall_score(ytest_food_session1, ypred_food_session1, average=None,labels = label_list)
    fscore = f1_score(ytest_food_session1, ypred_food_session1, average=None,labels = label_list)
    scores_food.append([ascore, pscore, rscore, fscore])
    # if len(pscore) != 3:
    #     pscore = Scores_Completion(pscore,label_list)
    accuracy_food.append(ascore)
    precision_food.append(pscore)
    recall_food.append(rscore)
    f1score_food.append(fscore)

    ypred_food_session1 = np.array(ypred_food_session1)
    ytest_food_session1 = np.array(ytest_food_session1)

    ypred_all_food.append(ypred_food_session1.tolist())
    ytest_all_food.append(ytest_food_session1.tolist())

def Scores_Completion(pscore,label_list):
    return 0

def savePredict_Test(ytest_all_eat,ypred_all_eat,file_params,rfe_number,dir, num_people,session=''):
    ypred_temp = []
    for i in range(len(ypred_all_eat)):
        for j in range(len(ypred_all_eat[i])):
            ypred_temp.append(ypred_all_eat[i][j])
    ytest_temp = []
    for i in range(len(ytest_all_eat)):
        for j in range(len(ytest_all_eat[i])):
            ytest_temp.append(ytest_all_eat[i][j])
    ypred_write = [[0 for col in range(1)] for row in range(len(ypred_temp))]
    for ind, row in enumerate(ypred_temp):
        ypred_write[ind][0] = ypred_temp[ind]
    with open('result/'+str(dir)+'/'+str(num_people)+'p'+'/ypred_' + file_params + '_' + str(rfe_number) + '_'+str(dir)+str(session)+'.csv', 'w') as csvfile:
        writer = csv.writer(csvfile, lineterminator='\n')
        writer.writerows(ypred_write)
    csvfile.close()
    ytest_write = [[0 for col in range(1)] for row in range(len(ytest_temp))]
    for ind, row in enumerate(ytest_temp):
        ytest_write[ind][0] = ytest_temp[ind]
    with open('result/'+str(dir)+'/'+str(num_people)+'p'+'/ytest_' + file_params + '_' + str(rfe_number) + '_'+str(dir)+str(session)+'.csv', 'w') as csvfile:
        writer = csv.writer(csvfile, lineterminator='\n')
        writer.writerows(ytest_write)
    csvfile.close()

def removeNoEat(xtrain_food_raw,ytrain_food_raw,ypred_food_raw = pd.Series([])):
    xtrain_food = xtrain_food_raw.copy()
    ytrain_food = ytrain_food_raw.copy()
    if ypred_food_raw.empty:
        ypred_food = ytrain_food_raw.copy()
    else:
        ypred_food = ypred_food_raw.copy()
    k = 0
    for index in range(len(ypred_food)):
        if ypred_food.iloc[index] != 0:
            ytrain_food.iloc[k] = ytrain_food.iloc[index]
            xtrain_food.iloc[k] = xtrain_food.iloc[index]
            k += 1
    ytrain_food = ytrain_food.iloc[0:k]
    xtrain_food = xtrain_food.iloc[0:k]


    return xtrain_food, ytrain_food

def removePerson(removePersonlist,labels,person_len, peopleNum):
    if len(removePersonlist) > peopleNum:
        exit(1)
        return labels
    peopleNum -= len(removePersonlist)
    idx = 0
    k = 0
    for i in range(len(person_len)):
        if i in removePersonlist:
            idx += person_len[i]
            continue
        # print(k,idx)
        for j in range(person_len[i]):
            labels[k] = labels[idx]
            idx += 1
            k += 1

    person_len = np.delete(person_len, removePersonlist)
    labels = labels[0:sum(person_len)]
    return labels

def get_avg_scores(accuracy_food_session1,precision_food_session1,recall_food_session1,f1score_food_session1,
                       picky_person,avg_score_session1,rfe_number,session,test_person_list):
    avg_score_session1_row = [rfe_number]
    avg_score_session1_row.append(statistics.mean(accuracy_food_session1))
    avg_score_session1_row.append(get_avg_scores_aux(precision_food_session1,picky_person,session,test_person_list=test_person_list))
    avg_score_session1_row.append(get_avg_scores_aux(recall_food_session1,picky_person,session,test_person_list=test_person_list))
    avg_score_session1_row.append(get_avg_scores_aux(f1score_food_session1,picky_person,session,test_person_list=test_person_list))

    F1=[2*(avg_score_session1_row[2][i]*avg_score_session1_row[3][i])/(avg_score_session1_row[2][i]+avg_score_session1_row[3][i]) for i in range(len(avg_score_session1_row[2]))]

    avg_score_session1_row.append(F1)
    avg_score_session1.append(avg_score_session1_row)


def get_avg_scores_aux(precision_food_session1,picky_person,session,test_person_list):
    temp_precision_row = []
    # print(picky_person)
    for index, row in enumerate(np.array(precision_food_session1).T):
        # print(row)
        index_list = [test_person_list.index(x) for x in picky_person[index] if x in test_person_list]
        # print(index_list)
        row = np.delete(row,index_list)

        # if session ==1:
        #     index_list = [test_person_list.index(x) for x in picky_person[index] if x in test_person_list]
        #     # print(index_list)
        #     row = np.delete(row,index_list)
        # if session ==2:
        #     index_list = [test_person_list.index(x) for x in picky_person[index+3] if x in test_person_list]
        #     # print(index_list)
        #     row = np.delete(row,index_list)

        if len(row)>1:
            temp_precision_row.append(statistics.mean(row))
        else:
            temp_precision_row.append(row)
    return temp_precision_row


def removeNestedlist(l,output):
    for i in l:
        if type(i) == list:
            removeNestedlist(i,output)
        else:
            output.append(i)

def makeDir(Path):
    # curPath=os.getcwd()
    # targetPath=curPath+os.path.sep+relativePath
    if not os.path.exists(Path):
        os.makedirs(Path)
    else:
        print('The Directory already exists！')
