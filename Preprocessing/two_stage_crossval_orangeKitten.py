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
from sklearn.neighbors.nearest_centroid import NearestCentroid
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.utils import shuffle
from tsfresh import select_features
from tsfresh.utilities.dataframe_functions import impute
from sklearn.utils.multiclass import unique_labels
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from adjust import adjust, adjust_mid
from weighted_accuracy import weighted_accuracy
from rfe_selector import rfe_select
# USE_SILENCE = False
# USE_RFE_FOR_FOOD = False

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
                       BALANCE_DATA_TRAIN, BALANCE_DATA_TEST, LAB_DATA, FOODFLAG,USE_SILENCE = False):
    rfe_estimator_eat = linear_model.Lasso(0.1)
    clf_eat = linear_model.LogisticRegression(C=1e5, class_weight={0: weight, 1: 1 - weight}, solver='saga')

    # clf_eat = svm.SVC(gamma='scale')
    # clf_eat = RandomForestClassifier(n_estimators=50)
    # clf_eat = linear_model.SGDClassifier(loss="hinge", penalty="l2", max_iter=5)
    # clf_eat = naive_bayes.GaussianNB()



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

    accuracy_chewtimes = []
    precison_chewtimes = []
    recall_chewtimes = []
    f1score_chewtimes = []
    scores_chewtimes = []
    ypred_all_chewtimes = []
    ytest_all_chewtimes = []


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
        else:
            labels_eat[i] = 0
    features_train = select_features(features_train, np.array(labels_eat))


    labels_eat = pd.Series(np.array(labels_eat))
    logo = LeaveOneGroupOut()
    logo.get_n_splits(features_train, labels_train, groups)

    # rfe_num = [60, 55, 50, 45, 40, 35, 30, 25, 20, 15, 10, 5]
    rfe_num = [60]
    for rfe_number in rfe_num:
        person_counter = 0
        # participants = [2, 3, 4, 6, 7, 12, 13, 14, 15, 16, 19, 20, 21, 22]
        rfe_features_train_eat = rfe_select(features_train, labels_eat, rfe_number, features_train, rfe_estimator_eat)
        rfe_features_train_chewtimes = rfe_selecet(features_train, labels_train, rfe_number, features_train, rfe_estimator_chewtimes)
        #EAT DETECTION and FOOD DETECTION
        for train_index, test_index in logo.split(features_train, labels_eat, groups):

            xtrain_eat = rfe_features_train_eat.iloc[train_index]
            ytrain_eat = labels_eat.iloc[train_index]
            # xtrain_eat = rfe_select(xtrain_eat, ytrain_eat, rfe_number, xtrain_eat, rfe_estimator)

            xtest_eat = rfe_features_train_eat.iloc[test_index]
            ytest_eat = labels_eat.iloc[test_index]
            # xtest_eat = rfe_select(xtest_eat, ytest_eat, rfe_number, xtest_eat, rfe_estimator)


            # remove No-eat from the train_food data
            k = 0
            for index in range(len(ytrain_food)):
                if ytrain_food.iloc[index] != 0:
                    ytrain_food.iloc[k] = ytrain_food.iloc[index]
                    xtrain_food.iloc[k] = xtrain_food.iloc[index]
                    k += 1
            ytrain_food = ytrain_food.iloc[0:k]
            xtrain_food = xtrain_food.iloc[0:k]
            xtrain_food.dropna(axis=1, inplace=True)
            ytrain_food.dropna(inplace=True)
            xtrain_food.reset_index(drop=True, inplace=True)
            ytrain_food.reset_index(drop=True, inplace=True)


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
            k = 0
            for index in range(len(ypred_eat)):
                if ypred_eat[index] != 0:
                    ytest_food.iloc[k] = ytest_food.iloc[index]
                    xtest_food.iloc[k] = xtest_food.iloc[index]
                    k += 1
            ytest_food = ytest_food.iloc[0:k]
            xtest_food = xtest_food.iloc[0:k]
            xtest_food.dropna(axis=1, inplace=True)
            ytest_food.dropna(inplace=True)
            xtest_food.reset_index(drop=True, inplace=True)
            ytest_food.reset_index(drop=True, inplace=True)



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

            plt.show()

            xtrain_food_session2, ytrain_food_session2 = foodSession(False, xtrain_food, ytrain_food)
            xtest_food_session2, ytest_food_session2 = foodSession(False, xtest_food, ytest_food)
            clf_food.fit(xtrain_food_session2, ytrain_food_session2)
            ypred_food_session2 = clf_food.predict(xtest_food_session2)

            ypred_food_session2, ytest_food_session2 = removeNoEat(pd.Series(ypred_food_session2), ytest_food_session2)

            # Plot non-normalized confusion matrix
            # plot_confusion_matrix(ytest_food_session2, ypred_food_session2, classes=class_names, title='Confusion matrix, without normalization')
            # Plot normalized confusion matrix
            plot_confusion_matrix(ytest_food_session2, ypred_food_session2, classes=class_names, normalize=True,title='Normalized confusion matrix_session2_'+str(rfe_number)+'_'+str(person_counter))
            plt.show()
            Scores(ytest_food_session1, ypred_food_session1, scores_food_session1, accuracy_food_session1,
                   precision_food_session1, recall_food_session1,
                   f1score_food_session1, ypred_all_food_session1, ytest_all_food_session1)
            Scores(ytest_food_session2, ypred_food_session2, scores_food_session2, accuracy_food_session2,
                   precision_food_session2, recall_food_session2,
                   f1score_food_session2, ypred_all_food_session2, ytest_all_food_session2)

            person_counter += 1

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
        savePredict_Test(ytest_all_food_session1,ypred_all_food_session1,file_params,rfe_number,'food','session1')
        savePredict_Test(ytest_all_food_session2,ypred_all_food_session2,file_params,rfe_number,'food','session2')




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

def foodSession(Flag,extracted_features_raw,labels_raw):
    extracted_features = extracted_features_raw.copy()
    labels = labels_raw.copy()
    if Flag:
        k = 0
        for index in range(len(labels)):
            if labels.iloc[index]==0 or labels.iloc[index] == 1 or labels.iloc[index]==2 or labels.iloc[index]==3:
                labels.iloc[k] = labels.iloc[index]
                extracted_features.iloc[k] = extracted_features.iloc[index]
                k += 1
        labels = labels.iloc[0:k]
        extracted_features = extracted_features.iloc[0:k]
        labels.dropna(inplace=True)
        extracted_features.dropna(axis=1, inplace=True)
        labels.reset_index(drop=True, inplace=True)
        extracted_features.reset_index(drop=True, inplace=True)
    else:
        k = 0
        for index in range(len(labels)):
            if labels.iloc[index]==0 or labels.iloc[index] == 4 or labels.iloc[index] == 5 or labels.iloc[index] == 6:
                labels.iloc[k] = labels.iloc[index]
                extracted_features.iloc[k] = extracted_features.iloc[index]
                k += 1
        labels = labels.iloc[0:k]
        extracted_features = extracted_features.iloc[0:k]
        labels.dropna(inplace=True)
        extracted_features.dropna(axis=1, inplace=True)
        labels.reset_index(drop=True, inplace=True)
        extracted_features.reset_index(drop=True, inplace=True)
    return extracted_features, labels

def Scores(ytest_food_session1,ypred_food_session1,scores_food,accuracy_food,precision_food,recall_food,f1score_food,ypred_all_food,ytest_all_food):
    ypred_food_session1 = ypred_food_session1.tolist()
    ytest_food_session1 = ytest_food_session1.tolist()

    # Results before merging
    ascore = accuracy_score(ytest_food_session1, ypred_food_session1)
    pscore = precision_score(ytest_food_session1, ypred_food_session1, average=None)
    rscore = recall_score(ytest_food_session1, ypred_food_session1, average=None)
    fscore = f1_score(ytest_food_session1, ypred_food_session1, average=None)
    scores_food.append([ascore, pscore, rscore, fscore])

    accuracy_food.append(ascore)
    precision_food.append(pscore)
    recall_food.append(rscore)
    f1score_food.append(fscore)

    ypred_food_session1 = np.array(ypred_food_session1)
    ytest_food_session1 = np.array(ytest_food_session1)

    ypred_all_food.append(ypred_food_session1.tolist())
    ytest_all_food.append(ytest_food_session1.tolist())

def savePredict_Test(ytest_all_eat,ypred_all_eat,file_params,rfe_number,dir, session=''):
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
    with open('result/'+str(dir)+'/ypred_' + file_params + '_' + str(rfe_number) + '_'+str(dir)+str(session)+'.csv', 'w') as csvfile:
        writer = csv.writer(csvfile, lineterminator='\n')
        writer.writerows(ypred_write)
    csvfile.close()
    ytest_write = [[0 for col in range(1)] for row in range(len(ytest_temp))]
    for ind, row in enumerate(ytest_temp):
        ytest_write[ind][0] = ytest_temp[ind]
    with open('result/'+str(dir)+'/ytest_' + file_params + '_' + str(rfe_number) + '_'+str(dir)+str(session)+'.csv', 'w') as csvfile:
        writer = csv.writer(csvfile, lineterminator='\n')
        writer.writerows(ytest_write)
    csvfile.close()

def removeNoEat(xtrain_food_raw,ytrain_food_raw):
    xtrain_food = xtrain_food_raw.copy()
    ytrain_food = ytrain_food_raw.copy()
    k = 0
    for index in range(len(ytrain_food)):
        if ytrain_food.iloc[index] != 0:
            ytrain_food.iloc[k] = ytrain_food.iloc[index]
            xtrain_food.iloc[k] = xtrain_food.iloc[index]
            k += 1
    ytrain_food = ytrain_food.iloc[0:k]
    xtrain_food = xtrain_food.iloc[0:k]


    return xtrain_food, ytrain_food

