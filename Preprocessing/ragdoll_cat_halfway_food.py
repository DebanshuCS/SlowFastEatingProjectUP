#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import configparser
from balance_generator import balance_generate
import csv
import numpy as np
import pandas as pd
from tsfresh import select_features
from two_stage_crossval_ragdoll import two_stage_crossval
from rfe_selector import rfe_select, balance_select
from balance_generator import balance_data_generate, balance_feature_generate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn import linear_model, tree, ensemble, neighbors, svm, gaussian_process, neural_network, ensemble, \
    naive_bayes, discriminant_analysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.multiclass import unique_labels
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut,KFold
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors.nearest_centroid import NearestCentroid
from sklearn.decomposition import PCA
from sklearn import neighbors

REQUIRED_EAT_FILES = None
REQUIRED_EAT_FILES_CRISPY = None
REQUIRED_OTHER_FILES = None
ALL_REQUIRED_FILES = None
ALL_REQUIRED_FILES_FIELD = None
USE_OTHERS = False

OPTIMIZATION_METHOD = None

DECIMAL_PLACE = None

COLLECTION_RATE = None
SAMPLING_RATE = None
TIME_WINDOW = None
time_window_label = None
windowsize = None
stepsize = None

USE_EMG = False
TEN_FEATURES = False
BALANCE_DATA_TRAIN = False
BALANCE_DATA_TEST = False
SELECT_WEIGHT = False
LAB_DATA = False


ONLY_CHEW = True
REGRESSION = False

APPLE_CHEESE_CARROTS = True
BALANCE_TRAIN = False

def main(num_people=1):
    # To start half way

    makeDir(os.getcwd() + '/result')
    load_params()

    extracted_features = pd.read_csv('features_all_kitten_' + str(num_people) + 'p.csv', index_col=0, header=0)
    silence_indices = np.loadtxt('silence_indices_kitten_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')
    silence_indices_len = np.loadtxt('silence_indices_len_kitten_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')

    labels = np.loadtxt('labels_kitten_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')
    person_len = np.loadtxt('person_len_kitten_' + str(num_people) + 'p.csv', dtype=int, delimiter=',')
    extracted_features.dropna(axis=1, inplace=True)
    # extracted_features,labels,person_len,num_people = removePerson([],extracted_features,labels,person_len,num_people)


    if ONLY_CHEW: # label 0 means no-chewing
        k = 0
        index = 0
        for i in range(num_people):
            person_length =0
            for j in range(person_len[i] if num_people !=1 else person_len):
                if labels[index] != 0:
                    labels[k] = labels[index]
                    extracted_features.iloc[k] = extracted_features.iloc[index]
                    k +=1
                    person_length += 1
                index += 1
            if num_people != 1:
                person_len[i] = person_length
            else:
                person_len = person_length
        labels = labels[0:sum(person_len) if num_people !=1 else person_len]
        extracted_features = extracted_features.iloc[0:sum(person_len) if num_people !=1 else person_len]
        # extracted_features.dropna(axis=1, inplace=True)
    if APPLE_CHEESE_CARROTS:
        k = 0
        index = 0
        for i in range(num_people):
            person_length = 0
            for j in range(person_len[i] if num_people !=1 else person_len):
                if labels[index] == 1 or labels[index]==2 or labels[index]==3:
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
        extracted_features = extracted_features.iloc[0:sum(person_len) if num_people !=1 else person_len]
        # extracted_features.dropna(axis=1, inplace=True)
    else:
        k = 0
        index =0
        for i in range(num_people):
            person_length = 0
            for j in range(person_len[i]if num_people !=1 else person_len):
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
        labels = labels[0:sum(person_len) if num_people !=1 else person_len]
        extracted_features = extracted_features.iloc[0:sum(person_len) if num_people !=1 else person_len]
        # extracted_features.dropna(axis=1, inplace=True)

    # print(person_len)
    # np.savetxt("../foo1.csv", labels,delimiter=",")
    # REMOVE_PERSON
    # extracted_features,labels,person_len,num_people = removePerson([0,1,2],extracted_features,labels,person_len,num_people)
    # print(person_len)
    # np.savetxt("../foo2.csv", labels,delimiter=",")
    extracted_features = select_features(extracted_features, labels)
#for one file
    #for no balanced
    # extracted_features = extracted_features.iloc[0:1620]
    # labels = labels[0:1620]
    # extracted_features=extracted_features.iloc[1620:]
    # labels = labels[1620:]
    #for balanced
    # extracted_features = extracted_features.iloc[0:762]
    # labels = labels[0:762]
    # extracted_features=extracted_features.iloc[762:]
    # labels = labels[762:]

    scores_avg_rows = []
    # 2 stage cross validation: Choose the number of output features from selection (from big to small)
    feature_test = [0]
    for Num in feature_test:
        # features_train = (LinearDiscriminantAnalysis().transform(extracted_features))
        features_train = extracted_features
        # labels_train = pd.Series(labels)
        labels_train = labels
        clf = NearestCentroid()
        # clf = neighbors.KNeighborsClassifier(n_neighbors=3, weights='uniform')
        # clf = linear_model.LogisticRegression(C=1e5, class_weight={0: weight, 1: 1 - weight}, solver='saga')
        # clf = svm.SVC(gamma='scale')
        # clf = RandomForestClassifier(n_estimators=50)
        # clf = linear_model.SGDClassifier(loss="hinge", penalty="l2", max_iter=10)
        # clf = naive_bayes.GaussianNB()

        # for one file:!!!
        # groups = []
        # k = 1
        # num = 100
        # Anum = 0
        # Bnum = 0
        # Cnum = 0
        # Dnum = 0
        # Enum = 0
        # Fnum = 0
        # labels_len =len(labels_train)
        # for i in range(len(labels_train)):
        #     if labels_train[i] == 1 and Anum < 60:#120:
        #         groups.append(k)
        #         Anum += 1
        #     elif labels_train[i] == 2 and Bnum < 50:#100:
        #         groups.append(k)
        #         Bnum += 1
        #     elif labels_train[i] == 3 and Cnum < 40:#80:
        #         groups.append(k)
        #         Cnum += 1
        #     elif labels_train[i] == 4 and Dnum < 106:#160:
        #         groups.append(k)
        #         Dnum += 1
        #     elif labels_train[i] == 5 and Enum < 99:#140:
        #         groups.append(k)
        #         Enum += 1
        #     elif labels_train[i] == 6 and Fnum < 40:#50:
        #         groups.append(k)
        #         Fnum += 1
        #     else:
        #         groups.append(k + 1)
        # for i in range(num_people):
        #     for j in range(person_len[i]):
        #         if labels_train[j] == 1 and Anum < 30:  # 120:
        #             groups.append(k)
        #             Anum += 1
        #         elif labels_train[j] == 2 and Bnum < 25:  # 100:
        #             groups.append(k)
        #             Bnum += 1
        #         elif labels_train[j] == 3 and Cnum < 20:  # 80:
        #             groups.append(k)
        #             Cnum += 1
        #         elif labels_train[j] == 4 and Dnum < 53:  # 160:
        #             groups.append(k)
        #             Dnum += 1
        #         elif labels_train[j] == 5 and Enum < 47:  # 140:
        #             groups.append(k)
        #             Enum += 1
        #         elif labels_train[j] == 6 and Fnum < 20:  # 50:
        #             groups.append(k)
        #             Fnum += 1
        #         else:
        #             groups.append(k + 1)

        # groups = []
        # k = 1
        # for i in range(num_people):
        #     for j in range(person_len[i]):
        #         groups.append(k)
        #     if i == num_people - 1:
        #         while len(groups) < len(features_train):
        #             groups.append(k)
        #     k += 1

        accuracy,precision,recall,f1score,ypred_all,ytest_all,scores = [],[],[],[],[],[],[]
        # logo = LeaveOneGroupOut()
        # logo.get_n_splits(features_train, labels_train, groups)
        kf = KFold(n_splits = 2,shuffle= True)


        for train_index, test_index in kf.split(features_train):#logo.split(features_train, labels_train, groups):
            # print('train_index,test_index:' + str(train_index) + ',' + str(test_index))

            lda = LinearDiscriminantAnalysis()
            if BALANCE_TRAIN:
                xtrain, ytrain = balance_generate(pd.DataFrame(features_train[train_index]), labels_train[train_index])
            else:
                xtrain = features_train.iloc[train_index]
                ytrain = labels_train[train_index]
                lda = lda.fit(xtrain, ytrain)
                xtrain = lda.transform(xtrain)

            xtest = features_train.iloc[test_index]
            ytest = labels_train[test_index]
            xtest = lda.transform(xtest)

            clf.fit(xtrain, ytrain)
            ypred = clf.predict(xtest)

            np.set_printoptions(precision=2)
            class_names = np.array(['','apple','cheese','carrot','gummyBear','goldfish','grape'])
            # Plot non-normalized confusion matrix
            # plot_confusion_matrix(ytest, ypred, classes=class_names, title='Confusion matrix, without normalization')

            # Plot normalized confusion matrix
            plot_confusion_matrix(ytest, ypred, classes=class_names, normalize=True, title='Normalized confusion matrix')

            plt.show()

            ypred = ypred.tolist()
            ytest = ytest.tolist()

            # Results before merging
            ascore = accuracy_score(ytest, ypred)
            pscore = precision_score(ytest, ypred, average=None)
            rscore = recall_score(ytest, ypred, average=None)
            fscore = f1_score(ytest, ypred, average=None)
            scores.append([ascore, pscore, rscore, fscore])

            accuracy.append(ascore)
            precision.append(pscore)
            recall.append(rscore)
            f1score.append(fscore)

            ypred = np.array(ypred)
            ytest = np.array(ytest)

            ypred_all.append(ypred.tolist())
            ytest_all.append(ytest.tolist())







        scores = pd.DataFrame(scores)
        file_params = str(num_people) + 'p'
        print(scores)
        scores.columns = ['accuracy', 'precision', 'recall', 'f1_score']
        # scores.to_csv('results_crossv_' + file_params + '_2stage.csv', index=False)
        if APPLE_CHEESE_CARROTS:
            scores.to_csv('result/results_crossv_AppleCheeseCarrots_' + file_params + '_' + str(Num) + '.csv', index=False)
        else:
            scores.to_csv('result/results_crossv_GummybearGoldfishGrape_' + file_params + '_' + str(Num) + '.csv', index=False)


    if REGRESSION:
        scores_avg_rows = pd.DataFrame(scores_avg_rows)
        print(scores_avg_rows)
        file_params = str(num_people) + 'p'
        columns = ['feature_num', 'avg_score']
        for i in range(len(scores)):
            columns.append('score'+str(i))
        scores_avg_rows.columns = columns
        scores_avg_rows.to_csv('result/results_crossv_avg_' + file_params + '.csv', index=False)
    else:
        ypred_temp = []
        for i in range(len(ypred_all)):
            for j in range(len(ypred_all[i])):
                ypred_temp.append(ypred_all[i][j])
        ytest_temp = []
        for i in range(len(ytest_all)):
            for j in range(len(ytest_all[i])):
                ytest_temp.append(ytest_all[i][j])

        ypred_write = [[0 for col in range(1)] for row in range(len(ypred_temp))]
        for ind, row in enumerate(ypred_temp):
            ypred_write[ind][0] = ypred_temp[ind]
        with open('result/ypred_' + file_params + '.csv', 'w') as csvfile:
            writer = csv.writer(csvfile, lineterminator='\n')
            writer.writerows(ypred_write)
        csvfile.close()

        ytest_write = [[0 for col in range(1)] for row in range(len(ytest_temp))]
        for ind, row in enumerate(ytest_temp):
            ytest_write[ind][0] = ytest_temp[ind]
        with open('result/ytest_' + file_params + '.csv', 'w') as csvfile:
            writer = csv.writer(csvfile, lineterminator='\n')
            writer.writerows(ytest_write)
        csvfile.close()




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
    global ALL_REQUIRED_FILES_FIELD
    ALL_REQUIRED_FILES_FIELD = config['CONSTANTS']['all_required_files_field'].split(',')

    global DECIMAL_PLACE
    DECIMAL_PLACE = int(config['DATA']['decimal_place'])
    global BALANCE_DATA_TRAIN
    BALANCE_DATA_TRAIN = True if config['DATA']['balance_data_train'] == 'True' else False
    global BALANCE_DATA_TEST
    BALANCE_DATA_TEST = True if config['DATA']['balance_data_test'] == 'True' else False
    global LAB_DATA
    LAB_DATA = True if config['DATA']['lab_data'] == 'True' else False

    global COLLECTION_RATE
    COLLECTION_RATE = int(config['FEATURES']['collection_rate'])
    global SAMPLING_RATE
    SAMPLING_RATE = int(config['FEATURES']['sampling_rate'])
    global TIME_WINDOW
    TIME_WINDOW = int(config['FEATURES']['time_window'])
    global time_window_label
    time_window_label = int(config['FEATURES']['time_window_label'])

    global USE_EMG
    USE_EMG = True if config['FEATURES']['use_emg'] == 'True' else False
    global TEN_FEATURES
    TEN_FEATURES = True if config['FEATURES']['ten_features'] == 'True' else False
    global USE_OTHERS
    USE_OTHERS = True if config['FEATURES']['all_classes'] == 'True' else False

    global SELECT_WEIGHT
    SELECT_WEIGHT = True if config['FEATURES']['select_weight'] == 'True' else False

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

#removePersonlist should be like: [0,1,2,...]
def removePerson(removePersonlist,extracted_features,labels,person_len,peopleNum):
    if len(removePersonlist) > peopleNum:
        exit(1)
        return extracted_features,labels,person_len,peopleNum
    peopleNum -= len(removePersonlist)
    idx = 0
    k=0
    for i in range(len(person_len)):
        if i in removePersonlist:
            idx += person_len[i]
            continue
        # print(k,idx)
        for j in range(person_len[i]):
            labels[k] = labels[idx]
            extracted_features.iloc[k] = extracted_features.iloc[idx]
            idx += 1
            k += 1
    person_len = np.delete(person_len, removePersonlist)

    labels = labels[0:sum(person_len)]
    extracted_features = extracted_features.iloc[0:sum(person_len)]
    extracted_features.dropna(axis=1, inplace=True)
    return extracted_features, labels, person_len, peopleNum

def makeDir(Path):
    # curPath=os.getcwd()
    # targetPath=curPath+os.path.sep+relativePath
    if not os.path.exists(Path):
        os.makedirs(Path)
    else:
        print('The Directory already exists！')


if __name__ == '__main__':
    peopleNum = 1
    main(peopleNum)
