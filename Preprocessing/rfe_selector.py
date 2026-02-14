#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import numpy as np
import pandas as pd
import random

from sklearn.feature_selection import RFE
from sklearn import linear_model, tree, ensemble, neighbors, svm, gaussian_process, neural_network, ensemble, \
    naive_bayes, discriminant_analysis
from sklearn.linear_model import Lasso
from sklearn.ensemble import RandomForestClassifier


# rfe select method
def rfe_select(Xtrain, ytrain, num_features, extracted_features, estimator = Lasso(alpha=0.1)):
    X_featname = Xtrain.columns.values
    # drop the features that do not exist in unbalanced feature set
    for name in X_featname:
        if (name not in extracted_features.columns.values):
            Xtrain = Xtrain.drop([name], axis = 1)
    # estimator = Lasso(alpha=0.1)
    # estimator = RandomForestClassifier(n_estimators=100)
    # estimator = svm.SVR(kernel='linear')
    selector = RFE(estimator, num_features, step=1, verbose=10)
    selector = selector.fit(Xtrain, ytrain)

    ranking = np.array(selector.ranking_)
    best_feature_index = np.where(ranking == 1)
    best_features = Xtrain.columns[best_feature_index]

    return Xtrain.loc[:,best_features]

# select features using feature names of extracted_features_balanced
def balance_select(extracted_features_balanced, extracted_features):
    # extracted_features = extracted_features[np.setdiff1d(extracted_features_balanced.columns.values,['contact__range_count__max_1000000000000.0__min_0'])]
    extracted_features = extracted_features[extracted_features_balanced.columns.values]
    return extracted_features
