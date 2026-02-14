#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys

import numpy as np
import pandas as pd
import seaborn as sns
from operator import add
import matplotlib.pyplot as plt

def main():
    if len(sys.argv) < 3:
        print('Usage: ./hyacinth_macaw.py -arg directory')
        exit(1)
    
    if sys.argv[1] == '-c' or sys.argv[1][1:].startswith('c'):
        calculate(sys.argv[2])

    elif sys.argv[1] == '-p1' or sys.argv[1][1:].startswith('p1'):
        plot_sampling_rates(sys.argv[2:])

    elif sys.argv[1] == '-p2' or sys.argv[1][1:].startswith('p2'):
        plot_window_sizes(sys.argv[2:])

    elif sys.argv[1] == '-p3' or sys.argv[1][1:].startswith('p3'):
        plot_feature_numbers(sys.argv[2])

    elif sys.argv[1] == '-p4' or sys.argv[1][1:].startswith('p4'):
        plot_sensors(sys.argv[2])
    
    elif sys.argv[1] == '-p5' or sys.argv[1][1:].startswith('p5'):
        plot_bit_resolutions(sys.argv[2:])

    elif sys.argv[1] == '-p6' or sys.argv[1][1:].startswith('p6'):
        plot_feature_numbers_black(sys.argv[2])

    elif sys.argv[1] == '-p7' or sys.argv[1][1:].startswith('p7'):
        plot_feature_numbers_child(sys.argv[2])

def calculate(directory):
    files = os.listdir(directory)
    for f in files:
        if f.startswith('results'):
            break
        
    results = pd.DataFrame.from_csv(os.path.join(directory, f), index_col=None)
    avg = results.mean()

    del results
    print(avg)

def plot_sampling_rates(directories):
    result_files = []
    for directory in directories:
        files = os.listdir(directory)
        for f in files:
            if f.startswith('results'):
                result_files.append(os.path.join(directory, f))
    
    to_plot = pd.DataFrame()
    sampling_rate = ['250 hz', '500 hz', '1000 hz', '2000 hz', '4000 hz']

    for index, result_file in enumerate(result_files):
        results = pd.DataFrame.from_csv(result_file, index_col=None)

        to_append = pd.DataFrame(results['accuracy'])
        to_append['Calculation'] = 'Accuracy'
        to_append['Sampling Rate'] = sampling_rate[index]
        to_append.columns = ['Values', 'Calculation', 'Sampling Rate']

        precision = pd.DataFrame(results['precision'])
        precision['Calculation'] = 'Precision'
        precision['Sampling Rate'] = sampling_rate[index]
        precision.columns = ['Values', 'Calculation', 'Sampling Rate']
        to_append = to_append.append(precision)

        recall = pd.DataFrame(results['recall'])
        recall['Calculation'] = 'Recall'
        recall['Sampling Rate'] = sampling_rate[index]
        recall.columns = ['Values', 'Calculation', 'Sampling Rate']
        to_append = to_append.append(recall)

        if len(to_plot) <= 0:
            to_plot = to_append
        else:
            to_plot = to_plot.append(to_append)

    to_plot.reset_index(inplace=True, drop=True)
    sns.set(style="ticks")

    g = sns.pointplot(x='Sampling Rate', y='Values', hue='Calculation', data=to_plot, ci=25,
                    capsize=0.05, palette='deep', size=6, aspect=1, legend_out=True, kind="point",
                    # linestyles=['-', '--', '-.']
                    markers=["o","x","v"])
    # sns.plt.show()
    plt.show()

def plot_window_sizes(directories):
    result_files = []
    for directory in directories:
        files = os.listdir(directory)
        for f in files:
            if f.startswith('results'):
                result_files.append(os.path.join(directory, f))
    
    to_plot = pd.DataFrame()
    # window_size = ['1 second', '2 seconds', '3 seconds', '4 seconds', '5 seconds']
    window_size = ['1 s', '2 s', '3 s', '4 s', '5 s']

    for index, result_file in enumerate(result_files):
        results = pd.DataFrame.from_csv(result_file, index_col=None)

        to_append = pd.DataFrame(results['accuracy'])
        to_append['Calculation'] = 'Accuracy'
        to_append['Window Size'] = window_size[index]
        to_append.columns = ['Values', 'Calculation', 'Window Size']

        precision = pd.DataFrame(results['precision'])
        precision['Calculation'] = 'Precision'
        precision['Window Size'] = window_size[index]
        precision.columns = ['Values', 'Calculation', 'Window Size']
        to_append = to_append.append(precision)

        recall = pd.DataFrame(results['recall'])
        recall['Calculation'] = 'Recall'
        recall['Window Size'] = window_size[index]
        recall.columns = ['Values', 'Calculation', 'Window Size']
        to_append = to_append.append(recall)

        if len(to_plot) <= 0:
            to_plot = to_append
        else:
            to_plot = to_plot.append(to_append)

    to_plot.reset_index(inplace=True, drop=True)
    sns.set(style="ticks")

    # draw legend symbols
    dot, = plt.plot([1], "o", markeredgewidth=3, markersize=10, color='black')
    star, = plt.plot([1], "s", markeredgewidth=3, markersize=10, color='black')
    tri, = plt.plot([1], "v", markeredgewidth=3, markersize=10, color='black')
    plt.cla()    


    # g = sns.pointplot(x='Window Size', y='Values', hue='Calculation', data=to_plot, ci=0,
    #                 capsize=0, palette='deep', size=6, aspect=1, legend_out=True, kind="point",
    #                 # linestyles=['-', '--', '-.']
    #                 markers=["o","x","v"])

    g = sns.barplot(x='Window Size', y='Values', hue='Calculation', data=to_plot, ci=0,
                    capsize=0.00, palette=sns.color_palette("muted") , orient='v', estimator=np.mean)

    # g.legend([dot, star, tri], ['Accuracy', 'Precision', 'Recall'], loc='upper left', ncol=3,
                    # bbox_to_anchor=(0.07, 1.1), fancybox=True, shadow=True, fontsize=15)
    g.legend([dot, star, tri], ['Accuracy', 'Precision', 'Recall'], loc='upper left', ncol=3,
                    bbox_to_anchor=(-0.05, 1.1), fancybox=True, shadow=True, fontsize=20)
    g.set_ylim([0.8, 1.03])
    # g.set_ylabel('Summary Metrics', size=18)
    # g.set_xlabel('Window Sizes', size=18)
    # g.tick_params(labelsize=14)
    g.set_ylabel('Summary Metrics', size=20)
    g.set_xlabel('Window Sizes', size=20)
    g.tick_params(labelsize=20)

    # plot std bars
    base = [0, 1, 2, 3, 4]

    accuracy = to_plot[to_plot['Calculation'] == 'Accuracy']
    accuracy.reset_index(drop=True, inplace=True)
    means = []
    stds = []
    for i in range(0, 100, 20):
        means.append(accuracy.iloc[i:i + 20]['Values'].mean())
        stds.append(accuracy.iloc[i:i + 20]['Values'].std())
    g.errorbar(list(map(add, base, [-0.265] * 5)), means, yerr=stds, fmt='o', color='black', markersize=7, markeredgewidth=3)

    accuracy = to_plot[to_plot['Calculation'] == 'Precision']
    accuracy.reset_index(drop=True, inplace=True)
    means = []
    stds = []
    for i in range(0, 100, 20):
        means.append(accuracy.iloc[i:i + 20]['Values'].mean())
        stds.append(accuracy.iloc[i:i + 20]['Values'].std())
    g.errorbar(list(map(add, base, [0] * 5)), means, yerr=stds, fmt='s', color='black', markersize=7, markeredgewidth=3)
    
    accuracy = to_plot[to_plot['Calculation'] == 'Recall']
    accuracy.reset_index(drop=True, inplace=True)
    means = []
    stds = []
    for i in range(0, 100, 20):
        means.append(accuracy.iloc[i:i + 20]['Values'].mean())
        stds.append(accuracy.iloc[i:i + 20]['Values'].std())
    g.errorbar(list(map(add, base, [+0.265] * 5)), means, yerr=stds, fmt='v', color='black', markersize=7, markeredgewidth=3)
    
    # sns.plt.show()
    plt.show()

def plot_feature_numbers(directory):
    # left graphs
    num_features_left = list(map(str, range(1, 11)))
    filenames = [x + y + z for x, y, z in zip(['results_'] * len(num_features_left), num_features_left, ['features.csv'] * len(num_features_left))]
    to_plot_left = pd.DataFrame()
    for index, result_file in enumerate(filenames):
        results = pd.DataFrame.from_csv(os.path.join(directory, result_file), index_col=None)

        to_append = pd.DataFrame(results['accuracy'])
        to_append['Calculation'] = 'Accuracy'
        to_append['Features'] = num_features_left[index]
        to_append.columns = ['Values', 'Calculation', 'Features']

        precision = pd.DataFrame(results['precision'])
        precision['Calculation'] = 'Precision'
        precision['Features'] = num_features_left[index]
        precision.columns = ['Values', 'Calculation', 'Features']
        to_append = to_append.append(precision)

        recall = pd.DataFrame(results['recall'])
        recall['Calculation'] = 'Recall'
        recall['Features'] = num_features_left[index]
        recall.columns = ['Values', 'Calculation', 'Features']
        to_append = to_append.append(recall)

        if len(to_plot_left) <= 0:
            to_plot_left = to_append
        else:
            to_plot_left = to_plot_left.append(to_append)

    # right graphs
    num_features_right = [40, 50, 60, 70]
    filenames = ['results_40features.csv', 'results_50features.csv', 'results_60features.csv', 'results_70features.csv']
    to_plot_right = pd.DataFrame()
    for index, result_file in enumerate(filenames):
        results = pd.DataFrame.from_csv(os.path.join(directory, result_file), index_col=None)

        to_append = pd.DataFrame(results['accuracy'])
        to_append['Calculation'] = 'Accuracy'
        to_append['Features'] = num_features_right[index]
        to_append.columns = ['Values', 'Calculation', 'Features']

        precision = pd.DataFrame(results['precision'])
        precision['Calculation'] = 'Precision'
        precision['Features'] = num_features_right[index]
        precision.columns = ['Values', 'Calculation', 'Features']
        to_append = to_append.append(precision)

        recall = pd.DataFrame(results['recall'])
        recall['Calculation'] = 'Recall'
        recall['Features'] = num_features_right[index]
        recall.columns = ['Values', 'Calculation', 'Features']
        to_append = to_append.append(recall)

        if len(to_plot_right) <= 0:
            to_plot_right = to_append
        else:
            to_plot_right = to_plot_right.append(to_append)

    to_plot_left.reset_index(inplace=True, drop=True)
    to_plot_right.reset_index(inplace=True, drop=True)
    sns.set(style="ticks")

    f, (ax1, ax2) = plt.subplots(1, 2, sharey=True, sharex=False)

    # draw legend symbols
    dot, = ax1.plot([1], "o", markeredgewidth=3, markersize=8, color='black')
    star, = ax1.plot([1], "s", markeredgewidth=3, markersize=8, color='black')
    tri, = ax1.plot([1], "v", markeredgewidth=3, markersize=8, color='black')
    ax1.cla()

    axleft = sns.pointplot(x='Features', y='Values', hue='Calculation', data=to_plot_left, ci=0,
                    capsize=0.00, palette='deep', size=6, aspect=1, legend_out=True, kind='point',
                    # linestyles=['-', '--', '-.']
                    order=num_features_left, markers=['o','s','v'], ax=ax1)
    
    axright = sns.pointplot(x='Features', y='Values', hue='Calculation', data=to_plot_right, ci=0,
                    capsize=0.00, palette='deep', size=6, aspect=1, legend_out=True, kind='point',
                    order=num_features_right, markers=['o','s','v'], ax=ax2)
    
    ax2.legend([dot, star, tri], ['Accuracy', 'Precision', 'Recall'], loc='upper left', ncol=1,
                    bbox_to_anchor=(0.05, 0.3), fancybox=True, shadow=True, fontsize=15)

    ax1.spines['right'].set_visible(False)
    ax2.spines['left'].set_visible(False)
    ax2.get_yaxis().set_visible(False)
    ax1.legend().remove()
    ax1.set_xlabel('Top k features')
    ax2.set_xlabel('Top k features')

    ax1.set_ylabel('Summary Metrics', size=18)
    ax1.set_xlabel('Top k features', size=15)
    ax2.set_xlabel('Top k features', size=15)
    ax1.tick_params(labelsize=14)
    ax2.tick_params(labelsize=14)

    # sns.plt.show()
    plt.show()

def plot_sensors(directory):
    result_files = []
    result_files.append(os.path.join(directory, 'results_both.csv'))
    result_files.append(os.path.join(directory, 'results_contact.csv'))
    result_files.append(os.path.join(directory, 'results_emg.csv'))
    
    to_plot = pd.DataFrame()
    window_size = ['Both Sensors', 'Microphone', 'EMG']

    for index, result_file in enumerate(result_files):
        results = pd.DataFrame.from_csv(result_file, index_col=None)

        to_append = pd.DataFrame(results['accuracy'])
        to_append['Calculation'] = 'Accuracy'
        to_append['Window Size'] = window_size[index]
        to_append.columns = ['Values', 'Calculation', 'Window Size']

        precision = pd.DataFrame(results['precision'])
        precision['Calculation'] = 'Precision'
        precision['Window Size'] = window_size[index]
        precision.columns = ['Values', 'Calculation', 'Window Size']
        to_append = to_append.append(precision)

        recall = pd.DataFrame(results['recall'])
        recall['Calculation'] = 'Recall'
        recall['Window Size'] = window_size[index]
        recall.columns = ['Values', 'Calculation', 'Window Size']
        to_append = to_append.append(recall)

        if len(to_plot) <= 0:
            to_plot = to_append
        else:
            to_plot = to_plot.append(to_append)

    to_plot.reset_index(inplace=True, drop=True)
    sns.set(style="ticks")

    # draw legend symbols
    dot, = plt.plot([1], "o", markeredgewidth=3, markersize=10, color='black')
    star, = plt.plot([1], "s", markeredgewidth=3, markersize=10, color='black')
    tri, = plt.plot([1], "v", markeredgewidth=3, markersize=10, color='black')
    plt.cla()

    g = sns.barplot(x='Window Size', y='Values', hue='Calculation', data=to_plot, ci=0,
                    capsize=0.00, palette=sns.color_palette("muted") , orient='v', estimator=np.mean)
    
    # g.legend([dot, star, tri], ['Accuracy', 'Precision', 'Recall'], loc='upper left', ncol=3,
                    # bbox_to_anchor=(0.07, 1.1), fancybox=True, shadow=True, fontsize=15)
    g.legend([dot, star, tri], ['Accuracy', 'Precision', 'Recall'], loc='upper left', ncol=3,
                    bbox_to_anchor=(-0.05, 1.1), fancybox=True, shadow=True, fontsize=20)
    g.set_ylim([0.5, 1.05])
    # g.set_ylabel('Summary Metrics', size=18)
    # g.set_xlabel('Sensor Selection', size=18)
    # g.tick_params(labelsize=14)
    g.set_ylabel('Summary Metrics', size=20)
    g.set_xlabel('Sensor Selection', size=20)
    g.tick_params(labelsize=20)

    # plot std bars
    base = [0, 1, 2]

    accuracy = to_plot[to_plot['Calculation'] == 'Accuracy']
    accuracy.reset_index(drop=True, inplace=True)
    means = []
    stds = []
    for i in range(0, 30, 10):
        means.append(accuracy.iloc[i:i + 10]['Values'].mean())
        stds.append(accuracy.iloc[i:i + 10]['Values'].std())
    g.errorbar(list(map(add, base, [-0.265] * 3)), means, yerr=stds, fmt='o', color='black', markersize=10, markeredgewidth=3)

    accuracy = to_plot[to_plot['Calculation'] == 'Precision']
    accuracy.reset_index(drop=True, inplace=True)
    means = []
    stds = []
    for i in range(0, 30, 10):
        means.append(accuracy.iloc[i:i + 10]['Values'].mean())
        stds.append(accuracy.iloc[i:i + 10]['Values'].std())
    g.errorbar(list(map(add, base, [0] * 3)), means, yerr=stds, fmt='s', color='black', markersize=10, markeredgewidth=3)
    
    accuracy = to_plot[to_plot['Calculation'] == 'Recall']
    accuracy.reset_index(drop=True, inplace=True)
    means = []
    stds = []
    for i in range(0, 30, 10):
        means.append(accuracy.iloc[i:i + 10]['Values'].mean())
        stds.append(accuracy.iloc[i:i + 10]['Values'].std())
    g.errorbar(list(map(add, base, [+0.265] * 3)), means, yerr=stds, fmt='v', color='black', markersize=10, markeredgewidth=3)

    # sns.plt.show()
    plt.show()

def plot_bit_resolutions(directories):
    result_files = []
    for directory in directories:
        files = os.listdir(directory)
        for f in files:
            if f.startswith('results'):
                result_files.append(os.path.join(directory, f))

    to_plot = pd.DataFrame()
    window_size = ['24 Bits', '10 Bits']

    for index, result_file in enumerate(result_files):
        results = pd.DataFrame.from_csv(result_file, index_col=None)

        to_append = pd.DataFrame(results['accuracy'])
        to_append['Calculation'] = 'Accuracy'
        to_append['Window Size'] = window_size[index]
        to_append.columns = ['Values', 'Calculation', 'Window Size']

        precision = pd.DataFrame(results['precision'])
        precision['Calculation'] = 'Precision'
        precision['Window Size'] = window_size[index]
        precision.columns = ['Values', 'Calculation', 'Window Size']
        to_append = to_append.append(precision)

        recall = pd.DataFrame(results['recall'])
        recall['Calculation'] = 'Recall'
        recall['Window Size'] = window_size[index]
        recall.columns = ['Values', 'Calculation', 'Window Size']
        to_append = to_append.append(recall)

        if len(to_plot) <= 0:
            to_plot = to_append
        else:
            to_plot = to_plot.append(to_append)

    to_plot.reset_index(inplace=True, drop=True)
    sns.set(style="ticks")

    # draw legend symbols
    dot, = plt.plot([1], "o", markeredgewidth=3, markersize=5, color='black')
    star, = plt.plot([1], "s", markeredgewidth=3, markersize=5, color='black')
    tri, = plt.plot([1], "v", markeredgewidth=3, markersize=5, color='black')
    plt.cla()

    g = sns.barplot(x='Window Size', y='Values', hue='Calculation', data=to_plot, ci=0,
                    capsize=0.00, palette=sns.color_palette("muted") , orient='v', estimator=np.mean)

    g.legend([dot, star, tri], ['Accuracy', 'Precision', 'Recall'], loc='upper left', ncol=3, bbox_to_anchor=(0.22, 1.1), fancybox=True, shadow=True)
    g.set_ylim([0.8, 1.03])
    g.set_ylabel('Summary Metrics')

    # plot std bars
    base = [0, 1]

    accuracy = to_plot[to_plot['Calculation'] == 'Accuracy']
    accuracy.reset_index(drop=True, inplace=True)
    means = []
    stds = []
    for i in range(0, 40, 20):
        means.append(accuracy.iloc[i:i + 20]['Values'].mean())
        stds.append(accuracy.iloc[i:i + 20]['Values'].std())
    g.errorbar(list(map(add, base, [-0.265] * 5)), means, yerr=stds, fmt='o', color='black', markersize=5, markeredgewidth=3)

    accuracy = to_plot[to_plot['Calculation'] == 'Precision']
    accuracy.reset_index(drop=True, inplace=True)
    means = []
    stds = []
    for i in range(0, 40, 20):
        means.append(accuracy.iloc[i:i + 20]['Values'].mean())
        stds.append(accuracy.iloc[i:i + 20]['Values'].std())
    g.errorbar(list(map(add, base, [0] * 5)), means, yerr=stds, fmt='s', color='black', markersize=5, markeredgewidth=3)
    
    accuracy = to_plot[to_plot['Calculation'] == 'Recall']
    accuracy.reset_index(drop=True, inplace=True)
    means = []
    stds = []
    for i in range(0, 40, 20):
        means.append(accuracy.iloc[i:i + 20]['Values'].mean())
        stds.append(accuracy.iloc[i:i + 20]['Values'].std())
    g.errorbar(list(map(add, base, [+0.265] * 5)), means, yerr=stds, fmt='v', color='black', markersize=5, markeredgewidth=3)
    
    # sns.plt.show()
    plt.show()

# Plot the diagram of the accuracy, precision, recall, weighted_accuracy and f1_score while using different numbers of features
def plot_feature_numbers_black(directory):
    # num_features_right = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80]
    # filenames = ['results_avg_crossv_14p_5.csv', 'results_avg_crossv_14p_10.csv', 'results_avg_crossv_14p_15.csv', 'results_avg_crossv_14p_20.csv', 'results_avg_crossv_14p_25.csv', 'results_avg_crossv_14p_30.csv', 'results_avg_crossv_14p_35.csv', 'results_avg_crossv_14p_40.csv', 'results_avg_crossv_14p_45.csv', 'results_avg_crossv_14p_50.csv', 'results_avg_crossv_14p_55.csv', 'results_avg_crossv_14p_60.csv', 'results_avg_crossv_14p_65.csv', 'results_avg_crossv_14p_70.csv', 'results_avg_crossv_14p_75.csv', 'results_avg_crossv_14p_80.csv']
    # num_features_right = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
    # filenames = ['results_avg_crossv_14p_5.csv', 'results_avg_crossv_14p_10.csv', 'results_avg_crossv_14p_15.csv', 'results_avg_crossv_14p_20.csv', 'results_avg_crossv_14p_25.csv', 'results_avg_crossv_14p_30.csv', 'results_avg_crossv_14p_35.csv', 'results_avg_crossv_14p_40.csv', 'results_avg_crossv_14p_45.csv', 'results_avg_crossv_14p_50.csv', 'results_avg_crossv_14p_55.csv', 'results_avg_crossv_14p_60.csv']
    num_features_right = [5, 10, 15, 20, 25, 30]
    filenames = ['results_avg_crossv_14p_5.csv', 'results_avg_crossv_14p_10.csv', 'results_avg_crossv_14p_15.csv', 'results_avg_crossv_14p_20.csv', 'results_avg_crossv_14p_25.csv', 'results_avg_crossv_14p_30.csv']
    to_plot_right = pd.DataFrame()
    for index, result_file in enumerate(filenames):
        results = pd.DataFrame.from_csv(os.path.join(directory, result_file), index_col=None)

        to_append = pd.DataFrame(results['accuracy'])
        to_append['Calculation'] = 'Accuracy'
        to_append['Features'] = num_features_right[index]
        to_append.columns = ['Values', 'Calculation', 'Features']

        precision = pd.DataFrame(results['precision'])
        precision['Calculation'] = 'Precision'
        precision['Features'] = num_features_right[index]
        precision.columns = ['Values', 'Calculation', 'Features']
        to_append = to_append.append(precision)

        recall = pd.DataFrame(results['recall'])
        recall['Calculation'] = 'Recall'
        recall['Features'] = num_features_right[index]
        recall.columns = ['Values', 'Calculation', 'Features']
        to_append = to_append.append(recall)

        weighted_accuracy = pd.DataFrame(results['weighted_accuracy'])
        weighted_accuracy['Calculation'] = 'Weighted_accuracy'
        weighted_accuracy['Features'] = num_features_right[index]
        weighted_accuracy.columns = ['Values', 'Calculation', 'Features']
        to_append = to_append.append(weighted_accuracy)

        f1_score = pd.DataFrame(results['f1_score'])
        f1_score['Calculation'] = 'F1_score'
        f1_score['Features'] = num_features_right[index]
        f1_score.columns = ['Values', 'Calculation', 'Features']
        to_append = to_append.append(f1_score)

        if len(to_plot_right) <= 0:
            to_plot_right = to_append
        else:
            to_plot_right = to_plot_right.append(to_append)

    # to_plot_left.reset_index(inplace=True, drop=True)
    to_plot_right.reset_index(inplace=True, drop=True)
    sns.set(style="ticks")

    # f, (ax1, ax2) = plt.subplots(1, 2, sharey=True, sharex=False)

    # draw legend symbols
    dot, = plt.plot([1], "o", markeredgewidth=3, markersize=8, color='C0')
    star, = plt.plot([1], "s", markeredgewidth=3, markersize=8, color='C1')
    tri, = plt.plot([1], "v", markeredgewidth=3, markersize=8, color='C2')
    x_, = plt.plot([1], "x", markeredgewidth=3, markersize=8, color='C3')
    tri_up, = plt.plot([1], "^", markeredgewidth=3, markersize=8, color='C4')
    plt.cla()

    # g = sns.barplot(x='Window Size', y='Values', hue='Calculation', data=to_plot, ci=0,
    #             capsize=0.00, palette=sns.color_palette("muted") , orient='v', estimator=np.mean)

    # axleft = sns.pointplot(x='Features', y='Values', hue='Calculation', data=to_plot_left, ci=0,
    #                 capsize=0.00, palette='deep', size=6, aspect=1, legend_out=True, kind='point',
    #                 # linestyles=['-', '--', '-.']
    #                 order=num_features_left, markers=['o','s','v'], ax=ax1)
    
    axright = sns.pointplot(x='Features', y='Values', hue='Calculation', data=to_plot_right, ci=0,
                    capsize=0.00, palette='deep', size=6, aspect=1, legend_out=True, kind='point',
                    order=num_features_right, markers=['o','s','v', 'x', '^'])
    
    axright.legend([dot, star, tri, x_, tri_up], ['Accuracy', 'Precision', 'Recall', 'Weighted accuracy', 'F1 score'], loc='upper left', ncol=1,
                    bbox_to_anchor=(0.5, 0.3), fancybox=True, shadow=True, fontsize=15)

    # axright.spines['right'].set_visible(False)
    # ax2.spines['left'].set_visible(False)
    # ax2.get_yaxis().set_visible(False)
    # ax1.legend().remove()
    axright.set_xlabel('Top k features')
    # ax2.set_xlabel('Top k features')

    axright.set_ylabel('Summary Metrics', size=18)
    axright.set_xlabel('Top k features', size=15)
    # ax2.set_xlabel('Top k features', size=15)
    axright.tick_params(labelsize=14)
    # ax2.tick_params(labelsize=14)

    plt.ylim(ymax=1)
    plt.ylim(ymin=0)
    # sns.plt.show()
    plt.show()


def plot_feature_numbers_child(directory):
    filename = 'results_ad_avg_crossv_44p_eat.csv'
    # filename = 'results_avg_crossv_44p_eat.csv'
    df = pd.DataFrame.from_csv(os.path.join(directory, filename), index_col= None)

    # left graphs
    num_feature_left = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    valid_row_left = []

    for index, value in enumerate(df['rfe']):
        if value in num_feature_left:
            valid_row_left.append(index)

    # need to reverse the order of the feature number list
    valid_df_left = df.iloc[valid_row_left[::-1], :]    

    to_plot_left = pd.DataFrame()

    to_append = pd.DataFrame(valid_df_left['accuracy'])
    to_append['Calculation'] = ['Accuracy']*len(to_append)
    to_append['Features'] = valid_df_left['rfe']
    to_append.columns = ['Values', 'Calculation', 'Features']

    precision = pd.DataFrame(valid_df_left['precision'])
    precision['Calculation'] = ['Precision']*len(precision)
    precision['Features'] = valid_df_left['rfe']
    precision.columns = ['Values', 'Calculation', 'Features']
    to_append = to_append.append(precision)

    recall = pd.DataFrame(valid_df_left['recall'])
    recall['Calculation'] = ['Recall']*len(recall)
    recall['Features'] = valid_df_left['rfe']
    recall.columns = ['Values', 'Calculation', 'Features']
    to_append = to_append.append(recall)

    f1_score = pd.DataFrame(valid_df_left['f1_score'])
    f1_score['Calculation'] = ['F1_score']*len(f1_score)
    f1_score['Features'] = valid_df_left['rfe']
    f1_score.columns = ['Values', 'Calculation', 'Features']
    to_append = to_append.append(f1_score)

    if len(to_plot_left) <= 0:
        to_plot_left = to_append
    else:
        to_plot_left = to_plot_left.append(to_append)


    # right graphs
    num_feature_right = [20, 30, 40, 50, 60]
    valid_row_right = []

    for index, value in enumerate(df['rfe']):
        if value in num_feature_right:
            valid_row_right.append(index)

    # need to reverse the order of the feature number list
    valid_df_right = df.iloc[valid_row_right[::-1], :]    

    to_plot_right = pd.DataFrame()

    to_append = pd.DataFrame(valid_df_right['accuracy'])
    to_append['Calculation'] = ['Accuracy']*len(to_append)
    to_append['Features'] = valid_df_right['rfe']
    to_append.columns = ['Values', 'Calculation', 'Features']

    precision = pd.DataFrame(valid_df_right['precision'])
    precision['Calculation'] = ['Precision']*len(precision)
    precision['Features'] = valid_df_right['rfe']
    precision.columns = ['Values', 'Calculation', 'Features']
    to_append = to_append.append(precision)

    recall = pd.DataFrame(valid_df_right['recall'])
    recall['Calculation'] = ['Recall']*len(recall)
    recall['Features'] = valid_df_right['rfe']
    recall.columns = ['Values', 'Calculation', 'Features']
    to_append = to_append.append(recall)

    f1_score = pd.DataFrame(valid_df_right['f1_score'])
    f1_score['Calculation'] = ['F1_score']*len(f1_score)
    f1_score['Features'] = valid_df_right['rfe']
    f1_score.columns = ['Values', 'Calculation', 'Features']
    to_append = to_append.append(f1_score)

    if len(to_plot_right) <= 0:
        to_plot_right = to_append
    else:
        to_plot_right = to_plot_right.append(to_append)

    to_plot_left.reset_index(inplace=True, drop=True)
    to_plot_right.reset_index(inplace=True, drop=True)
    
    # print(to_plot_left)
    # print(to_plot_right)
    sns.set(style="ticks")

    f, (ax1, ax2) = plt.subplots(1, 2, sharey=True, sharex=False)

    # draw legend symbols
    dot, = plt.plot([1], "o", markeredgewidth=3, markersize=8, color='C0')
    star, = plt.plot([1], "s", markeredgewidth=3, markersize=8, color='C1')
    tri, = plt.plot([1], "v", markeredgewidth=3, markersize=8, color='C2')
    tri_up, = plt.plot([1], "^", markeredgewidth=3, markersize=8, color='C3')
    # plt.cla()
    # ax1.cla()

    axleft = sns.pointplot(x='Features', y='Values', hue='Calculation', data=to_plot_left, ci=0,
                    capsize=0.00, palette='deep', size=6, aspect=1, legend_out=True, kind='point',
                    order=num_feature_left, markers=['o','s','v', '^'], ax=ax1)
    
    axright = sns.pointplot(x='Features', y='Values', hue='Calculation', data=to_plot_right, ci=0,
                    capsize=0.00, palette='deep', size=6, aspect=1, legend_out=True, kind='point',
                    order=num_feature_right, markers=['o','s','v','^'], ax=ax2)

    ax2.legend([dot, star, tri, tri_up], ['Accuracy', 'Precision', 'Recall', 'F1 score'], loc='upper left', ncol=1,
                    bbox_to_anchor=(0.5, 0.3), fancybox=True, shadow=True, fontsize=15)

    ax1.spines['right'].set_visible(False)
    ax2.spines['left'].set_visible(False)
    ax2.get_yaxis().set_visible(False)
    ax1.legend().remove()
    ax1.set_xlabel('Top k features')
    ax2.set_xlabel('Top k features')    

    ax1.set_ylabel('Summary Metrics', size=18)
    ax1.set_xlabel('Top k features', size=15)
    ax2.set_xlabel('Top k features', size=15)
    ax1.tick_params(labelsize=14)
    ax2.tick_params(labelsize=14)

    plt.ylim(ymax=1.0)
    plt.ylim(ymin=0.75)

    # plt.ylim(ymax=1.0)
    # plt.ylim(ymin=0.85)

    # sns.plt.show()
    plt.show()

if __name__ == '__main__':
    main()