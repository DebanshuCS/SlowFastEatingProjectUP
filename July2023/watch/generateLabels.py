#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import os


import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import pandas as pd

import July2023.watch.Config as cfg



def processData(csvData,fileName):
    print csvData
    eat_periods = []
    start_time = 0
    end_time = 0
    length = len(csvfile)
    for index, row in enumerate(csvfile):
        if (index >= 0):
            if row[4] == '80':
                start_time = time2sec(row[0])
                print start_time
            if row[4] == '0' or row[4] == '10':
                newline= [time2sec(row[0]) - start_time, time2sec(row[1]) - start_time, int(row[3]), row[2],
                           int(row[4])]
                print newline
                eat_periods.append(newline)
            if index == length - 1:  # if row[4] == '9':
                print(row[0])
                print(length)
                end_time = time2sec(row[0])  # the time of end three tap
                break


    labels = [0] * (end_time - start_time)*202

    for segment in eat_periods:
        try:
            if segment[4] == 0:
                for i in range(segment[0]*202, segment[0]*202+505):
                    labels[i] = 1

        except:
            continue

    labels = pd.DataFrame(labels)
    labels.to_csv(fileR.replace(participants + '-Fast.csv', 'labels_1s.csv').replace(participants + '-Normal.csv',
                                                                                     'labels_1s.csv'), index=False,
                  header=False)
    exit(0)






def process(csvfile, session,fileR,pid):
    """
        Process the raw annotation data

        Parameters:
        Sys.argv[]: Str
        Path of the raw annotation data

        Output:
        files:
        ├── <Sys.argv[1]>_Dir/
        ├──     eat_periods.csv : the overview of annotation data
        ├──     labels_1s.csv : labels_food_1s.csv//One second labels for eat detection, in which 0 means Eating and 1 means No-Eating.
        ├──     labels_chewnumber_1s.csv : One second labels for chewnumber detection, in which 0 means No-Eating and the other numbers mean chewnumber.
        ├──     labels_food_1s.csv  : One second labels for food detection, in which 0 means No-Eating and the other numbers mean the food type.
        ├──     labels_mouthful_1s.csv : One second labels for mouthful detection, in which 0 means No-Eating and 1 means Mouthful-start.
        images:
        the chart of mouthful rate changes
        the chart of chew rate changes
        """
    eat_periods = []
    start_time = 0
    end_time = 0
    length = len(csvfile)
    for index, row in enumerate(csvfile):
        if (index >= 0):
            if index == 0:  # if row[4] == '8':
                start_time = time2sec(row[1])  # the time of start three tap
            if row[4] == '0' or row[4] == '10':
                newline = [time2sec(row[0]) - start_time, time2sec(row[1]) - start_time, int(row[3]), row[2],
                           int(row[4])]
                eat_periods.append(newline)
            if index == length - 1:  # if row[4] == '9':
                print(row[0])
                print(length)
                end_time = time2sec(row[0])  # the time of end three tap
    labels = [1] * (end_time - start_time)  # [1] means no eat
    labels_food = [0] * (end_time - start_time)  # 0 means no eat
    labels_chewrate = [0] * (end_time - start_time)  # 0 means no eat
    labels_mouthfulStarttime = [0] * (end_time - start_time)
    for segment in eat_periods:
        try:
            if segment[4] == 0:
                labels_mouthfulStarttime[segment[0]] = 1
                labels_mouthfulStarttime[segment[0]-1] = 1
                labels_mouthfulStarttime[segment[0]-2] = 1
                labels_mouthfulStarttime[segment[0]+1] = 1
                labels_mouthfulStarttime[segment[0]+2] = 1
            for i in range(segment[0], segment[1]):
                labels[i] = 0
                labels_food[i] = ord(segment[3]) - ord('A') + 1
                labels_chewrate[i] = segment[2] / (segment[1] - segment[0])
        except:
            continue
    eat_periods = pd.DataFrame(eat_periods)
    labels = pd.DataFrame(labels)
    #labels_food = pd.DataFrame(labels_food)
    labels_chewrate = pd.DataFrame(labels_chewrate)
    labels_mouthfulStarttime = pd.DataFrame(labels_mouthfulStarttime)
    eat_periods.to_csv(fileR.replace(participants+'-Fast.csv','eat_periods.csv').replace(participants+'-Normal.csv','eat_periods.csv'), index=False, header=False)#                       SETTINGS.BASE_FOLDER+'/Participant10/Fast Eating/' + '/eat_periods.csv', index=False, header=False)
    labels.to_csv(fileR.replace(participants+'-Fast.csv','labels_1s.csv').replace(participants+'-Normal.csv','labels_1s.csv'), index=False, header=False)                                                   #SETTINGS.BASE_FOLDER+'/Participant10/Fast Eating/' + 'labels_1s.csv', index=False, header=False)
    #labels_food.to_csv(sys.argv[1] + str(session) + '/labels_1s.csv', index=False, header=False)
    labels_chewrate.to_csv(fileR.replace(participants+'-Fast.csv','labels_chewnumber_1s.csv').replace(participants+'-Normal.csv','labels_chewnumber_1s.csv'), index=False, header=False)                                                           # SETTINGS.BASE_FOLDER+'/Participant10/Fast Eating/' + '/labels_chewnumber_1s.csv', index=False, header=False)
    labels_mouthfulStarttime.to_csv(fileR.replace(participants+'-Fast.csv','labels_mouthful_1s.csv').replace(participants+'-Normal.csv','labels_mouthful_1s.csv'), index=False, header=False)                                                         #SETTINGS.BASE_FOLDER+'/Participant10/Fast Eating/' + '/labels_mouthful_1s.csv', index=False, header=False)


# plot the charts of mouthful rate changes and chew rate changes
    plot_mouthfulrate(eat_periods)
    plot_chewrate(eat_periods)

# foodtype : defaulf is '0', means selecting all food.
def plot_mouthfulrate(eat_periods, foodtype='0'):
    window = 5 * 60
    timeseries = monthful_convert(eat_periods, window, window // 2, foodtype)
    x = []
    y = []
    for row in timeseries:
        # x.append('['+str(row[0]*150)+':'+str(row[0]*150+300)+']')
        x.append(row[0])
        y.append(row[1])

    plt.figure()
    plt.plot(x, y)
    plt.xlabel('window(duration: 300 seconds)')
    plt.ylabel('mouthful times')
    plt.title('MonthfulRate_with_Windows_of_300seconds')
    plt.show()
#    plt.savefig()


def plot_chewrate(eat_periods):
    timeseries = chew_convert(eat_periods)
    x = []
    y = []
    for row in timeseries:
        x.append(row[0])
        y.append(row[1])

    plt.figure()
    plt.plot(x, y)
    plt.xlabel('seconds')
    plt.ylabel('chew rate per second')
    plt.title('ChewRatePerSecond')
    plt.show()


def monthful_convert(data, samples_per_window, samples_per_step, foodtype='0'):
    length = data.at[len(data) - 1, 1]
    start = 0
    end = start + samples_per_window
    raw = []
    counter = 0
    if foodtype != '0':
        data = data.where(data[3] == foodtype).dropna()
    while True:
        raw.append([counter, 0])
        counter += 1
        start += samples_per_step
        end = start + samples_per_window
        if end - samples_per_step > length:
            break
    for index, row in data.iterrows():
        if row.at[0] // samples_per_step == 0:
            raw[int(row.at[0] // samples_per_step)][1] += 1
        else:
            raw[int(row.at[0] // samples_per_step - 1)][1] += 1
            if row.at[0] // samples_per_step < len(raw):
                raw[int(row.at[0] // samples_per_step)][1] += 1
    return raw


def chew_convert(data):
    raw = []
    for index, row in data.iterrows():
        if row[1] == row[0]: continue
        chewrate = row[2] / (row[1] - row[0])
        for i in range(row[0], row[1]):
            raw.append([i, chewrate])
    return raw


def time2sec(timeStr):
    timeStr = timeStr.replace('[', '')
    timeStr = timeStr.replace(']', '')
    splitted = timeStr.split(':')
    return (int(splitted[0]) * 3600 + int(splitted[1]) * 60 + int(splitted[2]))


def makeDir(Path):
    # curPath=os.getcwd()
    # targetPath=curPath+os.path.sep+relativePath
    if not os.path.exists(Path):
        os.makedirs(Path)
    else:
        print('The Directory already exists！')


if __name__ == '__main__':
    for participants in cfg.Participants:
        fastFile = cfg.BASE + participants.replace('P','') + os.path.sep + 'Fast Eating' + os.path.sep + participants+'-Fast.csv'
        normalFile = cfg.BASE + participants.replace('P','') + os.path.sep + 'Normal Eating' + os.path.sep + participants+'-Normal.csv'

        print(participants," Fast file ", 'Yes' if os.path.isfile(fastFile) else 'No')
        print(participants," Normal file ", 'Yes' if os.path.isfile(normalFile) else 'No')

        for fileR in [fastFile,normalFile]:
            with open(fileR, 'r') as f:
                print('reading ',participants,fileR)
                csvfile = list(csv.reader(f))
                for index, row in enumerate(csvfile):
                    if row[4] == '90':
                        break
                processData(csvfile[1:index + 1],fileR)
        #         process(csvfile[1:index + 1], '_meal',fileR,participants)


