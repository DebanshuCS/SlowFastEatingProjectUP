#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import csv
import pandas as pd

def convert(data, sample_rate, use_emg=False):
    window_size = sample_rate // 5                  # default to 5 windows per second

    raw = []
    counter = 0
    for row in data:
        if use_emg:
            # legacy from back when emg was still used
            raw.append([counter // window_size + 1, counter % window_size, float(row[0]), float(row[1])])
        else:
            raw.append([counter // window_size + 1, counter % window_size, float(row)])
        counter += 1
        
    raw = raw[:window_size * (len(raw) // window_size)]             # trim the list to multiples of window size

    if use_emg:
        df = pd.DataFrame(raw, index=None, columns=['id', 'time', 'contact', 'emg'])
    else:
        df = pd.DataFrame(raw, index=None, columns=['id', 'time', 'contact'])
    
    return df

def sw_convert(data, samples_per_window, samples_per_step, use_emg=False):
    length = len(data)

    start = 0
    end = start + samples_per_window

    raw = []
    counter = 0
    while end <= length:
        for i in range(start, end):
            if use_emg:
                # legacy from back when emg was still used
                raw.append([counter // samples_per_window + 1, counter % samples_per_window, float(data[i]), float(data[i][1])])
            else:
                raw.append([counter // samples_per_window + 1, counter % samples_per_window, float(data[i])])
            counter += 1
        start += samples_per_step
        end = start + samples_per_window

    # raw = raw[:samples_per_window * (len(raw) // samples_per_window)]

    if use_emg:
        df = pd.DataFrame(raw, index=None, columns=['id', 'time', 'contact', 'emg'])
    else:
        df = pd.DataFrame(raw, index=None, columns=['id', 'time', 'contact'])
    
    return df

def chew_convert(data,raw_samples_per_window,raw_person_label):
    samples_per_window = []
    for row in raw_person_label:
        samples_per_window.append(int(row[1])*raw_samples_per_window)
    start = 0
    raw = []
    counter_id = 1
    counter_time = 0
    for index in range(len(samples_per_window)):
        end = start + samples_per_window[index]
        for i in range(start, end):
            raw.append([counter_id, counter_time % samples_per_window[index], float(data[i][0])])
            counter_time += 1
        counter_id += 1
        start += samples_per_window[index]

    df = pd.DataFrame(raw, index=None, columns=['id', 'time', 'contact'])
    return df

# raw_label : < int idx1,int 'scale change', int 'duration'>[]  when 'scale change' == 0, it means no-eat-FoodType(A/B/C)
def scale_convert(data,raw_label,person_len_list,raw_samples_per_window=500):
    samples_per_window = []
    labels = []
    flag_idx1 = 0

    for row in raw_label:
        samples_per_window.append(int(row[2]) * raw_samples_per_window)
        if row[1] != 0:
            # print(row[1])
            if row[0] != flag_idx1:
                labels.append(row[1])
                flag_idx1 = row[0]


    start = 0
    raw = []
    counter_id = -1
    line = []
    for i in person_len_list:
        counter_id += i

    flag_idx1 = 0
    counter_time = 0
    for index in range(len(samples_per_window)):

        end = start + samples_per_window[index]
        # filter -> get the series of one food
        if raw_label[index][1] != 0:
            for i in range(start, end):
                if raw_label[index][0] != flag_idx1:
                    counter_id += 1
                    counter_time = 0
                    flag_idx1 = raw_label[index][0]
                    # print(line)
                line = [counter_id, counter_time, float(data[i])]
                raw.append([counter_id, counter_time, float(data[i])])
                counter_time += 1


        start += samples_per_window[index]

    df = pd.DataFrame(raw, index=None, columns=['id', 'time', 'contact'])
    return df,labels

# raw_label : < int idx1,int 'scale change', int 'duration'>[]  when 'scale change' == 0, it means no-eat-FoodType(A/B/C)
def scale_convert2unit(data,raw_label,person_len_list,raw_samples_per_window=500):
    sr = 500
    samples_per_window = []
    labels = []
    onelen = 0# means: len(one food series) // sr , when the series are belong to the same [idx1] in raw_label<>
    flag_idx1 = 0
    weight_delta = 0
    for row in raw_label:
        samples_per_window.append(int(row[2]) * raw_samples_per_window)
        if row[1] != 0:
            if row[0] != flag_idx1:
                if onelen!=0:
                    labels.extend([weight_delta/onelen]*onelen)
                weight_delta = row[1]
                onelen = 0
                onelen += row[2]
                flag_idx1 = row[0]
            elif row[0] == flag_idx1:
                onelen += row[2]
                weight_delta = row[1]
    if onelen != 0:labels.extend([weight_delta / onelen] * onelen)

    start = 0
    raw = []
    counter_id = 0
    for i in person_len_list:
        counter_id += i

    flag_idx1 = 0
    counter_time = 0
    for index in range(len(samples_per_window)):
        end = start + samples_per_window[index]
        # filter -> get the series of one food
        if raw_label[index][1] != 0:
            for i in range(start, end):
                # if raw_label[index][0] != flag_idx1:
                #     counter_id += 1
                #     counter_time = 0
                #     flag_idx1 = raw_label[index][0]
                    # print(line)
                raw.append([counter_id, counter_time % sr, float(data[i])])
                counter_time += 1
                if counter_time%sr == 0:
                    counter_id += 1

        start += samples_per_window[index]

    df = pd.DataFrame(raw, index=None, columns=['id', 'time', 'contact'])
    return df,labels

