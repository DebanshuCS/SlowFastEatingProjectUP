#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Merge the array to a specific length.

:param window_num: the length of return array
:type window_num: int
:param rate: the ratio of 0 to the whole input array
:type window_num: float
:param label: the input array
:type window_num: list
:return: merged array
:return type: list
"""
def adjust(window_num, rate, label):
    window = [[]]
    i = 1
    j = 0
    count = 0
    rate_num = window_num * rate
    label_adjusted = []
    for i in range(len(label)):
        if (i+1) % window_num == 0:
            j = j+1
            window.append([])
        window[j].append(label[i])
    for i in range(j):
        for k in range(len(window[i])):
            if window[i][k] == 1:
                count = count + 1
        # 1: eating; 0: non-eating
        if count > rate_num:
            count = 0
            label_adjusted.append(1)
        else:
            count = 0
            label_adjusted.append(0)
    return label_adjusted

"""
Merge the array to a specific length using overlapping method.

:param window_num: the length of original return array
:type window_num: int
:param rate: the ratio of 0 to the whole input array
:type window_num: float
:param label: the input array
:type window_num: list
:return: merged array
:return type: list
"""
def adjust_mid(window_num, rate, label):
    half = window_num//2
    window_num_mid = 2*(len(label)//window_num)-1
    label_mid = []
    label_temp = []
    start_index = 0
    end_index = window_num
    for num in range(window_num_mid):
        label_temp.append(label[start_index:end_index])
        start_index += half
        end_index += half

    for i in range(len(label_temp)):
        for j in range(len(label_temp[i])):
            label_mid.append(label_temp[i][j])

    label_mid = adjust(window_num, rate, label_mid)

    return label_mid
