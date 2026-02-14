#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import sys

from shrink import shrink

def combine(folder, files, collection_rate, sampling_rate):
    print('Reading and shrinking files...')
    shrunk_files = []
    for filename in files:
        temp = []
        with open(os.path.join(folder, filename), 'r') as datafile:
            print(os.path.join(folder, filename))
            for row in csv.reader(datafile, delimiter=','):
                temp.append([float(row[0])])
            shrunk_files.append(shrink(temp, collection_rate, sampling_rate))       # change to read config file

    print('Concatenating files...')
    combined = []
    for shrunk_file in shrunk_files:
        for row in shrunk_file:
            # test the possibility to use raw ADC value (10bits & 3.3V)
            # row[:] = [int(float(x) * 1024 / 3.3) for x in row] 
            combined +=row
    return combined

def combine_old(folder, files, collection_rate, sampling_rate):
    print('Reading and shrinking files...')
    shrunk_files = []
    for filename in files:
        temp = []
        with open(os.path.join(folder, filename), 'r') as datafile:
            print(os.path.join(folder, filename))
            for row in csv.reader(datafile, delimiter=','):
                temp.append(row)
            shrunk_files.append(shrink(temp, collection_rate, sampling_rate))       # change to read config file

    print('Concatenating files...')
    combined = []
    for shrunk_file in shrunk_files:
        for row in shrunk_file:
            # test the possibility to use raw ADC value (10bits & 3.3V)
            # row[:] = [int(float(x) * 1024 / 3.3) for x in row]
            combined +=row
    return combined
