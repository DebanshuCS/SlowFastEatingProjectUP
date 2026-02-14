#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import csv
import sys
import os
import scipy.interpolate as interp
from scipy import signal

fs = 500  # fs means frequency of the data




def transfer(path, start=-1, end=-1, truelen=0):
    """
    Transfer binary file to coordinate data

    Parameters:
      path: Str
       the path of binary file
      start,end: Int
       the time range of required data[the unit could be 1/fs sec].By default,it will be the whole range of the data file.
      truelen: Int
       represent the true length of data

    Returns:
      x: (N,) array_like
        A 1-D array of real values. It represents the time coordinates.
      y: (N,) array_like
        A 1-D array of real values. It represents the data coordinates.
      x0: (N,) array_like
        A 1-D array of real values. It represents the time coordinates.
      y0: (N,) array_like
        A 1-D array of real values. It represents the clipped data coordinates.
    """
    f = open(path, "r")
    fv = np.vectorize(lambda x:(x - 2048)/2048)
    y0 = fv(np.fromfile(f, dtype=np.uint16))
    len_initial = len(y0)
    x0 = range(len_initial)
    if end == -1 or end > len_initial:
        end = len_initial
    if start < 0 or start > len_initial:
        start = 0
    y = y0[start:end]
    # print(y)
    if truelen != 0:
        # todo : stretch the y to specified length
        print('-----RESAMPLE--->')
        y = np.array(y)
        # y_interp = interp.interp1d(np.arange(y.size), y)
        y = signal.resample(y,truelen)
        # y = y_interp(np.linspace(0, y.size - 1, truelen))
    else:
        truelen = len(y)
    x = []
    i = 0  # i = start
    for row in range(truelen):
        x.append(i / fs)
        i = i + 1
    return x, y, x0, y0


# Write the data to the csv files
def write(path, x, y, y0):
    makeDir(path + '_Dir_' + str(fs))
    with open(path + '_Dir_' + str(fs) + '/orignalData(no_clip).csv', 'w', newline="") as f:
        writer = csv.writer(f)
        for item in y0:
            row = [item]
            writer.writerow(row)
    # with open(path + '_Dir/' + 'res.csv', 'w', newline="") as f:
    # 	writer = csv.writer(f)
    # for itemx, itemy in zip(x, y):
    # 		row = [itemx, itemy]
    # 		writer.writerow(row)
    with open(path + '_Dir_' + str(fs) + '/data.csv', 'w', newline="") as f:
        writer = csv.writer(f)
        for item in y:
            row = [item]
            writer.writerow(row)


# Plot the two images of original data and clipped data
def plot(x, y, x0, y0, start=-1, end=-1):
    plt.figure()
    if start == -1 and end == -1:
        ax1 = plt.subplot(211)
        plt.plot(x0, y0)
        plt.xlabel('1/fs seconds(fs=' + str(fs) + ')')
        plt.ylabel('data')
        plt.title('original Data')
        ax2 = plt.subplot(212)
        plt.plot(x, y)
        plt.xlabel('seconds')
        plt.ylabel('data')
        plt.title('clipped Data')
        plt.show()
    if start != -1 and end != -1:
        plt.plot(x[start * fs:end * fs], y[start * fs:end * fs])
        plt.xlabel('seconds')
        plt.ylabel('data')
        plt.title('clipped Data')
        plt.show()


# Create the Directory
def makeDir(Path):
    # curPath=os.getcwd()
    # targetPath=curPath+os.path.sep+relativePath
    if not os.path.exists(Path):
        os.makedirs(Path)
    else:
        print('The Directory already exists！')


# plot the image around the point(arr: A 1-D array of the points)
def plot_point(x, y, arr):
    plt.figure()
    for point in arr:
        range = [fs * (point - 5), fs * (point + 5)]
        plt.plot(x[0:2 * fs], y[range[0]:range[1]], label=str(point))
        plt.xlabel('seconds')
        plt.ylabel('data')
    plt.legend()
    plt.show()


if __name__ == '__main__':
    # path = '/Users/auracle/Desktop/YiyangLu/script/binary_to_csv/0.BIN'
    # x, y, x0, y0 = transfer(path, 94500, 1917300, 4299 * 500)
    # path = '/Users/auracle/Desktop/YiyangLu/script/binary_to_csv/1.BIN'
    # x, y, x0, y0 = transfer(path,74000,1662000,3696*fs)
    # path = '/Users/auracle/Desktop/YiyangLu/script/binary_to_csv/2.BIN'
    # x, y, x0, y0 = transfer(path, 58500, 1428900, 3220 * fs)
    # path = '/Users/auracle/Desktop/YiyangLu/script/binary_to_csv/3.BIN'
    # x, y, x0, y0 = transfer(path, 426000, 4008000, 3371 * fs)
    # path = '/Users/auracle/Desktop/YiyangLu/script/binary_to_csv/4.BIN'
    # x, y, x0, y0 = transfer(path, start=461000, end=3815000, truelen=3251*fs)
    # path = '/Users/auracle/Desktop/YiyangLu/script/binary_to_csv/5.BIN'
    # x, y, x0, y0 = transfer(path, start=1220000, end=2050000, truelen=830*fs)
    # path = '/Users/auracle/Desktop/YiyangLu/script/binary_to_csv/6.BIN'
    # x, y, x0, y0 = transfer(path, start=3584000, end=25152000, truelen=2696*fs)
    # path = '/Users/auracle/Desktop/YiyangLu/script/binary_to_csv/7.BIN'
    # x, y, x0, y0 = transfer(path, start=1680000, end=25776000, truelen=3012*fs)
    # path = '/Users/auracle/Desktop/YiyangLu/script/binary_to_csv/8.BIN'
    # x, y, x0, y0 = transfer(path, start=44*fs, end=3028*fs, truelen=2980*fs)
    # path = '/Users/auracle/Desktop/YiyangLu/script/binary_to_csv/9.BIN'
    # x, y, x0, y0 = transfer(path, start=12*fs, end=3096*fs, truelen=3079*fs)
#    path = '/Users/auracle/Desktop/YiyangLu/script/binary_to_csv/10.BIN'
#    x, y, x0, y0 = transfer(path, start=40*fs, end=3416*fs, truelen=3370*fs)
    path = './11_AUR0057_visit2/AUR0057.BIN'
    x, y, x0, y0 = transfer(path, start=36*fs, end=2948*fs, truelen=2899*fs)
    write(path, x, y, y0)
    # plot(x, y, x0, y0)s
    # arr for mounthful start time
    # arr = [191, 194, 231, 248, 267, 291, 301, 306, 310, 314, 319, 349, 413, 458, 584, 593, 638, 644, 652, 656]
    # arr for food type
    # arr = [72,88,100,106]
    # plot_point(x,y,arr)
