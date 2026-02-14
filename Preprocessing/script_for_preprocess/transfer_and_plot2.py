#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import librosa
import pandas as pd
import matplotlib.pyplot as plt
import csv
import sys
import os
import scipy.interpolate as interp
from scipy import signal

fs = 500  # fs means frequency of the data

def g2file(path,start=-1,end=-1,mid_peak0=-1,mid_peak1=-1,truelen=0,threetap0=-1,threetap1=-1):

    x, y, x0, y0 = transfer(path, start=start, end=end, truelen=truelen)

    x_1, y_1, x0_1, y0_1 = transfer(path, start=start, end=mid_peak0, truelen=threetap0)
    x_2, y_2, x0_2, y0_2 = transfer(path, start=mid_peak1, end=end, truelen=truelen-threetap1)

    ax1 = plt.subplot(311)
    plt.plot(range(len(y)), y)
    plt.axvline(x=threetap0*fs-fs, color='r')
    plt.axvline(x=threetap1*fs, color='r')

    ax1 = plt.subplot(312)
    plt.plot(x_1, y_1)

    ax2 = plt.subplot(313)
    plt.plot(x_2, y_2)
    plt.show()

    write(path+'_session0_', x_1, y_1, y0_1)
    write(path+'_session1_', x_2, y_2, y0_2)

    write(path + '_Dir_' + str(fs) + '/_session0_',x,y[:threetap0*fs-fs],y0)
    write(path + '_Dir_' + str(fs) + '/_session1_',x,y[threetap1*fs:],y0)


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
    sr = (end-start) / (truelen+1)
    print('-----RESAMPLE--->')
    print('sr:'+str(sr))
    y = y0[int(start+sr//2):int(end-sr//2)]
    # print(y)
    if truelen != 0:
        # todo : stretch the y to specified length
        y = np.array(y)
        # y_interp = interp.interp1d(np.arange(y.size), y)

        y = librosa.resample(y,sr,fs,scale=True)
        print(len(y) / fs)
        y = librosa.util.fix_length(y,truelen*fs)
        # y = signal.resample(y,truelen)
    # y = y_interp(np.linspace(0, y.size - 1, truelen))
    else:
        truelen = len(y)//fs
    x = []
    i = 0  # i = start
    for row in range(truelen*fs):
        x.append(i / fs)
        i = i + 1
    return x, y, x0, y0


# Write the data to the csv files
def write(path, x, y, y0):
    makeDir(path + '_Dir_' + str(fs))
    # with open(path + '_Dir_' + str(fs) + '/orignalData(no_clip).csv', 'w', newline="") as f:
    #     writer = csv.writer(f)
    #     for item in y0:
    #         row = [item]
    #         writer.writerow(row)
    # with open(path + '_Dir/' + 'res.csv', 'w', newline="") as f:
    #     writer = csv.writer(f)
    # for itemx, itemy in zip(x, y):
    #         row = [itemx, itemy]
    #         writer.writerow(row)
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
     g2file('./01_AUR0076/SAMPLE0.BIN',start=73718,end=1662680,mid_peak0=640050,mid_peak1=730000,truelen=3696,threetap0=1322,threetap1=1526)
    # g2file('./02_AUR0037_visit1/SAMPLE0.BIN',start=58200,end=1429000,mid_peak0=397400,mid_peak1=507125,truelen=3220,threetap0=796,threetap1=3220-2166)
    # g2file('./03_AUR0197_visit1/SAMPLE0.BIN',start=425825,end=3935000,mid_peak0=1576000,mid_peak1=1583600,truelen=3371,threetap0=1105,threetap1=3371-2258)
    # g2file('./04_AUR0066_visit1/SAMPLE0.BIN',start=460200,end=3815360,mid_peak0=1187825,mid_peak1=1526500,truelen=3251,threetap0=705,threetap1=3251-2213)
    # g2file('./06_AUR0037_visit2/AUR0037_visit2.BIN',start=3549400,end=25158000,mid_peak0=10032000,mid_peak1=13065000,truelen=2696,threetap0=809,threetap1=2696-1508)
    # g2file('./07_AUR0153_visit1/AUR0153.BIN',start=1659500,end=25800000,mid_peak0=6508750,mid_peak1=8626500,truelen=3012,threetap0=605,threetap1=3012-2143)
    # g2file('./08_AUR0057_visit1/AUR0057.BIN',start=341500,end=24228500,mid_peak0=2408500,mid_peak1=6917000,truelen=2980,threetap0=257,threetap1=2980-2159)
    # g2file('./09_AUR0038_visit1/AUR0038.BIN',start=89500,end=24770000,mid_peak0=5097000,mid_peak1=7352500,truelen=3079,threetap0=625,threetap1=3079-2173)
    # g2file('./10_AUR0038_visit2/AUR0038.BIN',start=316500,end=27332000,mid_peak0=5800000,mid_peak1=9585000,truelen=3370,threetap0=683,threetap1=3370-2214)
    # g2file('./11_AUR0057_visit2/AUR0057.BIN',start=278250,end=23595000,mid_peak0=3298500,mid_peak1=5670000,truelen=2899,threetap0=375,threetap1=2899-2229)
    # g2file('./12_AUR0029_visit1/AUR0029.BIN',start=445500,end=30345000,mid_peak0=11139500,mid_peak1=12765250,truelen=3714,threetap0=1328,threetap1=3714-2184)
     g2file('./13_AUR0029_visit2/AUR0029.BIN',start=903750,end=31284750,mid_peak0=10133000,mid_peak1=11793500,truelen=3774,threetap0=1146,threetap1=3774-2421)
    # g2file('./14_AUR0029_visit3/AUR0029.BIN',start=60800,end=25503500,mid_peak0=6677000,mid_peak1=8501000,truelen=3161,threetap0=822,threetap1=3161-2112)
    # g2file('./15_AUR0043_visit1/AUR0043.BIN',start=199800,end=28530750,mid_peak0=8961894,mid_peak1=11260900,truelen=3520,threetap0=1089,threetap1=3520-2145)
#    g2file('16_AUR0057_visit3/AUR0057.BIN',start=1078600, end=21943000,mid_peak0=5485700,mid_peak1=7612000,truelen=2625,threetap0=554,threetap1=2625-1804)
    # g2file('./17_AUR0117_visit1/AUR0117.BIN', start=2082000, end=27754000,mid_peak0=8518800,mid_peak1=10534500,truelen=3229,threetap0=810,threetap1=3229-2165)
#    g2file('./18_AUR0117_visit2/AUR0117.BIN', start=110880, end=1576420,mid_peak0=371520,mid_peak1=496460,truelen=2950,threetap0=525,threetap1=2950-2173)
#    g2file('./19_AUR0037_visit3/AUR0037.BIN', start=79280, end=1496240,mid_peak0=516880,mid_peak1=613530,truelen=2852,threetap0=881,threetap1=2852-1776)
#    g2file('./20_AUR0043_visit3/AUR0043.BIN', start=76600, end=1532660,mid_peak0=469015,mid_peak1=646180,truelen=2930,threetap0=790,threetap1=2930-1784)
#    g2file('./21_AUR0049_visit1/AUR0049.BIN', start=100920, end=1650350,mid_peak0=458270,mid_peak1=584310,truelen=3119,threetap0=719,threetap1=3119-2146)
#    g2file('22_AUR0049_visit2/SAMPLE0.BIN', start=61175, end=1696480,mid_peak0=369500,mid_peak1=578400,truelen=3292,threetap0=620,threetap1=3292-2251)
#    g2file('23_AUR0153_visit2/SAMPLE0.BIN', start=1182500, end=21158600,mid_peak0=4883512,mid_peak1=6676200,truelen=2482,threetap0=459,threetap1=2482-1799)
#    g2file('24_AUR0153_visit3/SAMPLE0.BIN', start=4280, end=1448380,mid_peak0=174580,mid_peak1=281980,truelen=2908,threetap0=342,threetap1=2908-2349)

#    g2file('25_AUR0038_visit3/AUR0038.BIN',start=1364000,end=22556000,mid_peak0=6215800,mid_peak1=8046000,truelen=2634,threetap0=602,threetap1=2634-1803)

#problem: g2file('./AUR0043_visit2_mismatching/AUR0043.BIN',start=1978300,end=-1,mid_peak0=9750700,mid_peak1=12976000,truelen=3531,threetap0=966,threetap1=3531-2164)
#problem:    g2file('AUR0079_visit1_mismatching/AUR0079.BIN',start=128250,end=2737200,mid_peak0=995500,mid_peak1=1218250,truelen=2471,threetap0=830,threetap1=2471-1427)


