#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
import csv
import sys


def main():
    fs = 500
    if len(sys.argv) < 2:
        print('Usage: ./plot.py file_name')
        exit(1)

    # f = open(sys.argv[1], "r")
    y = np.loadtxt(sys.argv[1], dtype=float, delimiter=',')

    x = []
    i = 0
    for row in range(len(y)):
        x.append(i / fs)
        i = i + 1

    print("Duration:", len(y) / fs, "seconds")
    print('len:', len(y))
    # print(y)

    np.savetxt("res.txt", y, fmt='%d')

    plt.figure()
    plt.plot(x, y)
    plt.show()


if __name__ == '__main__':
    main()
