#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import scipy.io.wavfile
from numpy import *
import sys
avg = 2048 # 12bit audio

# normalizing
def f(x):
    return int16(x - avg)

# data = scipy.io.wavfile.read('output.wav')
# print(type(data))
# print(data)
# exit(0)
#csv_array = np.loadtxt('data.csv', delimiter=',', dtype=float64)
file = open(sys.argv[1], "r")
csv_array = np.fromfile(file, dtype=np.uint16)
#min = np.amin(csv_array)
#max = np.amax(csv_array)
f = np.vectorize(f)
wav_array = f(csv_array)

print(wav_array)


scipy.io.wavfile.write(sys.argv[1]+'.wav', 8000, wav_array)


