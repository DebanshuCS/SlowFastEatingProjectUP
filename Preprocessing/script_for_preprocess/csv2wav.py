#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import numpy as np
import scipy.io.wavfile
from numpy import *
import sys
avg = 2048 # 12bit audio

# adjusting
def f(x):
    return (x - avg)/avg

def wav(file):
	# csv_array = np.fromfile(file, dtype=np.uint16)
	csv_array = np.loadtxt(file, delimiter=',', dtype=float64) #For csv file
	print(csv_array)
	#min = np.amin(csv_array)
	#max = np.amax(csv_array)
	fv = np.vectorize(f)
	wav_array = fv(csv_array)
	scipy.io.wavfile.write(file.name+'.wav', 8000, wav_array)



# data = scipy.io.wavfile.read('output.wav')
# print(type(data))
# print(data)
# exit(0)
if os.path.isfile(sys.argv[1]):
	file = open(sys.argv[1], "r")
	wav(file)
if os.path.isdir(sys.argv[1]):
	for filename in os.listdir(sys.argv[1]):
		if filename.startswith('filted'):
			fileitem = open(sys.argv[1]+filename,"r")
			print("file:"+str(fileitem.name)+" is transfering")
			wav(fileitem)