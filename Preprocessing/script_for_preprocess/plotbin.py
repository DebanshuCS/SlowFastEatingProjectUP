#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
import csv
import sys
from scipy.signal import find_peaks

def main():
	fs = 500
	fv = np.vectorize(lambda x: (x - 2048)/2048)
	if len(sys.argv) < 2:
		print('Usage: ./plot.py file_name')
		exit(1)
		
	f = open(sys.argv[1], "r")
	y = fv(np.fromfile(f, dtype=np.uint16))

	x = []
	i = 0
	for row in range(len(y)):
		x.append(i/fs)
		i = i+1

	x2 = range(len(y))
	print("Duration:",len(y)/fs, "seconds")
	print('len:',len(y))
	# print(y)

#    np.savetxt("res.txt", y, fmt='%d')

	avgy = []
	for ii in range(249,len(y)):
		avgy.append(np.average(y[ii-249:ii]))

	peaks, _ = find_peaks(y, height=-0.25,distance=500)

	#avgyPeaks = []
	#for ii in peaks:
	#	avgyPeaks.append(avgy[ii])

	plt.figure()
	plt.plot(x2,y)
	plt.plot(peaks, y[peaks], "x")
	plt.plot(x2[249:],avgy)
	plt.show()

if __name__ == '__main__':
	main()
