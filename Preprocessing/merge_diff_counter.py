import numpy as np
import matplotlib.pyplot as plt
import csv
import sys
import os
from sklearn import preprocessing

def main():
	if len(sys.argv) < 2:
		print('Usage: ./plot.py silence_datafile.txt')
		exit(1)

	folders = sys.argv[1:]

	labels = []
	for folder in folders:
		person_label =[]
		with open(os.path.join(folder, 'labels_1s.csv'), 'r') as datafile:
			print(os.path.join(folder, 'labels_1s.csv'))
			for row in csv.reader(datafile, delimiter=','):
				person_label.append(row)
		for i in range(len(person_label)):
			person_label[i] = int(person_label[i][0])
		labels.append(person_label)
	labels = np.concatenate(labels)
	start = 0
	i = 0
	p_num = 0
	while (i < len(labels)-2):
		if (labels[i] == labels[i+1] and labels[i+1] == labels[i+2]):
			p_num += 1
		i += 3

	diff = (len(labels)//3) - p_num

	diff_rate = diff/(len(labels)//3)



	print(diff)

	print(diff_rate)
	# print(len(labels))

if __name__ == '__main__':
	main()