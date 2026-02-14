import os
import numpy as np
import pandas as pd
import July2023.watch.Config as cfg
from datetime import datetime


outputFile = cfg.OUTPUT

for participants in cfg.Participants:
    for type_of_File in ['fast','normal']:
        outpath = (outputFile + os.path.sep + participants + os.path.sep + 'Fast Eating' + os.path.sep + 'watch') if type_of_File == 'fast' else outputFile + os.path.sep + participants + os.path.sep + 'Normal Eating' + os.path.sep + 'watch'
        mergedFile = outpath + os.path.sep + 'accel-gyro4.csv'
        if not os.path.isfile(mergedFile):
            print("DID NOT FIND ACCELGYRO FILE FOR FOR ",mergedFile)
            exit(-1)

        print mergedFile
        data = pd.read_csv(mergedFile,header=0)

        # index=0
        # print ("Starting",mergedFile)
        # # while True:
        # #     try:
        # #         if index-1 >= len(data.index):
        #             break
        #
        #         if np.abs(int(data.iloc[index][0]) - int(data.iloc[index+1][0])) > 50:
        #             print ("Gap exceeded by ",np.abs(int(data.iloc[index][0]) - int(data.iloc[index+1][0]))," for ",data.iloc[index:index+2])
        #         index+=1
        #
        #     except Exception as exc:
        #         print exc
        #
        # exit(0)
        #
        #

