import csv
import os
import numpy as np
import pandas as pd
import July2023.watch.Config as cfg
from datetime import datetime


import matplotlib
matplotlib.use('tkagg')
import matplotlib.pyplot as plt
from pandas.plotting import lag_plot

sync = pd.read_csv(cfg.BASE_VISUAL+'sync3.csv',header=1,delimiter='\t')
print(sync.keys())

##This is issue in 11 Normal

check_from = 'P11'
startChecking=False


for participants in cfg.Participants:
    if participants is check_from:
        startChecking=True

    if not startChecking:
        continue


    for type_of_File in ['fast', 'normal']:
        path = (cfg.BASE_VISUAL + participants.replace('P',
                                                'Participant') + os.path.sep + 'Fast Eating' + os.path.sep + 'watch'+ os.path.sep + 'accel.csv') if type_of_File == 'fast' else cfg.BASE_VISUAL + participants.replace(
            'P', 'Participant') + os.path.sep + 'Normal Eating' + os.path.sep + 'watch'+ os.path.sep + 'accel.csv'

        print(path)

        data = pd.read_csv(path,header=0)
        #
        # # get the sync time for that participant

        syncval = sync.loc[(sync['pid'] == int(participants.replace('P', ''))) & (sync['type'] == type_of_File)][
                 'watch']
        try:
            syncTime = int(syncval)
        except:
            continue
        print(syncTime)
        #
        #
        #
        index = 0
        x = []
        y=[]
        z=[]
        # #


        try:
            while True:


                if np.abs(int(data.iloc[index][0])-syncTime)<100:
                    print("here it is at ",int(data.iloc[index][0]))

                    for ii in range(-200,1000):
                        x.append(data.iloc[index+ii][2])
                        y.append(data.iloc[index+ii][3])
                        z.append(data.iloc[index+ii][4])


                    break

                index+=1
            x = np.array(x)

            dfx = pd.DataFrame({'acc_x':x})
            dfy = pd.DataFrame( {'acc_y': y})
            dfz = pd.DataFrame({'acc_z': z})
            #
            # plt.plot(dfx.time, dfx.acc_x)
            # plt.xticks(np.array([ii] for ii in range(0,1000)))
            # plt.show()

            # lag_plot(dfx)
            # plt.show()

            dfx.plot()
            dfy.plot()
            dfz.plot()
            plt.show()
        except Exception as e:
            print("There is a problem with this data:", e)
            # exit(-1)