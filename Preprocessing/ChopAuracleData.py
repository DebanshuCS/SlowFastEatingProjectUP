import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go


import SETTINGS as settings


syncInfo = pd.read_csv(settings.SYNC_FILE,header=1)
print(syncInfo)

for index, row in syncInfo.iterrows():
    print(row[0],row[1])
    if row[3] is np.nan or 'X' in row[3]:
        print('Dont have info about auracle',row[0],row[1])
        continue
    else:
        if int(row[5]) is np.nan:
            print('Dont have info about time diff', row[0], row[1])
            continue

        dir = os.path.join(settings.BASE_FOLDER,'Participant'+str(row[0]),'Fast Eating' if row[1]=='fast' else 'Normal Eating','auracle')
        files = os.listdir(dir)
        fv = np.vectorize(lambda x: (x - 2048) / 2048)
        y = fv(np.fromfile(open(os.path.join(dir,files[0]),mode='rb'), dtype=np.uint16))
        x = []
        i = 0
        for row2 in range(len(y)):
            x.append(i / 500)
            i = i + 1

        x2 = range(len(y))
        #print("Duration:", len(y) / 500, "seconds")
        #print('len:', len(y))
        # print(y)

        #    np.savetxt("res.txt", y, fmt='%d')

        avgy = []
        ctr = 0
        for ii in range(1, len(y)):
            if ctr<int(row[3]):#-int(float(row[5]*settings.freq/1000.0)):
                ctr+=1
                continue
            avgy.append(y[ii])

        data = pd.DataFrame(avgy)

        path = os.path.join(settings.BASE_FOLDER,'Participant'+str(row[0]),'Fast Eating' if row[1]=='fast' else 'Normal Eating','data3.csv')
        data.to_csv(path,index=False)

        break
