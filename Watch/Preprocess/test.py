import pandas as pd
import os

import Watch.Config as cfg


df = pd.DataFrame({'c1': [10, 11, 12], 'c2': [100, 110, 120]})
df4 = pd.DataFrame(columns=['c1','c2','c3'])

ddd = df.iloc[1]
ddd['c3']=111111
df4 = df4.append(ddd)
df2 = df.append({'c1':5,'c3':1},ignore_index=True)
df2=df2.drop(['c2'], axis=1)
print(df2)
print(df4)

labels = pd.read_csv(cfg.BASE + '1' + os.path.sep + 'Fast Eating'+ os.path.sep +'labels_mouthful_1s.csv')

for ii in range(0,100):
    print(labels.iloc[ii][0])
