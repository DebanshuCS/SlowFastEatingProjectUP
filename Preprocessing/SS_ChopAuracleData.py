import os
import SETTINGS as cfg
import Preprocessing.script_for_preprocess.transfer_and_plot2 as tx
import pandas as pd
import shutil

# This sync file is expected and it has the following columns auracle -- the start of Auracle data, auracleEnd -- the end of Auracl data (second 3 taps), AuracleDuration -- the duration in seconds of auracle data
csvFile = pd.read_csv('../sync4.csv')

for index, row in csvFile.iterrows():
    try:
        path = cfg.BASE_FOLDER+'/Participant'+str(row['pid'])+'/'+('Normal Eating/' if row['type']=='normal' else 'Fast Eating/')+'auracle/SAMPLE0.BIN'
        print(path,os.path.isfile(path))
        x, y, x0, y0 = tx.transfer(path, start=int(row['auracle']), end=int(row['auracleEnd']), truelen=int(row['AuracleDuration']))
        #print(x,y,x0,y0)
        tx.write(path,x,y,y0)
        shutil.copy(path+'_Dir_500/data.csv', cfg.BASE_FOLDER+'/DataProcessing/P'+str(row['pid'])+'_'+('slow/' if row['type']=='normal' else 'fast/'))


    except Exception as exc:
        print(exc)
        continue
#x, y, x0, y0 = tx.transfer('/home/sougata/.FastSlow/Participant1', start=start, end=end, truelen=truelen)



