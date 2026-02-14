from Watch.LoadData import *
from Watch.GetFeatures import  *
import Watch.Config as cfg
import pandas as pd



for participants in cfg.Participants:
    try:
        dataset = loadDataFastSlow([participants])
        meal_type = dataset.get_participants()

        for pp in meal_type:
            #print('--->',pp,dataset)
            data = dataset.get_participant_raw_data(pp)
            featureSet = GetFeatures(pp,data)
            filename = cfg.OUTPUT+participants
            filename=(filename+os.path.sep + 'Normal Eating'+ os.path.sep + 'watch'+os.path.sep) if pp=='slow' else (filename+os.path.sep + 'Fast Eating'+ os.path.sep + 'watch'+os.path.sep)
            print filename
            featureSet.to_csv(filename+'250ms_'+participants+'_'+pp+'.csv',index=False)
            #
            print('wrote',filename+''+participants+'_'+pp+'.csv')
        #
    except:
        continue

