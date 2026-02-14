import os
import shutil
import Watch.Config as cfg

for participants in cfg.Participants:
    pathOri = cfg.BASE + participants.replace('P','') + os.path.sep + 'Normal Eating' + os.path.sep + 'labels_chewnumber_1s.csv'
    pathDest = '/home/sougata/.FastSlow/DataProcessing/'+participants+'_slow'+ os.path.sep
    shutil.copy(pathOri, pathDest)

    pathOri = cfg.BASE + participants.replace('P','') + os.path.sep + 'Fast Eating' + os.path.sep + 'labels_chewnumber_1s.csv'
    pathDest = '/home/sougata/.FastSlow/DataProcessing/'+participants+'_fast'+ os.path.sep
    shutil.copy(pathOri, pathDest)

