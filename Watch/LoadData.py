import os
import pandas as pd
from Watch.DataSet import Dataset
import Watch.Config as cfg

def loaddata():
    return

def loadDataFastSlow(participants=cfg.Participants):
    FastSlow = Dataset()
    print(participants)

    for participant in participants:
        print(participant)
        fastFile = cfg.BASE+participant.replace('P','')+os.path.sep+'Fast Eating'+os.path.sep+'watch'+os.path.sep+'accel-gyro3.csv'

        fastLabel = cfg.BASE+participant.replace('P','')+os.path.sep+'Fast Eating'+os.path.sep+'labels_mouthful_1s.csv'
        slowFile = cfg.BASE+participant.replace('P','')+os.path.sep+'Normal Eating'+os.path.sep+'watch'+os.path.sep+'accel-gyro3.csv'
        slowLabel = cfg.BASE+participant.replace('P','')+os.path.sep+'Normal Eating'+os.path.sep+'labels_mouthful_1s.csv'

        if os.path.isfile(fastFile):
            data = pd.read_csv(fastFile)
        else:
            print('prepareFoldData:fileDoesNotExist, ' + fastFile + ' does not exist in the file system.')


        if os.path.isfile(fastLabel):
            labels = pd.read_csv(fastLabel, names=['Label']).astype(int)
        else:
            print('prepareFoldData:fileDoesNotExist, ' + fastLabel + ' does not exist in the file system.')


        FastSlow.set_participant_raw_data('fast', data)
        FastSlow.set_participant_raw_labels('fast', labels)

        if os.path.isfile(slowFile):
            print(slowFile)
            data = pd.read_csv(slowFile)
            print(data)
        else:
            print('prepareFoldData:fileDoesNotExist, ' + slowFile + ' does not exist in the file system.')


        if os.path.isfile(slowLabel):

            labels = pd.read_csv(slowLabel, names=['Label']).astype(int)
            print(labels)
        else:
            print('prepareFoldData:fileDoesNotExist, ' + slowLabel + ' does not exist in the file system.')


        FastSlow.set_participant_raw_data('slow', data)
        FastSlow.set_participant_raw_labels('slow', labels)





    print(FastSlow.raw)
    return FastSlow



if __name__ == '__main__':
    loadDataFastSlow(['P1'])

