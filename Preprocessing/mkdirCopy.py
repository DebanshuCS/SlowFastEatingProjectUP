import os
import SETTINGS as settings
from shutil import copyfile

PATH = os.path.join(settings.BASE_FOLDER,'DataProcessing')

for ii in range(1,17):
    for jj in ['slow','fast']:
        os.mkdir(os.path.join(PATH,'P'+str(ii)+jj))

        dir = os.path.join(settings.BASE_FOLDER, 'Participant' + str(ii),
                     'Fast Eating' if jj == 'fast' else 'Normal Eating', 'data.csv')
        try:
            copyfile(dir,os.path.join(PATH,'P'+str(ii)+jj,'data.csv'))
        except:
            continue