import os
import shutil
import pandas as pd

DIR = 'H:'+os.path.sep+'Shared drives'+os.path.sep+'CTBH-DALI'+os.path.sep+'Data'+os.path.sep
ctr=0

data = pd.DataFrame(columns=['file','type','allLabels','onlyOne']) #the four columns are -- the participant details, the type of label, number of non zero labels, number of only 1 labels
for path, subdirs, files in os.walk(DIR): #walking through the entire labeling directory
    for name in files:
        fname = os.path.join(path, name)
        if not 'video' in fname:
            #print(fname,)


            fnameShort = fname.replace(DIR,'')
            fnameShortSplit = fnameShort.strip().split('\\')

            print(fnameShort)
            #continue


            if 'EST2019' in fnameShort:
                continue

            if 'Participant13\\Normal Eating\\watch\\WearSense\\SatJan03195231EST1970\\accel.csv' in fnameShort:
                ctr=1
            if ctr==1:
                #fnameShort=fnameShort.replace(os.path.sep,'/')
                #command = 'pscp -r "'+fname+'" "sougata@129.105.6.202:/home/sougata/FastSlow/'+fnameShort+'"'
                #command = ''
                #print(command)
                #os.system('cmd /c "'+command+'"')
                if fnameShort.endswith('gsheet'):
                    continue

                try:
                    print('File:',fname,'\ndest','S:\\Github\\SlowFastEatingProject\\Participant\\' + fnameShort)
                    shutil.copyfile(fname, 'S:\\Github\\SlowFastEatingProject\\Participant\\' + fnameShort)
                except IOError as io_err:
                    print('Working on','S:\\Github\\SlowFastEatingProject\\Participant\\'+fnameShort)
                    os.makedirs(os.path.dirname('S:\\Github\\SlowFastEatingProject\\Participant\\'+fnameShort))
                    shutil.copyfile(fname, 'S:\\Github\\SlowFastEatingProject\\Participant\\' + fnameShort)



                #exit(0)
            #ctr+=1
            # if ctr==10:
            #     exit(0)
