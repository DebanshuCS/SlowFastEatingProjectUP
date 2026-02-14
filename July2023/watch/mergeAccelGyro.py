import os
import numpy as np
import pandas as pd
import Config as cfg
from datetime import datetime

#read sync file
print(cfg.BASE.replace('Participant','')+'sync3.csv')
sync = pd.read_csv(cfg.BASE.replace('Participant','')+'sync3.csv',header=0)
logs = pd.DataFrame(columns=['ts','Error','pid'])

outputFile = cfg.OUTPUT

for participants in cfg.Participants:

    # if participants !='P3':
    #     continue

    #creating the output folder in format /Pxx/Fast Eating/watch/ and /Pxx/Normal Eating/watch/
    if not os.path.exists(outputFile+os.path.sep+participants):
        os.mkdir(outputFile+os.path.sep+participants)
        os.mkdir(outputFile + os.path.sep + participants+os.path.sep + 'Fast Eating')
        os.mkdir(outputFile + os.path.sep + participants+os.path.sep + 'Normal Eating')
        os.mkdir(outputFile + os.path.sep + participants+os.path.sep + 'Fast Eating'+ os.path.sep + 'watch')
        os.mkdir(outputFile + os.path.sep + participants+os.path.sep + 'Normal Eating'+ os.path.sep + 'watch')


    #getting the accel and gyro files
    fastAccelFile = cfg.BASE + participants.replace('P','') + os.path.sep + 'Fast Eating' + os.path.sep + 'watch' + os.path.sep + 'accel.csv'
    fastGyroFile = cfg.BASE + participants.replace('P','') + os.path.sep + 'Fast Eating' + os.path.sep + 'watch' + os.path.sep + 'gyro.csv'

    slowAccelFile = cfg.BASE + participants.replace('P','') + os.path.sep + 'Normal Eating' + os.path.sep + 'watch' + os.path.sep + 'accel.csv'
    slowGyroFile = cfg.BASE + participants.replace('P','') + os.path.sep + 'Normal Eating' + os.path.sep + 'watch' + os.path.sep + 'gyro.csv'


    isPresent_fast = True
    isPresent_slow = True


    #checking if the files are present
    if not os.path.isfile(fastAccelFile):
        isPresent_fast=False
    else:
        fastAccelData = pd.read_csv(fastAccelFile)
        fastGyroData = pd.read_csv(fastGyroFile)

    if not os.path.isfile(slowAccelFile):
        isPresent_slow=False
    else:
        slowAccelData = pd.read_csv(slowAccelFile)
        slowGyroData = pd.read_csv(slowGyroFile)

    #all IMU data is in

    #now we will merge the fast eating files
    mergedFast = pd.DataFrame(columns=['ts','ax','ay','az','gx','gy','gz'])

    accelIndex =0
    gyroIndex = 0




    for type_of_File in ['fast','normal']:

        # if type_of_File is 'normal':
        #     continue


        if type_of_File is 'fast':
            if not isPresent_fast:
                continue
        else:
            if not isPresent_slow:
                continue



        toCheck = isPresent_fast if type_of_File=='fast' else isPresent_slow
        accelData = fastAccelData if type_of_File=='fast' else slowAccelData
        gyroData = fastGyroData if type_of_File=='fast' else slowGyroData
        path = (cfg.BASE + participants.replace('P','') + os.path.sep + 'Fast Eating' + os.path.sep + 'watch') if type_of_File=='fast' else cfg.BASE + participants.replace('P','') + os.path.sep + 'Normal Eating' + os.path.sep + 'watch'
        outpath = (outputFile + os.path.sep + participants+os.path.sep + 'Fast Eating'+ os.path.sep + 'watch') if type_of_File=='fast' else outputFile + os.path.sep + participants+os.path.sep + 'Normal Eating'+ os.path.sep + 'watch'
        print (path)
        merged = pd.DataFrame(columns=['ts', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'])
        accelIndex = 0
        gyroIndex = 0

        lastaccelIndex = 0

        try:
            while True:
                if not toCheck:
                    break
                try:
                    # print((participants.replace('P', '')), participants.replace('P', ''), len(fastAccelData),
                    #       len(fastGyroData),
                    #       sync.loc[(sync['pid'] == int(participants.replace('P', ''))) & (sync['type'] == 'fast')][
                    #           'watch'])
                    #print(int(fastAccelData.iloc[accelIndex][0]),int(sync.loc[(sync['pid']==int(participants.replace('P',''))) &(sync['type']=='fast')]['watch']))
                    if (int(sync.loc[(sync['pid'] == int(participants.replace('P', ''))) & (sync['type'] == type_of_File)][
                                'watch']) - int(accelData.iloc[accelIndex][0])) > 10000:
                        accelIndex += 1
                        gyroIndex += 1
                        continue
                    else:

                        lastaccelIndex=accelIndex
                        print lastaccelIndex, "lastAccelIndex"
                        break
                except Exception as excc:
                    print ("error",excc,accelData.iloc[accelIndex-1])
                    break

            while True:
                try:
                    # if accelIndex<1200:
                    #     print (lastaccelIndex,accelIndex,merged)
                    #     #break


                    if accelIndex>=len(accelData.index) or gyroIndex>=len(gyroData.index):
                        break



                    if np.abs(int(accelData.iloc[accelIndex][0]) - int(gyroData.iloc[gyroIndex][0])) < 10:
                        merged = merged.append(
                            {'ts': accelData.iloc[accelIndex][0], 'ax': accelData.iloc[accelIndex][2],
                             'ay': accelData.iloc[accelIndex][3], 'az': accelData.iloc[accelIndex][4],
                             'gx': gyroData.iloc[gyroIndex][2], 'gy': gyroData.iloc[gyroIndex][3],
                             'gz': gyroData.iloc[gyroIndex][4]}, ignore_index=True)
                        accelIndex += 1
                        gyroIndex += 1
                    elif accelData.iloc[accelIndex][0] >= gyroData.iloc[gyroIndex][0]:
                        print ("did not find accel for gyrotime= ",gyroData.iloc[gyroIndex][0], ". Accel time is ",accelData.iloc[accelIndex][0])
                        gyroIndex += 1
                    else:
                        print ("did not find gyro for acceltime= ", accelData.iloc[accelIndex][0], ". Gyro time is ",
                               gyroData.iloc[gyroIndex][0])
                        accelIndex += 1

                except Exception as exc:
                    logs = logs.append(
                        {'ts': datetime.now(), 'Error': type_of_File+':createDFError:' + str(exc.args), 'pid': participants},
                        ignore_index=True)
                    accelIndex += 1
                    gyroIndex += 1
                    print('here we are',str(exc))

                if accelIndex % 1000 == 0:
                    try:
                        if not os.path.isfile(outpath + os.path.sep + 'accel-gyro4.csv'):
                            print('IF: Done with', accelIndex)
                            merged.to_csv(outpath + os.path.sep + 'accel-gyro4.csv',index=False)
                            merged = pd.DataFrame(columns=['ts', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'])
                        else:  # else it exists so append without writing the header
                            print('Else:Done with', accelIndex)
                            merged.to_csv(outpath + os.path.sep + 'accel-gyro4.csv',mode='a', header=False, index=False)
                            merged = pd.DataFrame(columns=['ts', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'])
                        print(accelIndex,len(accelData.index),gyroIndex,len(gyroData.index))
                    except Exception as exc:
                        logs = logs.append(
                            {'ts': datetime.now(), 'Error': type_of_File+':writeDFError:' + str(exc.args), 'pid': participants},
                            ignore_index=True)

                lastaccelIndex=accelIndex

            merged.to_csv(outpath + os.path.sep + 'accel-gyro4.csv',mode='a', header=False, index=False)
            merged = pd.DataFrame(columns=['ts', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'])

            print('out of the loop')


        except Exception as ee:
            logs = logs.append({'ts': datetime.now(), 'Error': str(ee.args), 'pid': participants}, ignore_index=True)
            logs.to_csv(cfg.BASE.replace('Participant', '') + 'LOGS2.csv', mode='a', index=False)
            logs = pd.DataFrame(columns=['ts', 'Error', 'pid'])

        logs.to_csv(cfg.BASE.replace('Participant', '') + 'LOGS2.csv',mode='a',index=False)
        logs = pd.DataFrame(columns=['ts', 'Error','pid'])
