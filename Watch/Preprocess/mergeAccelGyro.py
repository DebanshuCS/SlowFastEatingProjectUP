import os
import numpy as np
import pandas as pd
import Watch.Config as cfg
from datetime import datetime

#read sync file
print(cfg.BASE.replace('Participant','')+'sync3.csv')
sync = pd.read_csv(cfg.BASE.replace('Participant','')+'sync3.csv',header=1)
logs = pd.DataFrame(columns=['ts','Error','pid'])

outputFile = cfg.OUTPUT

check=True

for participants in cfg.Participants:

    if participants=='P15':
        check=False

    # if check:
    #     continue

    if not os.path.exists(outputFile+os.path.sep+participants):
        os.mkdir(outputFile+os.path.sep+participants)
        os.mkdir(outputFile + os.path.sep + participants+os.path.sep + 'Fast Eating')
        os.mkdir(outputFile + os.path.sep + participants+os.path.sep + 'Normal Eating')
        os.mkdir(outputFile + os.path.sep + participants+os.path.sep + 'Fast Eating'+ os.path.sep + 'watch')
        os.mkdir(outputFile + os.path.sep + participants+os.path.sep + 'Normal Eating'+ os.path.sep + 'watch')



    fastAccelFile = cfg.BASE + participants.replace('P','') + os.path.sep + 'Fast Eating' + os.path.sep + 'watch' + os.path.sep + 'accel.csv'
    fastGyroFile = cfg.BASE + participants.replace('P','') + os.path.sep + 'Fast Eating' + os.path.sep + 'watch' + os.path.sep + 'gyro.csv'

    slowAccelFile = cfg.BASE + participants.replace('P','') + os.path.sep + 'Normal Eating' + os.path.sep + 'watch' + os.path.sep + 'accel.csv'
    slowGyroFile = cfg.BASE + participants.replace('P','') + os.path.sep + 'Normal Eating' + os.path.sep + 'watch' + os.path.sep + 'gyro.csv'


    isPresent_fast = True
    isPresent_slow = True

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

    mergedFast = pd.DataFrame(columns=['ts','ax','ay','az','gx','gy','gz'])

    accelIndex =0
    gyroIndex = 0

    print((participants.replace('P','')),participants.replace('P',''),len(fastAccelData),len(fastGyroData),sync.loc[(sync['pid']==int(participants.replace('P',''))) &(sync['type']=='fast')]['watch'])

    for type_of_File in ['fast','normal']:

        toCheck = isPresent_fast if type_of_File=='fast' else isPresent_slow
        accelData = fastAccelData if type_of_File=='fast' else slowAccelData
        gyroData = fastGyroData if type_of_File=='fast' else slowGyroData
        path = (cfg.BASE + participants.replace('P','') + os.path.sep + 'Fast Eating' + os.path.sep + 'watch') if type_of_File=='fast' else cfg.BASE + participants.replace('P','') + os.path.sep + 'Normal Eating' + os.path.sep + 'watch'
        outpath = (outputFile + os.path.sep + participants+os.path.sep + 'Fast Eating'+ os.path.sep + 'watch') if type_of_File=='fast' else outputFile + os.path.sep + participants+os.path.sep + 'Normal Eating'+ os.path.sep + 'watch'
        print (path)
        merged = pd.DataFrame(columns=['ts', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'])
        accelIndex = 0
        gyroIndex = 0


        try:
            while True:
                if not toCheck:
                    break
                try:
                    #print(int(fastAccelData.iloc[accelIndex][0]),int(sync.loc[(sync['pid']==int(participants.replace('P',''))) &(sync['type']=='fast')]['watch']))
                    if (int(sync.loc[(sync['pid'] == int(participants.replace('P', ''))) & (sync['type'] == type_of_File)][
                                'watch']) - int(accelData.iloc[accelIndex][0])) > 10000:
                        accelIndex += 1
                        gyroIndex += 1
                        continue
                    else:
                        break
                except:
                    break

            while True:
                try:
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
                        gyroIndex += 1
                    else:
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
                        if not os.path.isfile(outpath + os.path.sep + 'accel-gyro3.csv'):
                            print('IF: Done with', accelIndex)
                            merged.to_csv(outpath + os.path.sep + 'accel-gyro3.csv',index=False)
                        else:  # else it exists so append without writing the header
                            print('Else:Done with', accelIndex)
                            merged.to_csv(outpath + os.path.sep + 'accel-gyro3.csv',mode='a', header=False, index=False)
                            merged = pd.DataFrame(columns=['ts', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'])
                        print(accelIndex,len(accelData.index),gyroIndex,len(gyroData.index))
                    except Exception as exc:
                        logs = logs.append(
                            {'ts': datetime.now(), 'Error': type_of_File+':writeDFError:' + str(exc.args), 'pid': participants},
                            ignore_index=True)



            merged.to_csv(outpath + os.path.sep + 'accel-gyro3.csv',mode='a', header=False, index=False)
            merged = pd.DataFrame(columns=['ts', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'])

            print('out of the loop')


        except Exception as ee:
            logs = logs.append({'ts': datetime.now(), 'Error': str(ee.args), 'pid': participants}, ignore_index=True)
            logs.to_csv(cfg.BASE.replace('Participant', '') + 'LOGS2.csv', mode='a', index=False)
            logs = pd.DataFrame(columns=['ts', 'Error', 'pid'])

        logs.to_csv(cfg.BASE.replace('Participant', '') + 'LOGS2.csv',mode='a',index=False)
        logs = pd.DataFrame(columns=['ts', 'Error','pid'])
        #

    # try:
    #     while True:
    #         if not isPresent_fast:
    #             break
    #         try:
    #             #print(int(fastAccelData.iloc[accelIndex][0]),int(sync.loc[(sync['pid']==int(participants.replace('P',''))) &(sync['type']=='fast')]['watch']))
    #             if (int(sync.loc[(sync['pid']==int(participants.replace('P',''))) &(sync['type']=='fast')]['watch'])-int(fastAccelData.iloc[accelIndex][0]))>10000:
    #                 accelIndex+=1
    #                 gyroIndex+=1
    #                 continue
    #             else:
    #                 break
    #         except:
    #             break
    #
    #
    #     #print('accelIndex is ',accelIndex,'gyroindex is ',gyroIndex)
    #     while True:
    #         try:
    #             if np.abs(fastAccelData.iloc[accelIndex][0]-fastGyroData.iloc[gyroIndex][0])<10:
    #                 mergedFast = mergedFast.append({'ts':fastAccelData.iloc[accelIndex][0],'ax':fastAccelData.iloc[accelIndex][2],'ay':fastAccelData.iloc[accelIndex][3],'az':fastAccelData.iloc[accelIndex][4],
    #                                                              'gx':fastGyroData.iloc[gyroIndex][2],'gy':fastGyroData.iloc[gyroIndex][3 ],'gz':fastGyroData.iloc[gyroIndex][4]}, ignore_index=True)
    #                 accelIndex+=1
    #                 gyroIndex+=1
    #             elif fastAccelData.iloc[accelIndex][0]>fastGyroData.iloc[gyroIndex][0]:
    #                 gyroIndex+=1
    #             else:
    #                 accelIndex+=1
    #         except Exception as exc:
    #             logs.append({'ts':datetime.now(),'Error':'Fast:createDFError:'+str(exc.args),'pid':participants},ignore_index=True)
    #
    #
    #         if accelIndex%1000==0:
    #             try:
    #                 if not os.path.isfile(cfg.BASE + participants.replace('P','') + os.path.sep + 'Fast Eating' + os.path.sep + 'watch' + os.path.sep + 'accel-gyro2.csv'):
    #                     print('IF: Done with', accelIndex)
    #                     mergedFast.to_csv(cfg.BASE + participants.replace('P','') + os.path.sep + 'Fast Eating' + os.path.sep + 'watch' + os.path.sep + 'accel-gyro2.csv',index=False)
    #                 else:  # else it exists so append without writing the header
    #                     print('Else:Done with', accelIndex)
    #                     mergedFast.to_csv(cfg.BASE + participants.replace('P','') + os.path.sep + 'Fast Eating' + os.path.sep + 'watch' + os.path.sep + 'accel-gyro2.csv', mode='a', header=False,index=False)
    #                     mergedFast= pd.DataFrame(columns=['ts','ax','ay','az','gx','gy','gz'])
    #             except Exception as exc:
    #                 logs.append({'ts': datetime.now(), 'Error': 'Fast:writeDFError:' + str(exc.args),'pid':participants},ignore_index=True)
    #
    #         if accelIndex == len(fastAccelData.index) or gyroIndex == len(fastGyroData.index):
    #             break
    #
    #     mergedFast.to_csv(cfg.BASE + participants.replace('P','') + os.path.sep + 'Fast Eating' + os.path.sep + 'watch' + os.path.sep + 'accel-gyro2.csv', mode='a', header=False,index=False)
    #     mergedFast = pd.DataFrame(columns=['ts','ax','ay','az','gx','gy','gz'])
    #
    #     print('out of the loop')
    # except Exception as ee:
    #     logs.append({'ts':datetime.now(),'Error':str(ee.args),'pid':participants},ignore_index=True)
    #     logs.to_csv(cfg.BASE.replace('Participant','')+'LOGS.csv',mode='a',index=False)
    #     logs=pd.DataFrame(columns=['ts','Error','pid'])
    #
    # logs.to_csv(cfg.BASE.replace('Participant', '') + 'LOGS.csv',mode='a',index=False)
    # logs = pd.DataFrame(columns=['ts', 'Error','pid'])
    #
    # mergedSlow = pd.DataFrame(columns=['ts', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'])
    #
    # accelIndex = 0
    # gyroIndex = 0
    #
    # print(print(participants.replace('P', '')), participants.replace('P', ''), len(fastAccelData), len(fastGyroData),
    #       sync.loc[(sync['pid'] == int(participants.replace('P', ''))) & (sync['type'] == 'normal')]['watch'])
    # try:
    #     while True:
    #         if not isPresent_slow:
    #             break
    #         try:
    #             # print(int(fastAccelData.iloc[accelIndex][0]),int(sync.loc[(sync['pid']==int(participants.replace('P',''))) &(sync['type']=='fast')]['watch']))
    #             if (int(sync.loc[(sync['pid'] == int(participants.replace('P', ''))) & (sync['type'] == 'normal')][
    #                         'watch']) - int(fastAccelData.iloc[accelIndex][0])) > 10000:
    #                 accelIndex += 1
    #                 gyroIndex += 1
    #                 continue
    #             else:
    #                 break
    #         except:
    #             break
    #
    #     # print('accelIndex is ',accelIndex,'gyroindex is ',gyroIndex)
    #     while True:
    #         try:
    #             if np.abs(fastAccelData.iloc[accelIndex][0] - fastGyroData.iloc[gyroIndex][0]) < 10:
    #                 mergedSlow = mergedSlow.append(
    #                     {'ts': fastAccelData.iloc[accelIndex][0],
    #                      'ax': fastAccelData.iloc[accelIndex][2],
    #                      'ay': fastAccelData.iloc[accelIndex][3],
    #                      'az': fastAccelData.iloc[accelIndex][4],
    #                      'gx': fastGyroData.iloc[gyroIndex][2],
    #                      'gy': fastGyroData.iloc[gyroIndex][3],
    #                      'gz': fastGyroData.iloc[gyroIndex][4]}, ignore_index=True)
    #                 accelIndex += 1
    #                 gyroIndex += 1
    #             elif fastAccelData.iloc[accelIndex][0] > fastGyroData.iloc[gyroIndex][0]:
    #                 gyroIndex += 1
    #             else:
    #                 accelIndex += 1
    #         except Exception as exc:
    #             logs.append({'ts': datetime.now(), 'Error': 'Slow:createDFError:' + str(exc.args), 'pid': participants},ignore_index=True)
    #
    #         if accelIndex % 1000 == 0:
    #             try:
    #                 if not os.path.isfile(cfg.BASE + participants.replace('P',
    #                                                                       '') + os.path.sep + 'Normal Eating' + os.path.sep + 'watch' + os.path.sep + 'accel-gyro2.csv'):
    #                     print('Normal IF: Done with', accelIndex)
    #                     mergedSlow.to_csv(cfg.BASE + participants.replace('P',
    #                                                                       '') + os.path.sep + 'Normal Eating' + os.path.sep + 'watch' + os.path.sep + 'accel-gyro2.csv',
    #                                       index=False)
    #                 else:  # else it exists so append without writing the header
    #                     print('Normal Else:Done with', accelIndex)
    #                     mergedSlow.to_csv(cfg.BASE + participants.replace('P',
    #                                                                       '') + os.path.sep + 'Normal Eating' + os.path.sep + 'watch' + os.path.sep + 'accel-gyro2.csv',
    #                                       mode='a', header=False, index=False)
    #                     mergedSlow = pd.DataFrame(columns=['ts', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'])
    #             except Exception as exc:
    #                 logs.append({'ts': datetime.now(), 'Error': 'Normal:writeDFError:' + str(exc.args), 'pid': participants},ignore_index=True)
    #
    #         if accelIndex == len(fastAccelData.index) or gyroIndex == len(fastGyroData.index):
    #             break
    #
    #     mergedSlow.to_csv(cfg.BASE + participants.replace('P',
    #                                                       '') + os.path.sep + 'Normal Eating' + os.path.sep + 'watch' + os.path.sep + 'accel-gyro2.csv', mode='a', header=False,index=False)
    #     mergedSlow = pd.DataFrame(columns=['ts', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'])
    #     print('out of the loop')
    # except Exception as ee:
    #     logs.append({'ts': datetime.now(), 'Error': 'Normal:'+str(ee.args), 'pid': participants},ignore_index=True)
    #     logs.to_csv(cfg.BASE.replace('Participant', '') + 'LOGS.csv',mode='a',index=False)
    #     logs = pd.DataFrame(columns=['ts', 'Error', 'pid'])
    #
    # logs.to_csv(cfg.BASE.replace('Participant', '') + 'LOGS.csv',mode='a',index=False)
    # logs = pd.DataFrame(columns=['ts', 'Error', 'pid'])


