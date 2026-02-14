import csv
import SETTINGS
import numpy as np
import sys

def mergeWatchData(accelfile, gyrofile,startTime = 1565718629812):
    start = startTime
    lastOne=startTime

    accelIndex = 0
    gyroIndex = 0


    merged = []

    while accelIndex<=len(accelfile)-10 or gyroIndex<=len(gyrofile)-10:
        accelTime = int(accelfile[accelIndex][0])
        gyroTime = int(gyrofile[gyroIndex][0])

        if start>accelTime:
            accelIndex+=1
            gyroIndex+=1
            continue

        if accelTime-gyroTime<10 and accelTime-gyroTime>0:
            #print(accelTime,gyroTime,accelfile[accelIndex])
            merged.append([accelTime,accelfile[accelIndex][2:],gyrofile[gyroIndex][2:]])
            accelIndex+=1
            gyroIndex+=1
        else:
            if accelTime>gyroTime:
                gyroIndex+=1
            else:
                accelIndex+=1

        # print(int(accelfile[accelIndex][0])-lastOne)
        # lastOne=int(accelfile[accelIndex][0])
        # accelIndex += 1
        # gyroIndex += 1

    return merged

def preprocess(mergedData):
    preprocessed = mergedData
    print(preprocessed[0])

    return preprocessed


if __name__ == '__main__':
    print('Reading accel and gyro files')
    with open(SETTINGS.BASE_FOLDER+'/Participant10/Fast Eating/watch/accel.csv', 'r') as f:
        accelfile = list(csv.reader(f))

    with open(SETTINGS.BASE_FOLDER+'/Participant10/Fast Eating/watch/gyro.csv', 'r') as f:
        gyrofile = list(csv.reader(f))

    print(accelfile[0],accelfile[len(accelfile)-1])

    mergedData = mergeWatchData(accelfile,gyrofile)
    preprocessed = preprocess(mergedData)