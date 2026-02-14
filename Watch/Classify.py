import os, sys
import numpy as np
import pandas as pd
import Watch.Config as cfg
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt


for participant in cfg.Participants:


    print('Participant id: ',participant)
    testFile = cfg.OUTPUT+'watch_Features/'+str(participant)+'_Fast_data250.csv'
    if not os.path.isfile(testFile):
        continue


    #load the test data -- remember there are 2 files
    testData = pd.read_csv(testFile)
    testFile = cfg.OUTPUT + 'watch_Features/' + str(participant) + '_Slow_data250.csv'
    testData=testData.append(pd.read_csv(testFile),ignore_index=True)
    testData = testData.drop(['corr_ayzcorr_azx'],axis=1)


    #load test labels
    testFile = cfg.OUTPUT + 'watch_Features/' + str(participant) + '_Fast_label250.csv'
    testLabel = pd.read_csv(testFile)
    testFile = cfg.OUTPUT + 'watch_Features/' + str(participant) + '_Slow_label250.csv'
    testLabel=testLabel.append(pd.read_csv(testFile),ignore_index=True)


    trainData = pd.DataFrame(columns=['mean_ax','mean_ay','mean_az','mean_gx','mean_gy','mean_gz','mag_a','mag_g','var_ax','var_ay','var_az','var_gx','var_gy','var_gz','corr_axy','corr_ayz','corr_azx','corr_gxy','corr_gyz','corr_gzx','zcr_ax','zcr_ay','zcr_az','zcr_gx','zcr_gy','zcr_gz','skew_ax','skew_ay','skew_az','skew_gx','skew_gy','skew_gz','kur_ax','kur_ay','kur_az','kur_gx','kur_gy','kur_gz'])
    trainLabels = pd.DataFrame(columns=['label'])

    #now lets go over all the others to load train data
    for participantTrainer in cfg.Participants:
        if participantTrainer==participant:
            continue
        print('adding ppt',participantTrainer)

        trainFile = cfg.OUTPUT+'watch_Features/'+str(participant)+'_Fast_data250.csv'
        if not os.path.isfile(trainFile):
            continue

        trainData=trainData.append(pd.read_csv(trainFile),ignore_index=True)
        trainFile = cfg.OUTPUT + 'watch_Features/' + str(participant) + '_Slow_data250.csv'
        trainData=trainData.append(pd.read_csv(trainFile),ignore_index=True)
        trainData=trainData.drop(['corr_ayzcorr_azx'],axis=1)

        trainFile = cfg.OUTPUT+'watch_Features/'+str(participant)+'_Fast_label250.csv'
        trainLabels=trainLabels.append(pd.read_csv(trainFile),ignore_index=True)
        trainFile = cfg.OUTPUT+'watch_Features/'+str(participant)+'_Slow_label250.csv'
        trainLabels=trainLabels.append(pd.read_csv(trainFile),ignore_index=True)


    #ok now we have out train data/train labels/testdata and test labels
    print('Training Features Shape:', trainData.shape)
    print('Training Labels Shape:', trainLabels.shape)
    print('Testing Features Shape:', testData.shape)
    print('Testing Labels Shape:', testLabel.shape)

    trainData = trainData.fillna(0)
    testData = testData.fillna(0)





    trainLabels=trainLabels.astype('int')

    classifier = RandomForestClassifier(max_depth=10, random_state=0)
    classifier.fit(trainData.to_numpy(),trainLabels.to_numpy().ravel())

    predictions = classifier.predict(testData.to_numpy())
    print(predictions.sum())
    pd.DataFrame(predictions,columns=['labels']).to_csv(cfg.OUTPUT+'watch_Features/'+ str(participant) +'_prediction_rf250.csv')
    print('wrote predictions')
    # errors = abs(predictions) - abs(testLabel)
    # print('Mean Absolute Error:', errors)

    # t = np.arange(0,len(predictions),1)
    # plt.plot(t,predictions,'r--',t,testLabel,'b--')
    # plt.show()
    # plt.savefig(cfg.OUTPUT + 'watch_Features/' + str(participant) + '_fig250.png')







