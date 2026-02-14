import os
import Watch.Config as cfg
import pandas as pd

if __name__ == '__main__':
    syncFile = pd.read_csv(cfg.BASE.replace('Participant', '') + 'sync3.csv',header = 0)

    for participants in cfg.Participants:

        normalLabel = cfg.BASE + participants.replace('P','') + os.path.sep + 'Normal Eating'+ os.path.sep +'labels_mouthful_1s.csv'
        fastLabel = cfg.BASE + participants.replace('P','') + os.path.sep + 'Fast Eating'+ os.path.sep +'labels_mouthful_1s.csv'



        syncFast = syncFile.loc[(syncFile['pid'] == int(participants.replace('P', ''))) & (syncFile['type'] == 'fast')]['watch']
        syncNormal = syncFile.loc[(syncFile['pid'] == int(participants.replace('P', ''))) & (syncFile['type'] == 'normal')]['watch']

        try:
            print syncFast,syncNormal

            print(normalLabel,int(syncFast),'\n',int(syncNormal))

            for fileType in ['Fast','Slow']:
                print(fileType)
                # op = cfg.OUTPUT+'watch_Features'+os.path.sep+'250ms_'
                # op+= participants+'_fast.csv' if fileType=='Fast' else participants+'_slow.csv'
                op = cfg.OUTPUT + participants
                print "gggg"
                op = (
                            op + os.path.sep + 'Normal Eating' + os.path.sep + 'watch' + os.path.sep) if fileType == 'Slow' else (
                            op + os.path.sep + 'Fast Eating' + os.path.sep + 'watch' + os.path.sep)
                op=op + '250ms_' + participants + '_' + fileType.lower() + '.csv'
                print "gggg"

                labels = pd.read_csv(fastLabel) if fileType == 'Fast' else pd.read_csv(normalLabel)

                sync = int(syncFast) if fileType=='Fast' else int(syncNormal)

                file = pd.read_csv(op)

                withLabel = pd.DataFrame(columns=['ts','mean_ax','mean_ay','mean_az','mean_gx','mean_gy','mean_gz','mag_a','mag_g','var_ax','var_ay','var_az','var_gx','var_gy','var_gz','corr_axy','corr_ayz''corr_azx','corr_gxy','corr_gyz','corr_gzx','zcr_ax','zcr_ay','zcr_az','zcr_gx','zcr_gy','zcr_gz','skew_ax','skew_ay','skew_az','skew_gx','skew_gy','skew_gz','kur_ax','kur_ay','kur_az','kur_gx','kur_gy','kur_gz'])
                theLabel =pd.DataFrame(columns=['label'])
                ctr=0
                for index, row in file.iterrows():
                    #print(row['ts'],sync)
                    if row['ts']<sync:
                        continue



                    index =  int(row['ts']/1000 - sync/1000)#(row['ts'] - sync)/1000

                    #print(index,len(labels.index))
                    if int(index)+2>int(len(labels.index)):
                        print('breaking')
                        break

                    else:
                        #row['label']= labels.iloc[index][0]
                        theLabel=theLabel.append({'label':labels.iloc[index][0]},ignore_index=True)
                        withLabel=withLabel.append(row)

                    if index%10==0:
                        print(index,len(withLabel.index))

                print('writing')
                print(withLabel)
                withLabel = withLabel.drop(['ts'], axis=1)
                print(withLabel)
                withLabel.to_csv(cfg.OUTPUT+'watch_Features/'+str(participants)+'_'+str(fileType)+'_data250.csv',index=False)
                theLabel.to_csv(cfg.OUTPUT+'watch_Features/'+str(participants)+'_'+str(fileType)+'_label250.csv',index=False)
                print('wrote')

        except Exception as ee:
            print(ee)
            continue