import numpy as np
import pandas as pd
from scipy import stats
import Watch.Config as cfg


def GetFeatures(pid,rawData):
    featureSet = pd.DataFrame(columns=['ts','mean_ax','mean_ay','mean_az','mean_gx','mean_gy','mean_gz','mag_a','mag_g','var_ax','var_ay','var_az','var_gx','var_gy','var_gz','corr_axy','corr_ayz','corr_azx','corr_gxy','corr_gyz','corr_gzx','zcr_ax','zcr_ay','zcr_az','zcr_gx','zcr_gy','zcr_gz','skew_ax','skew_ay','skew_az','skew_gx','skew_gy','skew_gz','kur_ax','kur_ay','kur_az','kur_gx','kur_gy','kur_gz'])
    print(rawData)
    #segment
    for ii in range(0,len(rawData),int(cfg.SegmentLength*cfg.Overlap)):
        try:
            segment = rawData[ii:ii+cfg.SegmentLength]
            features = {}
            features['ts'] = segment.iloc[0][0]
            features['mean_ax'] = np.mean(segment['ax'])
            features['mean_ay'] = np.mean(segment['ay'])
            features['mean_az'] = np.mean(segment['az'])
            features['mean_gx'] = np.mean(segment['gx'])
            features['mean_gy'] = np.mean(segment['gy'])
            features['mean_gz'] = np.mean(segment['gz'])

            features['mag_a'] = np.sqrt(features['mean_ax']**2+features['mean_ay']**2+features['mean_az']**2)
            features['mag_g'] = np.sqrt(features['mean_gx']**2+features['mean_gy']**2+features['mean_gz']**2)

            features['var_ax'] = np.var(segment['ax'])
            features['var_ay'] = np.var(segment['ay'])
            features['var_az'] = np.var(segment['az'])
            features['var_gx'] = np.var(segment['gx'])
            features['var_gy'] = np.var(segment['gy'])
            features['var_gz'] = np.var(segment['gz'])

            features['corr_axy'] = np.corrcoef(segment['ax'],segment['ay'])[0][1]
            features['corr_ayz'] = np.corrcoef(segment['ay'],segment['az'])[0][1]
            features['corr_azx'] = np.corrcoef(segment['az'],segment['ax'])[0][1]
            features['corr_gxy'] = np.corrcoef(segment['gx'],segment['gy'])[0][1]
            features['corr_gyz'] = np.corrcoef(segment['gy'],segment['gz'])[0][1]
            features['corr_gzx'] = np.corrcoef(segment['gz'],segment['gx'])[0][1]

            features['zcr_ax'] = (np.diff(np.sign(segment['ax'])) != 0).sum()
            features['zcr_ay'] = (np.diff(np.sign(segment['ay'])) != 0).sum()
            features['zcr_az'] = (np.diff(np.sign(segment['az'])) != 0).sum()
            features['zcr_gx'] = (np.diff(np.sign(segment['gx'])) != 0).sum()
            features['zcr_gy'] = (np.diff(np.sign(segment['gy'])) != 0).sum()
            features['zcr_gz'] = (np.diff(np.sign(segment['gz'])) != 0).sum()



            features['skew_ax'] = stats.skew(segment['ax'],axis=0)
            features['skew_ay'] = stats.skew(segment['ay'],axis=0)
            features['skew_az'] = stats.skew(segment['az'],axis=0)
            features['skew_gx'] = stats.skew(segment['gx'],axis=0)
            features['skew_gy'] = stats.skew(segment['gy'],axis=0)
            features['skew_gz'] = stats.skew(segment['gz'],axis=0)

            features['kur_ax'] = stats.kurtosis(segment['ax'],axis=0)
            features['kur_ay'] = stats.kurtosis(segment['ay'],axis=0)
            features['kur_az'] = stats.kurtosis(segment['az'],axis=0)
            features['kur_gx'] = stats.kurtosis(segment['gx'],axis=0)
            features['kur_gy'] = stats.kurtosis(segment['gy'],axis=0)
            features['kur_gz'] = stats.kurtosis(segment['gz'],axis=0)


            #print(features)
            if ii%1000==0:
                print(ii,'out of',len(rawData))
            featureSet = featureSet.append(features,ignore_index=True)
        except:
            continue


    return featureSet


if __name__=='__main__':
    featureSet = GetFeatures(1,pd.DataFrame(np.random.randint(0,100,size=(13, 7)), columns=['ts','ax','ay','az','gx','gy','gz']))
    print(featureSet)



