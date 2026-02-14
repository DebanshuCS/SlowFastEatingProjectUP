import os
import sys
import configparser
import itertools
import operator
import csv
import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt
import librosa.display
import seaborn as sns
import scipy
import sklearn
from tsfresh.feature_extraction.feature_calculators import set_property

from combine import combine
from convert import convert, sw_convert
from highpass import highpass
from two_stage_crossval_whiteKitten import two_stage_crossval

from tqdm import tqdm
from tsfresh import extract_features
from tsfresh.feature_extraction import feature_calculators
from tsfresh import select_features
from sklearn.preprocessing import normalize
from sklearn import preprocessing
from balance_generator import balance_data_generate
from rfe_selector import rfe_select, balance_select
from sklearn.ensemble import RandomForestClassifier
from numpy import float64

def extract_librosa_features(timeseries,person_len,windowsize = 1500):
    features_mfccs = extract_mfcc(timeseries,person_len,windowsize=windowsize)
    features_mfccs.reset_index(inplace=True, drop=True)
    setting = {
        "acoustical": None
    }
    features = extract_features(timeseries, column_id='id', column_sort='time',default_fc_parameters=setting)

    features = pd.concat((features_mfccs, features), axis=1)
    return features

def extract_mfcc(timeseries,person_len,windowsize = 1500):
    split_index = []
    sum = 0
    for i in person_len:
        sum += windowsize * i
        split_index.append(sum)
    split_index.pop()
    one_person_ts = np.split(timeseries, split_index, axis=0)
    #print(one_person_ts)
    df = pd.DataFrame()
    for id,ts in enumerate(one_person_ts):
        if person_len[id] == 0 :
            print('************ the timeseries length of that person for one type food is 0 **************')
            continue
        tsvalues = ts['contact'].values
        if len(tsvalues)==0:
            print(ts)
        print(person_len[id],len(tsvalues))
        S = librosa.feature.melspectrogram(y=tsvalues, sr=500, n_mels=40, fmax=250, n_fft=48, hop_length=12)
        mfccs = librosa.feature.mfcc(S=librosa.power_to_db(S), n_mfcc=13)
        mean = np.nanmean(mfccs, axis=1)
        std = np.nanstd(mfccs, axis=1)

        setting = {
            "mfccs": [{"mean":mean, "std":std}]
        }
        features = extract_features(ts, column_id='id', column_sort='time', default_fc_parameters=setting)
        df = pd.concat((df, features), axis=0)


    return df

def librosa_features(y,sr):
    # Seperation of Harmonic and Percussive Signals
    y_harmonic, y_percussive = librosa.effects.hpss(y)
    # plt.figure(figsize=(15, 5))
    # librosa.display.waveplot(y_harmonic, sr=sr, alpha=0.25)
    # librosa.display.waveplot(y_percussive, sr=sr, color='r', alpha=0.5)
    # plt.title('Harmonic + Percussive')

    # Beat Extraction                                   *** can't find any beat
    # tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    # print('Detected Tempo: ' + str(tempo) + ' beats/min')
    # beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    # beat_time_diff = np.ediff1d(beat_times)
    # beat_nums = np.arange(1, np.size(beat_times))
    # fig, ax = plt.subplots()
    # fig.set_size_inches(15, 5)
    # ax.set_ylabel("Time difference (s)")
    # ax.set_xlabel("Beats")
    # g = sns.barplot(beat_nums, beat_time_diff, palette="BuGn_d", ax=ax)
    # g = g.set(xticklabels=[])

    # Chroma stft
    chroma_stft = librosa.feature.chroma_stft(y=y,sr = sr)
    # plt.figure(figsize=(15, 5))
    # librosa.display.specshow(chroma_stft, y_axis='chroma', x_axis='time')
    # plt.colorbar()

    # Chroma Energy Normalized (CENS)                   *** Filter pass-band lies beyond Nyquist!(error)
    # chroma = librosa.feature.chroma_cens(y=y, sr=sr)
    # plt.figure(figsize=(15, 5))
    # librosa.display.specshow(chroma, y_axis='chroma', x_axis='time')
    # plt.colorbar()

    # Calculate MFCCs
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    # plt.figure(figsize=(15, 5))
    # librosa.display.specshow(mfccs, x_axis='time')
    # plt.colorbar()
    # plt.title('MFCC')

    # Spectral Centroid
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    # plt.figure(figsize=(15, 5))
    # plt.subplot(1, 1, 1)
    # plt.semilogy(cent.T, label='Spectral centroid')
    # plt.ylabel('Hz')
    # plt.xticks([])
    # plt.xlim([0, cent.shape[-1]])
    # plt.legend()

    # Spectral Contrast                                   *** Filter pass-band lies beyond Nyquist!(error)
    # contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    # plt.figure(figsize=(15, 5))
    # librosa.display.specshow(contrast, x_axis='time')
    # plt.colorbar()
    # plt.ylabel('Frequency bands')
    # plt.title('Spectral contrast')

    # Spectral Rolloff
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    # plt.figure(figsize=(15, 5))
    # plt.semilogy(rolloff.T, label='Roll-off frequency')
    # plt.ylabel('Hz')
    # plt.xticks([])
    # plt.xlim([0, rolloff.shape[-1]])
    # plt.legend()

    # Zero Crossing Rate
    zrate = librosa.feature.zero_crossing_rate(y)
    # plt.figure(figsize=(15, 5))
    # plt.semilogy(zrate.T, label='Fraction')
    # plt.ylabel('Fraction per Frame')
    # plt.xticks([])
    # plt.xlim([0, rolloff.shape[-1]])
    # plt.legend()

# ----------(> . <)----------------------------------- i am a dividing line :)
    # ^Feature Generation^

    #   Chroma Energy Normalized
    # chroma_mean = np.mean(chroma,axis=1)
    # chroma_std = np.std(chroma, axis=1)
    # # plot the summary
    # octave = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    # plt.figure(figsize=(15, 5))
    # plt.title('Mean CENS')
    # sns.barplot(x=octave, y=chroma_mean)
    #
    # plt.figure(figsize=(15, 5))
    # plt.title('SD CENS')
    # sns.barplot(x=octave, y=chroma_std)
    # # Generate the chroma Dataframe
    # chroma_df = pd.DataFrame()
    # for i in range(0, 12):
    #     chroma_df['chroma_mean_' + str(i)] = chroma_mean[i]
    # for i in range(0, 12):
    #     chroma_df['chroma_std_' + str(i)] = chroma_std[i]
    # chroma_df.loc[0] = np.concatenate((chroma_mean, chroma_std), axis=0)
    # print(chroma_df)
    #    Chroma stft
    chroma_stft_mean = np.mean(chroma_stft,axis=1)
    chroma_stft_std = np.std(chroma_stft,axis=1)
    chroma_df = pd.DataFrame()
    for i in range(0, 12):
        chroma_df['chroma_mean_' + str(i)] = chroma_stft_mean[i]
    for i in range(0, 12):
        chroma_df['chroma_std_' + str(i)] = chroma_stft_std[i]
    chroma_df.loc[0] = np.concatenate((chroma_stft_mean, chroma_stft_std), axis=0)


    # MFCCs
    mfccs_mean = np.mean(mfccs, axis=1)
    mfccs_std = np.std(mfccs, axis=1)

    # coeffs = np.arange(0, 13)
    # plt.figure(figsize=(15, 5))
    # plt.title('Mean MFCCs')
    # sns.barplot(x=coeffs, y=mfccs_mean)
    #
    # plt.figure(figsize=(15, 5))
    # plt.title('SD MFCCs')
    # sns.barplot(x=coeffs, y=mfccs_std)

    mfccs_df = pd.DataFrame()
    for i in range(0, 13):
        mfccs_df['mfccs_mean_' + str(i)] = mfccs_mean[i]
    for i in range(0, 13):
        mfccs_df['mfccs_std_' + str(i)] = mfccs_mean[i]
    mfccs_df.loc[0] = np.concatenate((mfccs_mean, mfccs_std), axis=0)
    # print(mfccs_df)

    # Spectral Features
    ## Spectral Centroid
    cent_mean = np.mean(cent)
    cent_std = np.std(cent)
    cent_skew = scipy.stats.skew(cent, axis=1)[0]
    # print('Mean: ' + str(cent_mean))
    # print('SD: ' + str(cent_std))
    # print('Skewness: ' + str(cent_skew))

    ## Spectral Contrast

    # contrast_mean = np.mean(contrast, axis=1)
    # contrast_std = np.std(contrast, axis=1)
    #
    # conts = np.arange(0, 7)
    # plt.figure(figsize=(15, 5))
    # plt.title('Mean Spectral Contrast')
    # sns.barplot(x=conts, y=contrast_mean)
    #
    # plt.figure(figsize=(15, 5))
    # plt.title('SD Spectral Contrast')
    # sns.barplot(x=conts, y=contrast_std)
    # Generate the chroma Dataframe
    # contrast_df = pd.DataFrame()

    ## Spectral Rolloff
    rolloff_mean = np.mean(rolloff)
    rolloff_std = np.std(rolloff)
    rolloff_skew = scipy.stats.skew(rolloff, axis=1)[0]
    # print('Mean: ' + str(rolloff_mean))
    # print('SD: ' + str(rolloff_std))
    # print('Skewness: ' + str(rolloff_skew))

    spectral_df = pd.DataFrame()
    collist = ['cent_mean', 'cent_std', 'cent_skew']
    # for i in range(0, 7):
    #     collist.append('contrast_mean_' + str(i))
    # for i in range(0, 7):
    #     collist.append('contrast_std_' + str(i))
    collist = collist + ['rolloff_mean', 'rolloff_std', 'rolloff_skew']
    for c in collist:
        spectral_df[c] = 0
    data = np.concatenate(
        ([cent_mean, cent_std, cent_skew], [rolloff_mean, rolloff_std, rolloff_skew]),
        axis=0)
    spectral_df.loc[0] = data

    ## Zero Crossing Rate
    zrate_mean = np.mean(zrate)
    zrate_std = np.std(zrate)
    zrate_skew = scipy.stats.skew(zrate, axis=1)[0]
    # print('Mean: ' + str(zrate_mean))
    # print('SD: ' + str(zrate_std))
    # print('Skewness: ' + str(zrate_skew))

    zrate_df = pd.DataFrame()
    zrate_df['zrate_mean'] = 0
    zrate_df['zrate_std'] = 0
    zrate_df['zrate_skew'] = 0
    zrate_df.loc[0] = [zrate_mean, zrate_std, zrate_skew]

    ## Beat and Tempo
    # beat_df = pd.DataFrame()
    # beat_df['tempo'] = tempo
    # beat_df.loc[0] = tempo

    final_df = pd.concat((chroma_df,mfccs_df, spectral_df, zrate_df), axis=1)
    a=final_df.columns
    b = final_df.values
    for row in zip(a,b[0]):
        print(row)
    plt.show()

def librosa_features2(y,sr):
    # n_fft =48
    # hop_length= 12


    # Seperation of Harmonic and Percussive Signals
    y_harmonic, y_percussive = librosa.effects.hpss(y)
    # plt.figure(figsize=(15, 5))
    librosa.display.waveplot(y_harmonic, sr=sr, alpha=0.25)
    # librosa.display.waveplot(y_percussive, sr=sr, color='r', alpha=0.5)
    plt.title('Harmonic + Percussive')
    plt.show()


    # Chroma stft
    chroma_stft = librosa.feature.chroma_stft(y=y,sr=sr)
    # plt.figure(figsize=(15, 5))
    # librosa.display.specshow(chroma_stft, y_axis='chroma', x_axis='time')
    # plt.colorbar()

    # Chroma Energy Normalized (CENS)                   *** Filter pass-band lies beyond Nyquist!(error)
    chroma = librosa.feature.chroma_cens(y=y, sr=sr)
    # plt.figure(figsize=(15, 5))
    # librosa.display.specshow(chroma, y_axis='chroma', x_axis='time')
    # plt.colorbar()

    # Calculate MFCCs
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    # plt.figure(figsize=(15, 5))
    # librosa.display.specshow(mfccs, x_axis='time')
    # plt.colorbar()
    # plt.title('MFCC')

    rmse =librosa.feature.rms(y=y)


    # Spectral Centroid
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    # plt.figure(figsize=(15, 5))
    # plt.subplot(1, 1, 1)
    # plt.semilogy(cent.T, label='Spectral centroid')
    # plt.ylabel('Hz')
    # plt.xticks([])
    # plt.xlim([0, cent.shape[-1]])
    # plt.legend()

    spectral_centroids = librosa.feature.spectral_bandwidth(y + 0.01, sr=sr)[0]

    # Spectral Contrast                                   *** Filter pass-band lies beyond Nyquist!(error)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    # plt.figure(figsize=(15, 5))
    # librosa.display.specshow(contrast, x_axis='time')
    # plt.colorbar()
    # plt.ylabel('Frequency bands')
    # plt.title('Spectral contrast')

    # Spectral Rolloff
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    # plt.figure(figsize=(15, 5))
    # plt.semilogy(rolloff.T, label='Roll-off frequency')
    # plt.ylabel('Hz')
    # plt.xticks([])
    # plt.xlim([0, rolloff.shape[-1]])
    # plt.legend()

    onset_envelope = librosa.onset.onset_strength(y)


    # Zero Crossing Rate
    zrate = librosa.feature.zero_crossing_rate(y)
    # plt.figure(figsize=(15, 5))
    # plt.semilogy(zrate.T, label='Fraction')
    # plt.ylabel('Fraction per Frame')
    # plt.xticks([])
    # plt.xlim([0, rolloff.shape[-1]])
    # plt.legend()









