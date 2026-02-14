import numpy as np
from numpy import float64
import scipy
import sklearn
# import pandas as pd
import pandas as pd
import seaborn
import matplotlib.pyplot as plt
import librosa
import librosa.display
from librosa import cqt_frequencies, note_to_hz
from presets import Preset

import librosa as _librosa
import librosa.display as _display
_librosa.display = _display

def normalize(x, axis=0):
    return sklearn.preprocessing.minmax_scale(x, axis=axis)

def librosa_features2(y,sr):
    librosa = Preset(_librosa)
    librosa['sr'] = 500
    librosa['n_fft'] =48
    librosa['hop_length'] = 12

    
    # Seperation of Harmonic and Percussive Signals
    # y_harmonic, y_percussive = librosa.effects.hpss(y)
    # # plt.figure(figsize=(15, 5))
    # librosa.display.waveplot(y_harmonic, sr=sr, alpha=0.25)
    # librosa.display.waveplot(y_percussive, sr=sr, color='r', alpha=0.5)
    # plt.title('Harmonic + Percussive')

    
    
    # Chroma stft
    chroma_stft = librosa.feature.chroma_stft(y=y)
    # plt.figure(figsize=(15, 5))
    # librosa.display.specshow(chroma_stft, y_axis='chroma', x_axis='time')
    # plt.colorbar()
    
    #Chroma Energy Normalized (CENS)                   *** Filter pass-band lies beyond Nyquist!(error)
    C = librosa.cqt(y, n_bins=47, fmin=note_to_hz('C0'))
    chroma_cens = librosa.feature.chroma_cens(C=C)
    # plt.figure(figsize=(15, 5))
    # librosa.display.specshow(chroma_cens, y_axis='chroma', x_axis='time')
    # plt.colorbar()

    #Chroma cqt
    chroma_cqt =librosa.feature.chroma_cqt(C=C)
    # plt.figure(figsize=(15,5))
    # librosa.display.specshow(chroma_cqt,x_axis='time', y_axis='chroma', cmap='coolwarm')

    # MFCCs
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128,fmax = 250)
    # mfccs = librosa.feature.mfcc(S=librosa.power_to_db(S), n_mfcc=13)
    # mfccs = sklearn.preprocessing.scale(mfccs, axis=1)
    #
    # librosa.display.specshow(mfccs, x_axis='time')
    # plt.colorbar()
    # plt.title('MFCC')

    # RMS
    spectrogram =librosa.magphase(librosa.stft(y))[0]
    rms =librosa.feature.rms(S=spectrogram)
    # plt.figure()
    # plt.subplot(2, 1, 1)
    # plt.semilogy(rms.T, label='RMS Energy')
    # plt.xticks([])
    # plt.xlim([0, rms.shape[-1]])
    # plt.legend()
    # plt.subplot(2, 1, 2)
    # librosa.display.specshow(librosa.amplitude_to_db(spectrogram, ref=np.max),y_axis='log', x_axis='time')
    # plt.title('log Power spectrogram')
    # plt.tight_layout()

    # Spectral Centroid
    spectrogram2 = librosa.magphase(librosa.stft(y + 0.0001))[0]
    cent = librosa.feature.spectral_centroid(S=spectrogram2)
    plt.figure()
    plt.subplot(2, 1, 1)
    plt.semilogy(cent.T, label='Spectral centroid')
    plt.ylabel('Hz')
    plt.xticks([])
    plt.xlim([0, cent.shape[-1]])
    plt.legend()
    plt.subplot(2, 1, 2)
    librosa.display.specshow(librosa.amplitude_to_db(spectrogram2, ref=np.max),y_axis='log', x_axis='time')
    plt.title('log Power spectrogram')
    plt.tight_layout()

    # Spectral Bandwidth
    spectral_bandwidth_2 = librosa.feature.spectral_bandwidth(S=spectrogram2)[0]
    # spectral_bandwidth_3 = librosa.feature.spectral_bandwidth(S=spectrogram2)[0]
    # spectral_bandwidth_4 = librosa.feature.spectral_bandwidth(S=spectrogram2)[0]
    # librosa.display.waveplot(y, alpha=0.4)
    # frames = range(len(spectral_bandwidth_2))
    # t = librosa.frames_to_time(frames)
    # plt.plot(t, normalize(spectral_bandwidth_2), color='r')
    # plt.plot(t, normalize(spectral_bandwidth_3), color='g')
    # plt.plot(t, normalize(spectral_bandwidth_4), color='y')
    # plt.legend(('p = 2', 'p = 3', 'p = 4'))

    # Spectral Contrast                                   *** Filter pass-band lies beyond Nyquist!(error)
    contrast = librosa.feature.spectral_contrast(y=y, n_bands=5, fmin=15.624)
    # plt.figure(figsize=(15, 5))
    # librosa.display.specshow(contrast, x_axis='time')
    # plt.colorbar()
    # plt.ylabel('Frequency bands')
    # plt.title('Spectral contrast')

    # Spectral flatness
    flatness = librosa.feature.spectral_flatness(S=spectrogram2)
    # plt.figure(figsize=(15, 5))
    # plt.semilogy(flatness.T, label='flatness frequency')
    # plt.ylabel('Hz')
    # plt.xticks([])
    # plt.xlim([0, flatness.shape[-1]])
    # plt.legend()

    # Spectral Rolloff
    rolloff = librosa.feature.spectral_rolloff(S=spectrogram2)
    # plt.figure(figsize=(15, 5))
    # plt.semilogy(rolloff.T, label='Roll-off frequency')
    # plt.ylabel('Hz')
    # plt.xticks([])
    # plt.xlim([0, rolloff.shape[-1]])
    # plt.legend()


    # tonnetz
    tonnetz = librosa.feature.tonnetz(chroma=chroma_cqt)
    # plt.subplot(2, 1, 1)
    # librosa.display.specshow(tonnetz, y_axis='tonnetz')
    # plt.colorbar()
    # plt.title('Tonal Centroids (Tonnetz)')
    # plt.subplot(2, 1, 2)
    # librosa.display.specshow(chroma_cqt,y_axis='chroma', x_axis='time')
    # plt.colorbar()
    # plt.title('Chroma')
    # plt.tight_layout()



    # Zero Crossing Rate
    zrate = librosa.feature.zero_crossing_rate(y+0.0001)
    # print(zrate)
    # plt.figure(figsize=(15, 5))
    # plt.semilogy(zrate.T, label='Fraction')
    # plt.ylabel('Fraction per Frame')
    # plt.xticks([])
    # plt.xlim([0, zrate.shape[-1]])
    # plt.legend()

    # peak picking
    # N = len(y)
    # T = N/float(500)
    # t = np.linspace(0, T, len(y))
    # delta = 0.06#np.std(y)
    # onset_frames = librosa.util.peak_pick(y, 7, 7, 7, 7, delta, 2)
    # print(len(onset_frames))
    # plt.figure(figsize=(14, 5))
    # plt.plot(t, y)
    # plt.grid(False)
    # plt.vlines(t[onset_frames], 0, y.max(), color='r', alpha=0.7)
    # plt.xlabel('Time (sec)')
    # plt.xlim(0, T)
    # plt.ylim(0)

    plt.show()


def acoustical(y, param):
    """
    Description of your feature

    :param x: the time series to calculate the feature of
    :type x: pandas.Series
    :param c: the time series name
    :type c: str
    :param param: contains dictionaries {"p1": x, "p2": y, ...} with p1 float, p2 int ...
    :type param: list
    :return: list of tuples (s, f) where s are the parameters, serialized as a string, and f the respective feature
        value as bool, int or float
    :return type: pandas.Series
    """
    # !!! remeber to modify
    librosa = Preset(_librosa)
    sr = 500
    librosa['sr'] = 500
    librosa['n_fft'] = 48
    librosa['hop_length'] = 12

    chroma_stft = librosa.feature.chroma_stft(y=y)  # Chroma stft
    C = librosa.cqt(y, n_bins=47, fmin=note_to_hz('C0'))
    chroma_cens = librosa.feature.chroma_cens(C=C)  # Chroma cens
    chroma_cqt = librosa.feature.chroma_cqt(C=C)  # Chroma cqt

    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=250)
    mfccs = librosa.feature.mfcc(S=librosa.power_to_db(S), n_mfcc=13)  # MFCCs

    spectrogram = librosa.magphase(librosa.stft(y))[0]
    rms = librosa.feature.rms(S=spectrogram)  # RMS

    spectrogram2 = librosa.magphase(librosa.stft(y + 0.0001))[0]
    cent = librosa.feature.spectral_centroid(S=spectrogram2)  # Spectral Centroid
    spectral_bandwidth_2 = librosa.feature.spectral_bandwidth(S=spectrogram2)[0]  # Spectral_bandwidth
    contrast = librosa.feature.spectral_contrast(y=y, n_bands=5, fmin=15.624)  # Spectral Contrast
    flatness = librosa.feature.spectral_flatness(S=spectrogram2)  # Spectral flatness
    rolloff = librosa.feature.spectral_rolloff(S=spectrogram2)  # Spectral Rolloff

    tonnetz = librosa.feature.tonnetz(chroma=chroma_cqt)  # tonnetz

    zrate = librosa.feature.zero_crossing_rate(y + 0.0001)  # Zero Crossing Rate

    # ----------(> . <)----------------------------------- i am a dividing line :)
    def ApEn(U, m=2):
        """Compute Aproximate entropy"""
        r = 0.2*np.std(U)
        def _maxdist(x_i, x_j):
            return max([abs(ua - va) for ua, va in zip(x_i, x_j)])

        def _phi(m):
            x = [[U[j] for j in range(i, i + m - 1 + 1)] for i in range(N - m + 1)]
            C = [len([1 for x_j in x if _maxdist(x_i, x_j) <= r]) / (N - m + 1.0) for x_i in x]
            return (N - m + 1.0) ** (-1) * sum(np.log(C))
        N = len(U)
        return abs(_phi(m + 1) - _phi(m))

    def SampEn(U, m, r):
        """Compute Sample entropy"""
        def _maxdist(x_i, x_j):
            return max([abs(ua - va) for ua, va in zip(x_i, x_j)])

        def _phi(m):
            x = [[U[j] for j in range(i, i + m - 1 + 1)] for i in range(N - m + 1)]
            C = [len([1 for j in range(len(x)) if i != j and _maxdist(x[i], x[j]) <= r]) for i in range(len(x))]
            return sum(C)
        N = len(U)
        return -np.log(_phi(m + 1) / _phi(m))

    def stat(df, feature_matrix, name, arg):
        if 'mean' in arg:
            mean = np.mean(feature_matrix, axis=1)
            for i in range(len(mean)):
                df[name+'_mean_'+str(i)] = [mean[i]]
        if 'std'  in arg:
            std = np.std(feature_matrix, axis=1)
            for i in range(len(std)):
                df[name + '_std_' + str(i)] = [std[i]]
        if 'var' in arg:
            var = np.var(feature_matrix, axis=1)
            for i in range(len(var)):
                df[name+'_var_'+str(i)] = [var[i]]
        if 'max' in arg:
            max = np.max(feature_matrix,axis=1)
            for i in range(len(max)):
                df[name + '_max_' + str(i)] = [max[i]]
        if 'min' in arg:
            min = np.min(feature_matrix, axis=1)
            for i in range(len(min)):
                df[name + '_min_' + str(i)] = [min[i]]
        if 'median' in arg:
            median = np.median(feature_matrix, axis=1)
            for i in range(len(median)):
                df[name + '_median_' + str(i)] = [median[i]]
        if 'kurtosis' in arg:
            kurtosis = scipy.stats.kurtosis(feature_matrix, axis=1)
            for i in range(len(kurtosis)):
                df[name + '_kurtosis_' + str(i)] = [kurtosis[i]]
        if 'skew' in arg:
            skew = scipy.stats.skew(feature_matrix, axis=1)
            for i in range(len(skew)):
                df[name + '_skew_' + str(i)] = [skew[i]]
        if 'apen' in arg:
            apen =np.apply_along_axis(ApEn, axis=1, arr=feature_matrix)
            for i in range(len(apen)):
                df[name + '_apen_' + str(i)] = [apen[i]]
    # ----------(> . <)----------------------------------- Feature Generation   :)

    statarg = ['mean', 'std', 'skew', 'min' ,'max' ,'median','kurtosis']
    df_result = pd.DataFrame()
    # stat(df_result, chroma_stft, 'chroma_stft', statarg)
    # stat(df_result, chroma_cens, 'chroma_cens', statarg)
    # stat(df_result, chroma_cqt, 'chroma_cqt', statarg)
    # stat(df_result, mfccs, 'mfccs', statarg)
    # stat(df_result, rms, 'rms', ['mean', 'std', 'skew', 'min' ,'max' ,'median','kurtosis','apen'])
    # stat(df_result, cent, 'cent', statarg)
    # stat(df_result, [spectral_bandwidth_2], 'spectral_bandwidth_2', statarg)
    # stat(df_result, contrast, 'contrast', statarg)
    # stat(df_result, flatness, 'flatness', statarg)
    # stat(df_result, rolloff, 'rolloff', statarg)
    # stat(df_result, tonnetz, 'tonnetz', statarg)
    stat(df_result, zrate, 'zrate', statarg)
    print(df_result)
    return list(zip(df_result.columns, df_result.values[0]))

if __name__ == '__main__':
    file = './10_0038-2_0/data.csv'
    data = np.loadtxt(file, delimiter=',', dtype=float64)
    # plt.plot(data)
    # plt.show()

    # pre_emphasis = 0.97
    # e_data = np.append(data[0], data[1:] - pre_emphasis * data[:-1])
    # plt.plot(e_data)
    # plt.show()

    # librosa_features2(data[10*500:13*500],500)

    # librosa_features2(data[18*500:21*500],500)

    librosa_features2(data[53*500:62*500],500)

    # librosa_features2(data[127*500:178*500],500)

    # fmin = note_to_hz('C1')
    # freqs = cqt_frequencies(n_bins=35, fmin=fmin,
    #                         bins_per_octave=12)
    # print(freqs)
    # fmin = 2093.0045224
    # Q = float(1) / (2.0 ** (1. / 12) - 1)
    # fmax = fmin * (2.0 ** (11 / 12))
    # fmax =233.08188076
    # print(fmax * (1 + 0.5 * window_bandwidth('hann') / Q))

    # acoustical(data[0*500:3*500],500)
    # librosa_features2(data[741*500:744*500],500)
    # librosa_features2(data[76*500:79*500],500)




