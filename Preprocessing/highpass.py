#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import pandas as pd
import numpy as np
import obspy
from sklearn.preprocessing import normalize

def highpass(data, sampling_rate=500, use_emg=False):
    matrix = pd.DataFrame(data).astype(float)

    contact = obspy.core.trace.Trace(np.array(matrix[matrix.columns[0]]))
    contact.stats.sampling_rate = sampling_rate
    if use_emg:
        emg = obspy.core.trace.Trace(np.array(matrix[matrix.columns[1]]))
        emg.stats.sampling_rate = sampling_rate

    # remove outliers and normalize
    # for i in range(len(contact)):
        # if contact[i] > 2:
            # contact[i] = contact.mean()
    # contact = normalize(contact.reshape(1, -1), axis=1).ravel()

    contact.detrend().filter('highpass', freq=20, corners=4, zerophase=False)
    # if do not use filters
    # contact_filtered = contact
    if use_emg:
        emg.detrend().filter('highpass', freq=20, corners=4, zerophase=False)

    filtered = pd.DataFrame()
    filtered['contact'] = pd.Series(contact.data).round(8)
    if use_emg:
        filtered['emg'] = pd.Series(emg.data).round(8)
    
    return filtered.values.tolist()
