#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd

from tqdm import tqdm
from tsfresh.feature_extraction import feature_calculators

def extract_10_features_tsfresh(timeseries, samples_per_window):
    '''
    By tsfresh
    '''
    print('From features by tsfresh...')
    extracted_features = pd.DataFrame()
    start = 0
    end = samples_per_window

    friedrich_coefficients = []
    ar_coefficient_1 = []
    approximate_entropy_1 = []
    autocorrelation_1 = []
    approximate_entropy_2 = []
    approximate_entropy_3 = []
    autocorrelation_2 = []
    ar_coefficient_2 = []
    autocorrelation_3 = []
    ar_coefficient_3 = []

    spkt_welch_density_1 = []
    spkt_welch_density_2 = []
    spkt_welch_density_3 = []
    c3_1 = []
    c3_2 = []
    c3_3 = []
    fft_coefficient_1 = []
    fft_coefficient_2 = []
    sum_of_reoccurring_data_points = []
    sum_of_reoccurring_values = []

    fft_coefficient_7 = []
    fft_coefficient_8 = []
    fft_coefficient_10 = []
    fft_coefficient_11 = []
    fft_coefficient_12 = []
    fft_coefficient_13 = []
    fft_coefficient_14 = []
    fft_coefficient_15 = []
    fft_aggregated_var = []

    absolute_sum_of_changes = []
    range_count = []
    number_crossing_m_0 = []
    number_crossing_m_1 = []
    number_peaks_1 = []
    fft_coefficient_30 = []
    fft_coefficient_89 = []
    fft_coefficient_95 = []
    fft_coefficient_97 = []
    fft_coefficient_98 = []

    fft_coefficient_6 = []

    fft_coefficient_47 = []
    fft_coefficient_39 = []
    fft_coefficient_36 = []
    fft_coefficient_88 = []
    fft_coefficient_24 = []
    fft_coefficient_92 = []
    fft_coefficient_25 = []
    fft_coefficient_31 = []
    fft_coefficient_28 = []
    fft_coefficient_96 = []
    fft_coefficient_90 = []
    fft_coefficient_26 = []
    fft_coefficient_94 = []
    fft_coefficient_34 = []
    fft_coefficient_99 = []
    fft_coefficient_29 = []
    fft_coefficient_27 = []
    fft_coefficient_0 = []

    fft_aggregated_cent = []
    value_count = []
    number_crossing_m_minus1 = []
    number_peaks_3 = []
    fft_coefficient_64 = []
    fft_coefficient_84 = []
    fft_coefficient_37 = []
    longest_strike_below_mean = []

    fft_coefficient_83 = []

    fft_coefficient_77 = []
    fft_coefficient_78 = []
    fft_coefficient_85 = []
    number_cwt_peaks_5 = []
    longest_strike_above_mean = []

    count_below_mean = []
    sum_of_reoccurring_data_points = []
    fft_coefficient_16 = []
    fft_coefficient_17 = []
    fft_coefficient_18 = []
    fft_coefficient_19 = []
    fft_coefficient_4 = []
    fft_coefficient_44 = []
    fft_coefficient_53 = []
    fft_coefficient_52 = []
    fft_coefficient_20 = []
    fft_coefficient_51 = []
    fft_coefficient_43 = []

    abs_energy = []
    mean_abs_change = []
    maximum = []
    linear_trend_stderr = []
    kurtosis = []
    number_cwt_peaks_1 = []
    variance_larger_than_standard_deviation = []
    variance = []
    standard_deviation = []
    fft_coefficient_9 = []
    fft_coefficient_65 = []
    fft_coefficient_63 = []
    fft_coefficient_62 = []
    fft_coefficient_61 = []
    fft_coefficient_60 = []
    fft_coefficient_5 = []
    fft_coefficient_59 = []
    fft_coefficient_58 = []
    fft_coefficient_57 = []
    fft_coefficient_56 = []

    fft_coefficient_82 = []
    fft_coefficient_23 = []
    fft_coefficient_80 = []
    fft_coefficient_3 = []
    fft_coefficient_41 = []
    fft_coefficient_76 = []
    count_above_mean = []


    for i in tqdm(range(len(timeseries) // samples_per_window)):
        window = timeseries[start:end]['contact'].as_matrix().tolist()

#***************------previous tsfresh------***************#
        # friedrich_coefficients.append(feature_calculators.friedrich_coefficients(window, [{'m': 3, 'r': 30, 'coeff': 1}]))
        # ar_coefficient_1.append(feature_calculators.ar_coefficient(window, [{'k': 10, 'coeff': 1}]))
        # approximate_entropy_1.append(feature_calculators.approximate_entropy(window, m=2, r=0.7))
        # autocorrelation_1.append(feature_calculators.autocorrelation(window, lag=4))
        # approximate_entropy_2.append(feature_calculators.approximate_entropy(window, m=2, r=0.5))
        # approximate_entropy_3.append(feature_calculators.approximate_entropy(window, m=2, r=0.9))
        # autocorrelation_2.append(feature_calculators.autocorrelation(window, lag=6))
        # ar_coefficient_2.append(feature_calculators.ar_coefficient(window, [{'k': 10, 'coeff': 4}]))
        # autocorrelation_3.append(feature_calculators.autocorrelation(window, lag=5))
        # ar_coefficient_3.append(feature_calculators.ar_coefficient(window, [{'k': 10, 'coeff': 2}]))

#***************------new tsfresh------***************#
        # spkt_welch_density_temp = list(feature_calculators.spkt_welch_density(pd.Series(window), [{'coeff': 2}]))
        # spkt_welch_density_1.append(spkt_welch_density_temp[0][1])
        # spkt_welch_density_temp = list(feature_calculators.spkt_welch_density(pd.Series(window), [{'coeff': 5}]))
        # spkt_welch_density_2.append(spkt_welch_density_temp[0][1])
        # spkt_welch_density_temp = list(feature_calculators.spkt_welch_density(pd.Series(window), [{'coeff': 8}]))
        # spkt_welch_density_3.append(spkt_welch_density_temp[0][1])
        # c3_1.append(feature_calculators.c3(pd.Series(window), 1))
        # c3_2.append(feature_calculators.c3(pd.Series(window), 2))
        # c3_3.append(feature_calculators.c3(pd.Series(window), 3))
        # sum_of_reoccurring_data_points.append(feature_calculators.sum_of_reoccurring_data_points(pd.Series(window)))
        # sum_of_reoccurring_values.append(feature_calculators.sum_of_reoccurring_values(pd.Series(window)))
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 5, "attr": "abs"}]))
        # fft_coefficient_1.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 6, "attr": "abs"}]))
        # fft_coefficient_2.append(fft_coefficient_temp[0][1])

#***************------temp tsfresh------***************#
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 7, "attr": "abs"}]))
        # fft_coefficient_7.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 8, "attr": "abs"}]))
        # fft_coefficient_8.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 10, "attr": "abs"}]))
        # fft_coefficient_10.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 11, "attr": "abs"}]))
        # fft_coefficient_11.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 12, "attr": "abs"}]))
        # fft_coefficient_12.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 13, "attr": "abs"}]))
        # fft_coefficient_13.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 14, "attr": "abs"}]))
        # fft_coefficient_14.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 15, "attr": "abs"}]))
        # fft_coefficient_15.append(fft_coefficient_temp[0][1])
        # spkt_welch_density_temp = list(feature_calculators.spkt_welch_density(pd.Series(window), [{'coeff': 2}]))
        # spkt_welch_density_1.append(spkt_welch_density_temp[0][1])
        # fft_aggregated_var_temp = list(feature_calculators.fft_aggregated(pd.Series(window), [{"aggtype": 'variance'}]))
        # fft_aggregated_var.append(fft_aggregated_var_temp[0][1])

#***************------balanced rfe 16p------***************#
        # absolute_sum_of_changes.append(feature_calculators.absolute_sum_of_changes(window))
        # range_count.append(feature_calculators.range_count(pd.Series(window), -1, 1))
        # number_crossing_m_0.append(feature_calculators.number_crossing_m(pd.Series(window), 0))
        # number_crossing_m_1.append(feature_calculators.number_crossing_m(pd.Series(window), 1))
        # number_peaks_1.append(feature_calculators.number_peaks(window, n=1))
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 30, "attr": "abs"}]))
        # fft_coefficient_30.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 89, "attr": "abs"}]))
        # fft_coefficient_89.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 95, "attr": "abs"}]))
        # fft_coefficient_95.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 97, "attr": "abs"}]))
        # fft_coefficient_97.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 98, "attr": "abs"}]))
        # fft_coefficient_98.append(fft_coefficient_temp[0][1])

        # spkt_welch_density_temp = list(feature_calculators.spkt_welch_density(pd.Series(window), [{'coeff': 5}]))
        # spkt_welch_density_2.append(spkt_welch_density_temp[0][1])
        # spkt_welch_density_temp = list(feature_calculators.spkt_welch_density(pd.Series(window), [{'coeff': 8}]))
        # spkt_welch_density_3.append(spkt_welch_density_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 47, "attr": "abs"}]))
        # fft_coefficient_47.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 39, "attr": "abs"}]))
        # fft_coefficient_39.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 36, "attr": "abs"}]))
        # fft_coefficient_36.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 88, "attr": "abs"}]))
        # fft_coefficient_88.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 24, "attr": "abs"}]))
        # fft_coefficient_24.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 92, "attr": "abs"}]))
        # fft_coefficient_92.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 25, "attr": "abs"}]))
        # fft_coefficient_25.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 31, "attr": "abs"}]))
        # fft_coefficient_31.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 28, "attr": "abs"}]))
        # fft_coefficient_28.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 96, "attr": "abs"}]))
        # fft_coefficient_96.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 90, "attr": "abs"}]))
        # fft_coefficient_90.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 26, "attr": "abs"}]))
        # fft_coefficient_26.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 94, "attr": "abs"}]))
        # fft_coefficient_94.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 34, "attr": "abs"}]))
        # fft_coefficient_34.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 99, "attr": "abs"}]))
        # fft_coefficient_99.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 29, "attr": "abs"}]))
        # fft_coefficient_29.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 27, "attr": "abs"}]))
        # fft_coefficient_27.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 0, "attr": "abs"}]))
        # fft_coefficient_0.append(fft_coefficient_temp[0][1])



#***************------balanced tsfresh 16p------***************#
        # range_count.append(feature_calculators.range_count(pd.Series(window), -1, 1))
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 6, "attr": "abs"}]))
        # fft_coefficient_6.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 7, "attr": "abs"}]))
        # fft_coefficient_7.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 8, "attr": "abs"}]))
        # fft_coefficient_8.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 11, "attr": "abs"}]))
        # fft_coefficient_11.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 12, "attr": "abs"}]))
        # fft_coefficient_12.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 13, "attr": "abs"}]))
        # fft_coefficient_13.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 14, "attr": "abs"}]))
        # fft_coefficient_14.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 15, "attr": "abs"}]))
        # fft_coefficient_15.append(fft_coefficient_temp[0][1])
        # spkt_welch_density_temp = list(feature_calculators.spkt_welch_density(pd.Series(window), [{'coeff': 2}]))
        # spkt_welch_density_1.append(spkt_welch_density_temp[0][1])


#***************------balanced rfe 20p------***************#
        # fft_aggregated_cent_temp = list(feature_calculators.fft_aggregated(pd.Series(window), [{"aggtype": 'centroid'}]))
        # fft_aggregated_cent.append(fft_aggregated_cent_temp[0][1])
        # range_count.append(feature_calculators.range_count(pd.Series(window), -1, 1))
        # spkt_welch_density_temp = list(feature_calculators.spkt_welch_density(pd.Series(window), [{'coeff': 5}]))
        # spkt_welch_density_2.append(spkt_welch_density_temp[0][1])
        # spkt_welch_density_temp = list(feature_calculators.spkt_welch_density(pd.Series(window), [{'coeff': 8}]))
        # spkt_welch_density_3.append(spkt_welch_density_temp[0][1])
        # value_count.append(feature_calculators.value_count(pd.Series(window), 0))
        # number_crossing_m_0.append(feature_calculators.number_crossing_m(pd.Series(window), 0))
        # number_crossing_m_1.append(feature_calculators.number_crossing_m(pd.Series(window), 1))
        # number_crossing_m_minus1.append(feature_calculators.number_crossing_m(pd.Series(window), -1))
        # number_peaks_1.append(feature_calculators.number_peaks(window, n=1))
        # number_peaks_3.append(feature_calculators.number_peaks(window, n=3))
        
        # absolute_sum_of_changes.append(feature_calculators.absolute_sum_of_changes(window))
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 64, "attr": "abs"}]))
        # fft_coefficient_64.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 84, "attr": "abs"}]))
        # fft_coefficient_84.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 37, "attr": "abs"}]))
        # fft_coefficient_37.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 34, "attr": "abs"}]))
        # fft_coefficient_34.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 28, "attr": "abs"}]))
        # fft_coefficient_28.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 92, "attr": "abs"}]))
        # fft_coefficient_92.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 24, "attr": "abs"}]))
        # fft_coefficient_24.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 30, "attr": "abs"}]))
        # fft_coefficient_30.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 26, "attr": "abs"}]))
        # fft_coefficient_26.append(fft_coefficient_temp[0][1])
        
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 27, "attr": "abs"}]))
        # fft_coefficient_27.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 94, "attr": "abs"}]))
        # fft_coefficient_94.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 95, "attr": "abs"}]))
        # fft_coefficient_95.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 96, "attr": "abs"}]))
        # fft_coefficient_96.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 99, "attr": "abs"}]))
        # fft_coefficient_99.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 29, "attr": "abs"}]))
        # fft_coefficient_29.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 97, "attr": "abs"}]))
        # fft_coefficient_97.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 98, "attr": "abs"}]))
        # fft_coefficient_98.append(fft_coefficient_temp[0][1])
        # longest_strike_below_mean.append(feature_calculators.longest_strike_below_mean(pd.Series(window)))
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 0, "attr": "abs"}]))
        # fft_coefficient_0.append(fft_coefficient_temp[0][1])

# #***************------balanced new rfe 14p------***************#
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 47, "attr": "abs"}]))
        # fft_coefficient_47.append(fft_coefficient_temp[0][1])
        # range_count.append(feature_calculators.range_count(pd.Series(window), -1, 1))
        # spkt_welch_density_temp = list(feature_calculators.spkt_welch_density(pd.Series(window), [{'coeff': 5}]))
        # spkt_welch_density_2.append(spkt_welch_density_temp[0][1])
        # value_count.append(feature_calculators.value_count(pd.Series(window), 0))
        # number_peaks_1.append(feature_calculators.number_peaks(window, n=1))
        # number_peaks_3.append(feature_calculators.number_peaks(window, n=3))
        # number_crossing_m_0.append(feature_calculators.number_crossing_m(pd.Series(window), 0))
        # number_crossing_m_1.append(feature_calculators.number_crossing_m(pd.Series(window), 1))
        # number_crossing_m_minus1.append(feature_calculators.number_crossing_m(pd.Series(window), -1))
        # absolute_sum_of_changes.append(feature_calculators.absolute_sum_of_changes(window))
        
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 77, "attr": "abs"}]))
        # fft_coefficient_77.append(fft_coefficient_temp[0][1])
        # number_cwt_peaks_5.append(feature_calculators.number_cwt_peaks(window, n=5))       
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 78, "attr": "abs"}]))
        # fft_coefficient_78.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 85, "attr": "abs"}]))
        # fft_coefficient_85.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 37, "attr": "abs"}]))
        # fft_coefficient_37.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 94, "attr": "abs"}]))
        # fft_coefficient_94.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 31, "attr": "abs"}]))
        # fft_coefficient_31.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 95, "attr": "abs"}]))
        # fft_coefficient_95.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 24, "attr": "abs"}]))
        # fft_coefficient_24.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 28, "attr": "abs"}]))
        # fft_coefficient_28.append(fft_coefficient_temp[0][1])
        
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 30, "attr": "abs"}]))
        # fft_coefficient_30.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 26, "attr": "abs"}]))
        # fft_coefficient_26.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 29, "attr": "abs"}]))
        # fft_coefficient_29.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 96, "attr": "abs"}]))
        # fft_coefficient_96.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 27, "attr": "abs"}]))
        # fft_coefficient_27.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 97, "attr": "abs"}]))
        # fft_coefficient_97.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 98, "attr": "abs"}]))
        # fft_coefficient_98.append(fft_coefficient_temp[0][1])
        # longest_strike_below_mean.append(feature_calculators.longest_strike_below_mean(pd.Series(window)))
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 0, "attr": "abs"}]))
        # fft_coefficient_0.append(fft_coefficient_temp[0][1])
        # longest_strike_above_mean.append(feature_calculators.longest_strike_above_mean(pd.Series(window)))

# #***************------balanced final rfe 14p 40 features------***************#
        # number_crossing_m_minus1.append(feature_calculators.number_crossing_m(pd.Series(window), -1))
        # number_crossing_m_0.append(feature_calculators.number_crossing_m(pd.Series(window), 0))
        # number_crossing_m_1.append(feature_calculators.number_crossing_m(pd.Series(window), 1))
        # range_count.append(feature_calculators.range_count(pd.Series(window), -1, 1))
        # sum_of_reoccurring_data_points.append(feature_calculators.sum_of_reoccurring_data_points(pd.Series(window)))
        # sum_of_reoccurring_values.append(feature_calculators.sum_of_reoccurring_values(pd.Series(window)))
        # number_peaks_1.append(feature_calculators.number_peaks(window, n=1))
        # number_peaks_3.append(feature_calculators.number_peaks(window, n=3))
        # count_above_mean.append(feature_calculators.count_above_mean(window))
        # value_count.append(feature_calculators.value_count(pd.Series(window), 0))

        # longest_strike_above_mean.append(feature_calculators.longest_strike_above_mean(pd.Series(window)))        
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 82, "attr": "abs"}]))
        # fft_coefficient_82.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 37, "attr": "abs"}]))
        # fft_coefficient_37.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 23, "attr": "abs"}]))
        # fft_coefficient_23.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 80, "attr": "abs"}]))
        # fft_coefficient_80.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 34, "attr": "abs"}]))
        # fft_coefficient_34.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 28, "attr": "abs"}]))
        # fft_coefficient_28.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 88, "attr": "abs"}]))
        # fft_coefficient_88.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 3, "attr": "abs"}]))
        # fft_coefficient_3.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 24, "attr": "abs"}]))
        # fft_coefficient_24.append(fft_coefficient_temp[0][1])

        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 25, "attr": "abs"}]))
        # fft_coefficient_25.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 27, "attr": "abs"}]))
        # fft_coefficient_27.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 31, "attr": "abs"}]))
        # fft_coefficient_31.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 95, "attr": "abs"}]))
        # fft_coefficient_95.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 96, "attr": "abs"}]))
        # fft_coefficient_96.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 94, "attr": "abs"}]))
        # fft_coefficient_94.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 29, "attr": "abs"}]))
        # fft_coefficient_29.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 30, "attr": "abs"}]))
        # fft_coefficient_30.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 97, "attr": "abs"}]))
        # fft_coefficient_97.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 99, "attr": "abs"}]))
        # fft_coefficient_99.append(fft_coefficient_temp[0][1])
        
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 98, "attr": "abs"}]))
        # fft_coefficient_98.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 1, "attr": "abs"}]))
        # fft_coefficient_1.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 0, "attr": "abs"}]))
        # fft_coefficient_0.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 18, "attr": "abs"}]))
        # fft_coefficient_18.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 41, "attr": "abs"}]))
        # fft_coefficient_41.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 10, "attr": "abs"}]))
        # fft_coefficient_10.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 5, "attr": "abs"}]))
        # fft_coefficient_5.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 60, "attr": "abs"}]))
        # fft_coefficient_60.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 76, "attr": "abs"}]))
        # fft_coefficient_76.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 78, "attr": "abs"}]))
        # fft_coefficient_78.append(fft_coefficient_temp[0][1])

# #***************------balanced 14p 15 features (250Hz)------***************#
        range_count.append(feature_calculators.range_count(pd.Series(window), -1, 1))
        value_count.append(feature_calculators.value_count(pd.Series(window), 0))
        number_peaks_1.append(feature_calculators.number_peaks(window, n=1))
        number_crossing_m_minus1.append(feature_calculators.number_crossing_m(pd.Series(window), -1))
        number_crossing_m_0.append(feature_calculators.number_crossing_m(pd.Series(window), 0))
        number_crossing_m_1.append(feature_calculators.number_crossing_m(pd.Series(window), 1))
        kurtosis.append(feature_calculators.kurtosis(pd.Series(window)))
        fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 37, "attr": "abs"}]))
        fft_coefficient_37.append(fft_coefficient_temp[0][1])
        fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 95, "attr": "abs"}]))
        fft_coefficient_95.append(fft_coefficient_temp[0][1])
        fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 29, "attr": "abs"}]))
        fft_coefficient_29.append(fft_coefficient_temp[0][1])

        fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 99, "attr": "abs"}]))
        fft_coefficient_99.append(fft_coefficient_temp[0][1])
        fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 97, "attr": "abs"}]))
        fft_coefficient_97.append(fft_coefficient_temp[0][1])
        fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 0, "attr": "abs"}]))
        fft_coefficient_0.append(fft_coefficient_temp[0][1])
        number_cwt_peaks_5.append(feature_calculators.number_cwt_peaks(window, n=5))
        longest_strike_above_mean.append(feature_calculators.longest_strike_above_mean(pd.Series(window)))

#***************------balanced new tsfresh 14p------***************#
        # range_count.append(feature_calculators.range_count(pd.Series(window), -1, 1))
        # absolute_sum_of_changes.append(feature_calculators.absolute_sum_of_changes(window))
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 13, "attr": "abs"}]))
        # fft_coefficient_13.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 12, "attr": "abs"}]))
        # fft_coefficient_12.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 14, "attr": "abs"}]))
        # fft_coefficient_14.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 11, "attr": "abs"}]))
        # fft_coefficient_11.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 7, "attr": "abs"}]))
        # fft_coefficient_7.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 10, "attr": "abs"}]))
        # fft_coefficient_10.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 6, "attr": "abs"}]))
        # fft_coefficient_6.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 15, "attr": "abs"}]))
        # fft_coefficient_15.append(fft_coefficient_temp[0][1])

        # spkt_welch_density_temp = list(feature_calculators.spkt_welch_density(pd.Series(window), [{'coeff': 2}]))
        # spkt_welch_density_1.append(spkt_welch_density_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 8, "attr": "abs"}]))
        # fft_coefficient_8.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 9, "attr": "abs"}]))
        # fft_coefficient_9.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 5, "attr": "abs"}]))
        # fft_coefficient_5.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 16, "attr": "abs"}]))
        # fft_coefficient_16.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 0, "attr": "abs"}]))
        # fft_coefficient_0.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 17, "attr": "abs"}]))
        # fft_coefficient_17.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 18, "attr": "abs"}]))
        # fft_coefficient_18.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 19, "attr": "abs"}]))
        # fft_coefficient_19.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 1, "attr": "abs"}]))
        # fft_coefficient_1.append(fft_coefficient_temp[0][1])

        # count_below_mean.append(feature_calculators.count_below_mean(pd.Series(window)))
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 4, "attr": "abs"}]))
        # fft_coefficient_4.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 44, "attr": "abs"}]))
        # fft_coefficient_44.append(fft_coefficient_temp[0][1])
        # sum_of_reoccurring_data_points.append(feature_calculators.sum_of_reoccurring_data_points(pd.Series(window)))
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 53, "attr": "abs"}]))
        # fft_coefficient_53.append(fft_coefficient_temp[0][1])
        # number_peaks_1.append(feature_calculators.number_peaks(window, n=1))
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 52, "attr": "abs"}]))
        # fft_coefficient_52.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 20, "attr": "abs"}]))
        # fft_coefficient_20.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 51, "attr": "abs"}]))
        # fft_coefficient_51.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 43, "attr": "abs"}]))
        # fft_coefficient_43.append(fft_coefficient_temp[0][1])

#***************------balanced new relevance 14p------***************#
        # abs_energy.append(feature_calculators.abs_energy(pd.Series(window)))
        # mean_abs_change.append(feature_calculators.mean_abs_change(pd.Series(window)))
        # maximum.append(feature_calculators.maximum(pd.Series(window)))
        # linear_trend_stderr_temp = list(feature_calculators.linear_trend(pd.Series(window), [{"attr": "stderr"}]))
        # linear_trend_stderr.append(linear_trend_stderr_temp[0][1])
        # kurtosis.append(feature_calculators.kurtosis(pd.Series(window)))
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 9, "attr": "abs"}]))
        # fft_coefficient_9.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 8, "attr": "abs"}]))
        # fft_coefficient_8.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 7, "attr": "abs"}]))
        # fft_coefficient_7.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 6, "attr": "abs"}]))
        # fft_coefficient_6.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 65, "attr": "abs"}]))
        # fft_coefficient_65.append(fft_coefficient_temp[0][1])
        
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 64, "attr": "abs"}]))
        # fft_coefficient_64.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 63, "attr": "abs"}]))
        # fft_coefficient_63.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 62, "attr": "abs"}]))
        # fft_coefficient_62.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 61, "attr": "abs"}]))
        # fft_coefficient_61.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 60, "attr": "abs"}]))
        # fft_coefficient_60.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 5, "attr": "abs"}]))
        # fft_coefficient_5.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 59, "attr": "abs"}]))
        # fft_coefficient_59.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 58, "attr": "abs"}]))
        # fft_coefficient_58.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 57, "attr": "abs"}]))
        # fft_coefficient_57.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 56, "attr": "abs"}]))
        # fft_coefficient_56.append(fft_coefficient_temp[0][1])

        # number_cwt_peaks_1.append(feature_calculators.number_cwt_peaks(window, n=1))
        # number_peaks_1.append(feature_calculators.number_peaks(window, n=1))
        # number_peaks_3.append(feature_calculators.number_peaks(window, n=3))
        # variance_larger_than_standard_deviation.append(1 if feature_calculators.variance_larger_than_standard_deviation(pd.Series(window)) else 0)
        # variance.append(feature_calculators.variance(pd.Series(window)))
        # value_count.append(feature_calculators.value_count(pd.Series(window), 0))
        # standard_deviation.append(feature_calculators.standard_deviation(pd.Series(window)))
        # spkt_welch_density_temp = list(feature_calculators.spkt_welch_density(pd.Series(window), [{'coeff': 2}]))
        # spkt_welch_density_1.append(spkt_welch_density_temp[0][1])
        # spkt_welch_density_temp = list(feature_calculators.spkt_welch_density(pd.Series(window), [{'coeff': 5}]))
        # spkt_welch_density_2.append(spkt_welch_density_temp[0][1])
        # spkt_welch_density_temp = list(feature_calculators.spkt_welch_density(pd.Series(window), [{'coeff': 8}]))
        # spkt_welch_density_3.append(spkt_welch_density_temp[0][1])

#***************------balanced tsfresh 20p------***************#
        # range_count.append(feature_calculators.range_count(pd.Series(window), -1, 1))
        # spkt_welch_density_temp = list(feature_calculators.spkt_welch_density(pd.Series(window), [{'coeff': 2}]))
        # spkt_welch_density_1.append(spkt_welch_density_temp[0][1])
        # absolute_sum_of_changes.append(feature_calculators.absolute_sum_of_changes(window))
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 6, "attr": "abs"}]))
        # fft_coefficient_6.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 7, "attr": "abs"}]))
        # fft_coefficient_7.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 11, "attr": "abs"}]))
        # fft_coefficient_11.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 12, "attr": "abs"}]))
        # fft_coefficient_12.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 13, "attr": "abs"}]))
        # fft_coefficient_13.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 14, "attr": "abs"}]))
        # fft_coefficient_14.append(fft_coefficient_temp[0][1])
        # fft_coefficient_temp = list(feature_calculators.fft_coefficient(pd.Series(window), [{"coeff": 15, "attr": "abs"}]))
        # fft_coefficient_15.append(fft_coefficient_temp[0][1])






        start = end
        end += samples_per_window

#***************------previous tsfresh------***************#
    # extracted_features['contact__friedrich_coefficients__m_3__r_30__coeff_1'] = pd.DataFrame(friedrich_coefficients)['contact__friedrich_coefficients__m_3__r_30__coeff_1']
    # extracted_features['contact__ar_coefficient__k_10__coeff_1'] = pd.DataFrame(ar_coefficient_1)['contact__ar_coefficient__k_10__coeff_1']
    # extracted_features['contact__approximate_entropy__m_2__r_0.7'] = approximate_entropy_1
    # extracted_features['contact__autocorrelation__lag_4'] = autocorrelation_1
    # extracted_features['contact__approximate_entropy__m_2__r_0.5'] = approximate_entropy_2
    # extracted_features['contact__approximate_entropy__m_2__r_0.9'] = approximate_entropy_3
    # extracted_features['contact__autocorrelation__lag_6'] = autocorrelation_2
    # extracted_features['contact__ar_coefficient__k_10__coeff_4'] = pd.DataFrame(ar_coefficient_2)['contact__ar_coefficient__k_10__coeff_4']
    # extracted_features['contact__autocorrelation__lag_5'] = autocorrelation_3
    # extracted_features['contact__ar_coefficient__k_10__coeff_2'] = pd.DataFrame(ar_coefficient_3)['contact__ar_coefficient__k_10__coeff_2']

#***************------new tsfresh------***************#
    # extracted_features['contact__spkt_welch_density_1'] = spkt_welch_density_1
    # extracted_features['contact__spkt_welch_density_2'] = spkt_welch_density_2
    # extracted_features['contact__spkt_welch_density_3'] = spkt_welch_density_3
    # extracted_features['contact__c3_1'] = c3_1
    # extracted_features['contact__c3_2'] = c3_2
    # extracted_features['contact__c3_3'] = c3_3
    # extracted_features['contact__sum_of_reoccurring_data_points'] = sum_of_reoccurring_data_points
    # extracted_features['contact__sum_of_reoccurring_values'] = sum_of_reoccurring_values
    # extracted_features['contact__fft_coefficient_1'] = fft_coefficient_1
    # extracted_features['contact__fft_coefficient_2'] = fft_coefficient_2

#***************------temp tsfresh------***************#
    # extracted_features['contact__spkt_welch_density_1'] = spkt_welch_density_1
    # extracted_features['contact__fft_coefficient_7'] = fft_coefficient_7
    # extracted_features['contact__fft_coefficient_8'] = fft_coefficient_8
    # extracted_features['contact__fft_coefficient_10'] = fft_coefficient_10
    # extracted_features['contact__fft_coefficient_11'] = fft_coefficient_11
    # extracted_features['contact__fft_coefficient_12'] = fft_coefficient_12
    # extracted_features['contact__fft_coefficient_13'] = fft_coefficient_13
    # extracted_features['contact__fft_coefficient_14'] = fft_coefficient_14
    # extracted_features['contact__fft_coefficient_15'] = fft_coefficient_15
    # extracted_features['contact__fft_aggregated_var'] = fft_aggregated_var

#***************------balanced rfe------***************#
    # extracted_features['contact__absolute_sum_of_changes'] = absolute_sum_of_changes
    # extracted_features['contact__range_count'] = range_count
    # extracted_features['contact__number_crossing_m_0'] = number_crossing_m_0
    # extracted_features['contact__number_crossing_m_1'] = number_crossing_m_1
    # extracted_features['contact__number_peaks_1'] = number_peaks_1
    # extracted_features['contact__fft_coefficient_30'] = fft_coefficient_30
    # extracted_features['contact__fft_coefficient_89'] = fft_coefficient_89
    # extracted_features['contact__fft_coefficient_95'] = fft_coefficient_95
    # extracted_features['contact__fft_coefficient_97'] = fft_coefficient_97
    # extracted_features['contact__fft_coefficient_98'] = fft_coefficient_98

    # extracted_features['contact__spkt_welch_density_2'] = spkt_welch_density_2
    # extracted_features['contact__spkt_welch_density_3'] = spkt_welch_density_3
    # extracted_features['contact__fft_coefficient_47'] = fft_coefficient_47
    # extracted_features['contact__fft_coefficient_39'] = fft_coefficient_39
    # extracted_features['contact__fft_coefficient_39'] = fft_coefficient_36
    # extracted_features['contact__fft_coefficient_88'] = fft_coefficient_88
    # extracted_features['contact__fft_coefficient_24'] = fft_coefficient_24
    # extracted_features['contact__fft_coefficient_92'] = fft_coefficient_92
    # extracted_features['contact__fft_coefficient_25'] = fft_coefficient_25
    # extracted_features['contact__fft_coefficient_31'] = fft_coefficient_31
    # extracted_features['contact__fft_coefficient_28'] = fft_coefficient_28
    # extracted_features['contact__fft_coefficient_96'] = fft_coefficient_96
    # extracted_features['contact__fft_coefficient_90'] = fft_coefficient_90
    # extracted_features['contact__fft_coefficient_26'] = fft_coefficient_26
    # extracted_features['contact__fft_coefficient_94'] = fft_coefficient_94
    # extracted_features['contact__fft_coefficient_34'] = fft_coefficient_34
    # extracted_features['contact__fft_coefficient_99'] = fft_coefficient_99
    # extracted_features['contact__fft_coefficient_29'] = fft_coefficient_29
    # extracted_features['contact__fft_coefficient_27'] = fft_coefficient_27
    # extracted_features['contact__fft_coefficient_0'] = fft_coefficient_0


#***************------balanced tsfresh------***************#
    # extracted_features['contact__range_count'] = range_count
    # extracted_features['contact__spkt_welch_density_1'] = spkt_welch_density_1
    # extracted_features['contact__fft_coefficient_6'] = fft_coefficient_6
    # extracted_features['contact__fft_coefficient_7'] = fft_coefficient_7
    # extracted_features['contact__fft_coefficient_8'] = fft_coefficient_8
    # extracted_features['contact__fft_coefficient_11'] = fft_coefficient_11
    # extracted_features['contact__fft_coefficient_12'] = fft_coefficient_12
    # extracted_features['contact__fft_coefficient_13'] = fft_coefficient_13
    # extracted_features['contact__fft_coefficient_14'] = fft_coefficient_14
    # extracted_features['contact__fft_coefficient_15'] = fft_coefficient_15


# #***************------balanced rfe 20p------***************#
#     extracted_features['contact__fft_aggregated_cent'] = fft_aggregated_cent
#     extracted_features['contact__range_count'] = range_count
#     extracted_features['contact__spkt_welch_density_2'] = spkt_welch_density_2
#     extracted_features['contact__spkt_welch_density_3'] = spkt_welch_density_3
#     extracted_features['contact__value_count'] = value_count
#     extracted_features['contact__number_crossing_m_minus1'] = number_crossing_m_minus1
#     extracted_features['contact__number_crossing_m_0'] = number_crossing_m_0
#     extracted_features['contact__number_crossing_m_1'] = number_crossing_m_1
#     extracted_features['contact__number_peaks_1'] = number_peaks_1
#     extracted_features['contact__number_peaks_3'] = number_peaks_3

#     extracted_features['contact__absolute_sum_of_changes'] = absolute_sum_of_changes
#     extracted_features['contact__fft_coefficient_64'] = fft_coefficient_64
#     extracted_features['contact__fft_coefficient_84'] = fft_coefficient_84
#     extracted_features['contact__fft_coefficient_37'] = fft_coefficient_37
#     extracted_features['contact__fft_coefficient_34'] = fft_coefficient_34
#     extracted_features['contact__fft_coefficient_28'] = fft_coefficient_28
#     extracted_features['contact__fft_coefficient_24'] = fft_coefficient_24
#     extracted_features['contact__fft_coefficient_92'] = fft_coefficient_92
#     extracted_features['contact__fft_coefficient_30'] = fft_coefficient_30
#     extracted_features['contact__fft_coefficient_26'] = fft_coefficient_26
    
#     extracted_features['contact__fft_coefficient_27'] = fft_coefficient_27
#     extracted_features['contact__fft_coefficient_94'] = fft_coefficient_94
#     extracted_features['contact__fft_coefficient_95'] = fft_coefficient_95
#     extracted_features['contact__fft_coefficient_96'] = fft_coefficient_96
#     extracted_features['contact__fft_coefficient_29'] = fft_coefficient_29
#     extracted_features['contact__fft_coefficient_99'] = fft_coefficient_99
#     extracted_features['contact__fft_coefficient_97'] = fft_coefficient_97
#     extracted_features['contact__fft_coefficient_98'] = fft_coefficient_98
#     extracted_features['contact__longest_strike_below_mean'] = longest_strike_below_mean
#     extracted_features['contact__fft_coefficient_0'] = fft_coefficient_0

#***************------balanced new rfe 14p------***************#
    # extracted_features['contact__fft_coefficient_47'] = fft_coefficient_47
    # extracted_features['contact__range_count'] = range_count
    # extracted_features['contact__spkt_welch_density_2'] = spkt_welch_density_2
    # extracted_features['contact__value_count'] = value_count
    # extracted_features['contact__number_peaks_1'] = number_peaks_1
    # extracted_features['contact__number_peaks_3'] = number_peaks_3
    # extracted_features['contact__number_crossing_m_minus1'] = number_crossing_m_minus1
    # extracted_features['contact__number_crossing_m_0'] = number_crossing_m_0
    # extracted_features['contact__number_crossing_m_1'] = number_crossing_m_1
    # extracted_features['contact__absolute_sum_of_changes'] = absolute_sum_of_changes
    
    # extracted_features['contact__fft_coefficient_77'] = fft_coefficient_77
    # extracted_features['contact__number_cwt_peaks_5'] = number_cwt_peaks_5
    # extracted_features['contact__fft_coefficient_78'] = fft_coefficient_78
    # extracted_features['contact__fft_coefficient_85'] = fft_coefficient_85
    # extracted_features['contact__fft_coefficient_37'] = fft_coefficient_37
    # extracted_features['contact__fft_coefficient_94'] = fft_coefficient_94
    # extracted_features['contact__fft_coefficient_31'] = fft_coefficient_31
    # extracted_features['contact__fft_coefficient_95'] = fft_coefficient_95
    # extracted_features['contact__fft_coefficient_24'] = fft_coefficient_24
    # extracted_features['contact__fft_coefficient_28'] = fft_coefficient_28
    
    # extracted_features['contact__fft_coefficient_30'] = fft_coefficient_30
    # extracted_features['contact__fft_coefficient_26'] = fft_coefficient_26
    # extracted_features['contact__fft_coefficient_29'] = fft_coefficient_29
    # extracted_features['contact__fft_coefficient_96'] = fft_coefficient_96
    # extracted_features['contact__fft_coefficient_27'] = fft_coefficient_27
    # extracted_features['contact__fft_coefficient_97'] = fft_coefficient_97
    # extracted_features['contact__fft_coefficient_98'] = fft_coefficient_98
    # extracted_features['contact__longest_strike_below_mean'] = longest_strike_below_mean
    # extracted_features['contact__fft_coefficient_0'] = fft_coefficient_0
    # extracted_features['contact__longest_strike_above_mean'] = longest_strike_above_mean

# #***************------balanced final rfe 14p 40 features------***************#

    # extracted_features['contact__number_crossing_m_minus1'] = number_crossing_m_minus1
    # extracted_features['contact__number_crossing_m_0'] = number_crossing_m_0
    # extracted_features['contact__number_crossing_m_1'] = number_crossing_m_1
    # extracted_features['contact__range_count'] = range_count
    # extracted_features['contact__sum_of_reoccurring_data_points'] = sum_of_reoccurring_data_points
    # extracted_features['contact__sum_of_reoccurring_values'] = sum_of_reoccurring_values
    # extracted_features['contact__number_peaks_1'] = number_peaks_1
    # extracted_features['contact__number_peaks_3'] = number_peaks_3
    # extracted_features['contact__count_above_mean'] = count_above_mean
    # extracted_features['contact__value_count'] = value_count

    # extracted_features['contact__longest_strike_above_mean'] = longest_strike_above_mean
    # extracted_features['contact__fft_coefficient_82'] = fft_coefficient_82
    # extracted_features['contact__fft_coefficient_37'] = fft_coefficient_37
    # extracted_features['contact__fft_coefficient_23'] = fft_coefficient_23
    # extracted_features['contact__fft_coefficient_80'] = fft_coefficient_80
    # extracted_features['contact__fft_coefficient_34'] = fft_coefficient_34
    # extracted_features['contact__fft_coefficient_28'] = fft_coefficient_28
    # extracted_features['contact__fft_coefficient_88'] = fft_coefficient_88
    # extracted_features['contact__fft_coefficient_3'] = fft_coefficient_3
    # extracted_features['contact__fft_coefficient_24'] = fft_coefficient_24

    # extracted_features['contact__fft_coefficient_25'] = fft_coefficient_25
    # extracted_features['contact__fft_coefficient_27'] = fft_coefficient_27
    # extracted_features['contact__fft_coefficient_31'] = fft_coefficient_31
    # extracted_features['contact__fft_coefficient_95'] = fft_coefficient_95
    # extracted_features['contact__fft_coefficient_96'] = fft_coefficient_96
    # extracted_features['contact__fft_coefficient_94'] = fft_coefficient_94
    # extracted_features['contact__fft_coefficient_29'] = fft_coefficient_29
    # extracted_features['contact__fft_coefficient_30'] = fft_coefficient_30
    # extracted_features['contact__fft_coefficient_97'] = fft_coefficient_97
    # extracted_features['contact__fft_coefficient_99'] = fft_coefficient_99
    
    # extracted_features['contact__fft_coefficient_98'] = fft_coefficient_98
    # extracted_features['contact__fft_coefficient_1'] = fft_coefficient_1
    # extracted_features['contact__fft_coefficient_0'] = fft_coefficient_0
    # extracted_features['contact__fft_coefficient_18'] = fft_coefficient_18
    # extracted_features['contact__fft_coefficient_41'] = fft_coefficient_41
    # extracted_features['contact__fft_coefficient_10'] = fft_coefficient_10
    # extracted_features['contact__fft_coefficient_5'] = fft_coefficient_5
    # extracted_features['contact__fft_coefficient_60'] = fft_coefficient_60
    # extracted_features['contact__fft_coefficient_76'] = fft_coefficient_76
    # extracted_features['contact__fft_coefficient_78'] = fft_coefficient_78

# #***************------balanced 14p 15 features (250Hz)------***************#
    extracted_features['contact__range_count'] = range_count
    extracted_features['contact__value_count'] = value_count
    extracted_features['contact__number_peaks_1'] = number_peaks_1
    extracted_features['contact__number_crossing_m_minus1'] = number_crossing_m_minus1
    extracted_features['contact__number_crossing_m_0'] = number_crossing_m_0
    extracted_features['contact__number_crossing_m_1'] = number_crossing_m_1
    extracted_features['contact__kurtosis'] = kurtosis
    extracted_features['contact__fft_coefficient_37'] = fft_coefficient_37
    extracted_features['contact__fft_coefficient_95'] = fft_coefficient_95
    extracted_features['contact__fft_coefficient_29'] = fft_coefficient_29

    extracted_features['contact__fft_coefficient_99'] = fft_coefficient_99
    extracted_features['contact__fft_coefficient_97'] = fft_coefficient_97
    extracted_features['contact__fft_coefficient_0'] = fft_coefficient_0
    extracted_features['contact__number_cwt_peaks_5'] = number_cwt_peaks_5
    extracted_features['contact__longest_strike_above_mean'] = longest_strike_above_mean

#***************------balanced new tsfresh 14p------***************#
    # extracted_features['contact__range_count'] = range_count
    # extracted_features['contact__absolute_sum_of_changes'] = absolute_sum_of_changes
    # extracted_features['contact__fft_coefficient_13'] = fft_coefficient_13
    # extracted_features['contact__fft_coefficient_12'] = fft_coefficient_12
    # extracted_features['contact__fft_coefficient_14'] = fft_coefficient_14
    # extracted_features['contact__fft_coefficient_11'] = fft_coefficient_11
    # extracted_features['contact__fft_coefficient_7'] = fft_coefficient_7
    # extracted_features['contact__fft_coefficient_10'] = fft_coefficient_10
    # extracted_features['contact__fft_coefficient_6'] = fft_coefficient_6
    # extracted_features['contact__fft_coefficient_15'] = fft_coefficient_15

    # extracted_features['contact__spkt_welch_density_1'] = spkt_welch_density_1
    # extracted_features['contact__fft_coefficient_8'] = fft_coefficient_8
    # extracted_features['contact__fft_coefficient_9'] = fft_coefficient_9
    # extracted_features['contact__fft_coefficient_5'] = fft_coefficient_5
    # extracted_features['contact__fft_coefficient_16'] = fft_coefficient_16
    # extracted_features['contact__fft_coefficient_0'] = fft_coefficient_0
    # extracted_features['contact__fft_coefficient_17'] = fft_coefficient_17
    # extracted_features['contact__fft_coefficient_18'] = fft_coefficient_18
    # extracted_features['contact__fft_coefficient_19'] = fft_coefficient_19
    # extracted_features['contact__fft_coefficient_1'] = fft_coefficient_1

    # extracted_features['contact__count_below_mean'] = count_below_mean
    # extracted_features['contact__fft_coefficient_4'] = fft_coefficient_4
    # extracted_features['contact__fft_coefficient_44'] = fft_coefficient_44
    # extracted_features['contact__sum_of_reoccurring_data_points'] = sum_of_reoccurring_data_points
    # extracted_features['contact__fft_coefficient_53'] = fft_coefficient_53
    # extracted_features['contact__number_peaks_1'] = number_peaks_1
    # extracted_features['contact__fft_coefficient_52'] = fft_coefficient_52
    # extracted_features['contact__fft_coefficient_20'] = fft_coefficient_20
    # extracted_features['contact__fft_coefficient_51'] = fft_coefficient_51
    # extracted_features['contact__fft_coefficient_43'] = fft_coefficient_43

#***************------balanced new relevance 14p------***************#
    # extracted_features['contact__abs_energy'] = abs_energy
    # extracted_features['contact__mean_abs_change'] = mean_abs_change
    # extracted_features['contact__maximum'] = maximum
    # extracted_features['contact__linear_trend_stderr'] = linear_trend_stderr
    # extracted_features['contact__kurtosis'] = kurtosis
    # extracted_features['contact__fft_coefficient_9'] = fft_coefficient_9
    # extracted_features['contact__fft_coefficient_8'] = fft_coefficient_8
    # extracted_features['contact__fft_coefficient_7'] = fft_coefficient_7
    # extracted_features['contact__fft_coefficient_6'] = fft_coefficient_6
    # extracted_features['contact__fft_coefficient_65'] = fft_coefficient_65

    # extracted_features['contact__fft_coefficient_64'] = fft_coefficient_64
    # extracted_features['contact__fft_coefficient_63'] = fft_coefficient_63
    # extracted_features['contact__fft_coefficient_62'] = fft_coefficient_62
    # extracted_features['contact__fft_coefficient_61'] = fft_coefficient_61
    # extracted_features['contact__fft_coefficient_60'] = fft_coefficient_60
    # extracted_features['contact__fft_coefficient_5'] = fft_coefficient_5
    # extracted_features['contact__fft_coefficient_59'] = fft_coefficient_59
    # extracted_features['contact__fft_coefficient_58'] = fft_coefficient_58
    # extracted_features['contact__fft_coefficient_57'] = fft_coefficient_57
    # extracted_features['contact__fft_coefficient_56'] = fft_coefficient_56

    # extracted_features['contact__number_cwt_peaks_1'] = number_cwt_peaks_1
    # extracted_features['contact__number_peaks_1'] = number_peaks_1
    # extracted_features['contact__number_peaks_3'] = number_peaks_3
    # extracted_features['contact__variance_larger_than_standard_deviation'] = variance_larger_than_standard_deviation
    # extracted_features['contact__number_variance'] = variance
    # extracted_features['contact__value_count'] = value_count
    # extracted_features['contact__standard_deviation'] = standard_deviation
    # extracted_features['contact__spkt_welch_density_1'] = spkt_welch_density_1
    # extracted_features['contact__spkt_welch_density_2'] = spkt_welch_density_2
    # extracted_features['contact__spkt_welch_density_3'] = spkt_welch_density_3


#***************------balanced tsfresh 20p------***************#
    # extracted_features['contact__range_count'] = range_count
    # extracted_features['contact__absolute_sum_of_changes'] = absolute_sum_of_changes
    # extracted_features['contact__spkt_welch_density_1'] = spkt_welch_density_1
    # extracted_features['contact__fft_coefficient_6'] = fft_coefficient_6
    # extracted_features['contact__fft_coefficient_7'] = fft_coefficient_7
    # extracted_features['contact__fft_coefficient_11'] = fft_coefficient_11
    # extracted_features['contact__fft_coefficient_12'] = fft_coefficient_12
    # extracted_features['contact__fft_coefficient_13'] = fft_coefficient_13
    # extracted_features['contact__fft_coefficient_14'] = fft_coefficient_14
    # extracted_features['contact__fft_coefficient_15'] = fft_coefficient_15




    return extracted_features

def extract_10_features_rfe(timeseries, samples_per_window):
    '''
    By RFE
    '''
    print('From features by RFE...')
    extracted_features = pd.DataFrame()
    start = 0
    end = samples_per_window

    # kurtosis = []
    # count_above_mean = []
    # absolute_sum_of_changes = []
    # skewness = []
    number_peaks_1 = []
    # number_peaks_2 = []
    number_peaks_3 = []
    # longest_strike_below_mean = []
    # last_location_of_maximum = []

    change_quantiles_1 = []
    change_quantiles_2 = []

    agg_linear_trend_1 = []
    agg_linear_trend_2 = []
    agg_linear_trend_3 = []

    standard_deviation = []

    sum_of_reoccurring_data_points = []
    sum_of_reoccurring_values = []

    # cwt_coefficients_1 = []
    # cwt_coefficients_2 = []
    # number_cwt_peaks = []
    # friedrich_coefficients = []

    for i in tqdm(range(len(timeseries) // samples_per_window)):
        window = timeseries[start:end]['contact'].as_matrix().tolist()

#***************------previous rfe------***************#
        # kurtosis.append(feature_calculators.kurtosis(window))
        # count_above_mean.append(feature_calculators.count_above_mean(window))
        # absolute_sum_of_changes.append(feature_calculators.absolute_sum_of_changes(window))
        # skewness.append(feature_calculators.skewness(window))

        # number_peaks_2.append(feature_calculators.number_peaks(window, n=3))

        # longest_strike_below_mean.append(feature_calculators.longest_strike_below_mean(window))
        # last_location_of_maximum.append(feature_calculators.last_location_of_maximum(window))

        # number_cwt_peaks.append(feature_calculators.number_cwt_peaks(window, n=1))
        # cwt_coefficients_1.append(feature_calculators.cwt_coefficients(window, 'contact', [{'widths': (2, 5, 10, 20), 'coeff': 10, 'w': 2}]))
        # cwt_coefficients_2.append(feature_calculators.cwt_coefficients(window, 'contact', [{'widths': (2, 5, 10, 20), 'coeff': 11, 'w': 2}]))
        # friedrich_coefficients.append(feature_calculators.friedrich_coefficients(window, 'contact', [{'m': 3, 'r': 30, 'coeff': 3}]))

#***************------ new rfe------***************#
        number_peaks_1.append(feature_calculators.number_peaks(window, n=1))
        number_peaks_3.append(feature_calculators.number_peaks(window, n=5))

        change_quantiles_1.append(feature_calculators.change_quantiles(window, 0.8, 1.0, True, 'mean'))
        change_quantiles_2.append(feature_calculators.change_quantiles(window, 0.2, 0.6, True, 'var'))

        agg_linear_trend_temp = list(feature_calculators.agg_linear_trend(pd.Series(window), [{'attr': 'intercept', 'chunk_len': 10, 'f_agg': 'max'}]))
        agg_linear_trend_1.append(agg_linear_trend_temp[0][1])
        agg_linear_trend_temp = list(feature_calculators.agg_linear_trend(pd.Series(window), [{'attr': 'intercept', 'chunk_len': 50, 'f_agg': 'max'}]))
        agg_linear_trend_2.append(agg_linear_trend_temp[0][1])
        agg_linear_trend_temp = list(feature_calculators.agg_linear_trend(pd.Series(window), [{'attr': 'intercept', 'chunk_len': 10, 'f_agg': 'min'}]))
        agg_linear_trend_3.append(agg_linear_trend_temp[0][1])

        standard_deviation.append(np.std(window))

        start = end
        end += samples_per_window

#***************------previous rfe------***************#
    # extracted_features['contact__kurtosis'] = kurtosis
    # extracted_features['contact__count_above_mean'] = count_above_mean
    # extracted_features['contact__absolute_sum_of_changes'] = absolute_sum_of_changes
    # extracted_features['contact__skewness'] = skewness

    #extracted_features['contact__number_peaks__n_3'] = number_peaks_2

    # extracted_features['contact__longest_strike_below_mean'] = longest_strike_below_mean
    # extracted_features['contact__last_location_of_maximum'] = last_location_of_maximum

    # extracted_features['contact__number_cwt_peaks__n_1'] = number_cwt_peaks
    # extracted_features['contact__cwt_coefficients__widths_(2, 5, 10, 20)__coeff_10__w_2'] = pd.DataFrame(cwt_coefficients_1)['contact__cwt_coefficients__widths_(2, 5, 10, 20)__coeff_10__w_2']
    # extracted_features['contact__cwt_coefficients__widths_(2, 5, 10, 20)__coeff_11__w_2'] = pd.DataFrame(cwt_coefficients_2)['contact__cwt_coefficients__widths_(2, 5, 10, 20)__coeff_11__w_2']
    # extracted_features['contact__friedrich_coefficients__m_3__r_30__coeff_3'] = pd.DataFrame(friedrich_coefficients)['contact__friedrich_coefficients__m_3__r_30__coeff_3']
    # extracted_features['contact__friedrich_coefficients__m_3__r_30__coeff_2'] = pd.DataFrame(friedrich_coefficients)['contact__friedrich_coefficients__m_3__r_30__coeff_2']

#***************------new rfe------***************#
    extracted_features['contact__number_peaks__n_1'] = number_peaks_1
    extracted_features['contact__number_peaks__n_3'] = number_peaks_3

    extracted_features['contact__change_quantiles_1'] = change_quantiles_1
    extracted_features['contact__change_quantiles_2'] = change_quantiles_2

    extracted_features['contact__agg_linear_trend_1'] = agg_linear_trend_1
    extracted_features['contact__agg_linear_trend_2'] = agg_linear_trend_2
    extracted_features['contact__agg_linear_trend_3'] = agg_linear_trend_3

    extracted_features['contact__standard_deviation'] = standard_deviation

    return extracted_features
