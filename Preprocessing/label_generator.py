#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd

def generate_label(num_people, window_size, step_size, use_others=True):
    labels_crunchy = []
    num_three_eat = (6 * 60 * 1000 - (window_size - step_size)) // step_size + 1
    num_talk = (5 * 60 * 1000 - (window_size - step_size)) // step_size + 1
    num_silence = (5 * 60 * 1000 - (window_size - step_size)) // step_size + 1
    num_walk = (5 * 60 * 1000 - (window_size - step_size)) // step_size + 1

    labels_crunchy += [0] * num_three_eat               # just crunchy
    labels_crunchy += [1] * num_talk
    labels_crunchy += [2] * num_silence
    labels_crunchy += [8] * num_walk

    if use_others:
         labels_crunchy += [3] * ((24 * 1000 - (window_size - step_size)) // step_size + 1)
         labels_crunchy += [4] * ((24 * 1000 - (window_size - step_size)) // step_size + 1)
         labels_crunchy += [5] * ((24 * 1000 - (window_size - step_size)) // step_size + 1)
         labels_crunchy += [6] * ((24 * 1000 - (window_size - step_size)) // step_size + 1)
         labels_crunchy += [7] * ((24 * 1000 - (window_size - step_size)) // step_size + 1)

    labels_all = [0] * num_three_eat + labels_crunchy

    labels_crunchy *= num_people
    labels_all *= num_people

    labels_crunchy = pd.DataFrame(labels_crunchy)
    labels_all = pd.DataFrame(labels_all)

    labels_crunchy['index'] = range(1, len(labels_crunchy) + 1)
    labels_all['index'] = range(1, len(labels_all) + 1)

    labels_crunchy = labels_crunchy[:len(labels_crunchy) - 1]
    labels_all = labels_all[:len(labels_all) - 1]

    labels_crunchy.set_index('index', inplace=True)
    labels_all.set_index('index', inplace=True)

    return labels_crunchy, labels_all