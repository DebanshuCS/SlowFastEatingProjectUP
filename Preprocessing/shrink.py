#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv

def shrink(data, collectionrate, samplerate):
    if collectionrate == samplerate:
        return data

    if collectionrate < samplerate:
        print('Sample rate has to be smaller than collection rate')
        exit(1)

    if collectionrate % samplerate != 0:
        print('Collection rate has to be multiples of sample rate')
        exit(1)

    shrunk = []
    ratio = collectionrate // samplerate
    counter = 0
    for row in data:
        if counter % ratio == 0:
            shrunk.append(row)
        counter += 1

    return shrunk
