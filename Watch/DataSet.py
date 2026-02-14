import os
import pandas as pd

class Dataset:
    """
    A class for timeseries datasets.
    raw = {"PX": {
            "data": [[]],
            "labels": [[]]} }
    segmented = {"PX": {
                    "segments": [[]],
                    "labels": [[]],
                    "features": [[]]} }
    folds = {"train": [[]],  "test": [[]], "type": ""}
    """
    raw = {}
    segmented = {}
    folds = {"train": [], "test": [], "type": ""}

    def get_participants(self):
        return list(self.raw.keys())

    def set_participant_raw_data(self, p, raw_data):
        """ Adding a participant raw data. """
        if ~(p in self.raw.keys()):
            self.raw[p] = {}
        self.raw[p]["data"] = raw_data

    def get_participant_raw_data(self, p):
        """ """
        return self.raw[p]["data"]

    def set_participant_raw_labels(self, p, raw_labels):
        """ Adding a participant raw labels for all reps. todo: add more details about the parameters
        Parameters
        ----------
        p : string
            The ...
        raw_labels :
        """
        self.raw[p]["labels"] = raw_labels

    def get_participant_raw_labels(self, p):
        """ . """
        return self.raw[p]["labels"]

    def set_participant_segmentation_data(self, p, segments):
        """ """
        if ~(p in self.segmented.keys()):
            self.segmented[p] = {}

        self.segmented[p]["segments"] = segments

    def get_participant_segmentation_data(self, p):
        """ """
        return self.segmented[p]["segments"]

    def set_participant_segmentation_labels(self, p, labels):
        """ """
        self.segmented[p]["labels"] = labels

    def get_participant_segmentation_labels(self, p):
        """ """
        return self.segmented[p]["labels"]

    def set_participant_segments_features(self, p, features):
        """ """
        self.segmented[p]["features"] = features

    def get_participant_segments_features(self, p):
        """ """
        return self.segmented[p]["features"]

    def set_eval_type(self, fold_type="pi"):
        """
        """
        self.folds["train"] = []
        self.folds["test"] = []
        if fold_type == "pi":
            self.folds["type"] = "pi"
            for p in self.segmented.keys():
                others = list(self.segmented.keys())
                others.remove(p)
                self.folds["train"] = self.folds["train"] + [others]
                self.folds["test"] = self.folds["test"] + [[p]]
        if fold_type == "pd":
            print("not implemented yet")

        return self.folds

    def get_fold_data(self, foldi):
        """
        """
        train_data = []
        train_labels = []
        test_data = []
        test_labels = []
        test_segments = []

        if self.folds["type"] == "pi":
            for p in self.folds["train"][foldi]:
                train_data += self.segmented[p]["features"]
                train_labels += self.segmented[p]["labels"]

            for p in self.folds["test"][foldi]:
                test_data += self.segmented[p]["features"]
                test_labels += self.segmented[p]["labels"]
                test_segments += self.segmented[p]["segments"]

        return pd.concat(train_data), pd.concat(train_labels), pd.concat(test_data), pd.concat(test_labels), \
               pd.concat(test_segments)

    def __repr__(self):
        msg = "raw\nsegmented\nfolds"
        return msg