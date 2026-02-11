"""
Author: B Zanchi
Dataset class and utils functions
"""
import torch
import numpy as np
import pandas as pd
import neurokit2 as nk
from torch.utils.data import Dataset
from collections import Counter
import seaborn as sns
import pywt
from sklearn.model_selection import train_test_split


# ======================
# Transformations
# ======================
class ToFiltered(object):
    """
    Applies the filter to the ECG signal.
    input: ecg (numpy array of shape (2048, 12))
    """
    def __init__(self):
        pass

    def __call__(self, ecg_raw):
        if ecg_raw.shape[0] % 2 != 0:
            ecg_raw = ecg_raw[0:-1, :]
        data_filtered = np.zeros(ecg_raw.shape)
        for i in range(ecg_raw.shape[1]):
            th = 15
            coeffs = pywt.wavedec(ecg_raw[:, i], 'db4')
            coeffs_thresholded = [pywt.threshold(c, th, mode='soft') for c in coeffs]
            data_filtered[:, i] = pywt.waverec(coeffs_thresholded, 'db4')
        return data_filtered


class ToTensor(object):
    """
    Converts the ECG signal from numpy to tensor.
    """
    def __init__(self):
        pass

    def __call__(self, ecg_numpy):
        egc_tensor = torch.from_numpy(ecg_numpy)
        return egc_tensor


class ToMillivolts(object):
    """
    Applies the gain to the ECG signal to convert it into millivolts.
    Millivolt values of the ECG are usually in a good range for DL, so no other normalization is needed
    """
    def __init__(self):
        pass

    def __call__(self, sample):
        return sample/1000


class Transpose(object):
    """
    Transpose the ECG signal
    """
    def __init__(self):
        pass

    def __call__(self, sample):
        return sample.t()



# ======================
# Dataset
# ======================


def split_dataset(dataset, test_size=0.2):
    patient_ids = [instance[1] for instance in dataset.instances]
    unique_patient_ids = list(set(patient_ids))

    train_patients, val_patients = train_test_split(unique_patient_ids, test_size=test_size, random_state=42)

    train_indices = [i for i, instance in enumerate(dataset.instances) if instance[1] in train_patients]
    val_indices = [i for i, instance in enumerate(dataset.instances) if instance[1] in val_patients]

    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    print(f"Train instances: {len(train_dataset)}")
    print(f"Validation instances: {len(val_dataset)}")

    return train_dataset, val_dataset



class DatasetSupervised(Dataset):
    def __init__(self, csv_file, transform=None, balance_dataset=False, augmented_dataset=False):
        """
        Load the dataset for supervised learning (e.g. with labels)
        :param csv_file: csv file containing the path to the data ('id' column) and the labels ('labels' column)
        :param transform: transformation to apply to the data
        :param balance_dataset: if True, balance the dataset by doubling the observations of the least represented class
        :param augmented_dataset: if True, the dataset is made up of augmented ECG data which are 10s long (so we need
        to take first 4s)
        """
        self.csv_file = csv_file
        self.db = pd.read_csv(self.csv_file)
        self.transform = transform
        self.augmented_dataset = augmented_dataset

        if balance_dataset:
            self.balance_classes()
        else:
            self.data = self.db['id'].values
            self.labels = self.db['labels'].values.astype(np.float32)
            print(f"Class distribution: {self.count_classes()}")

    def balance_classes(self):
        class_counts = self.db['labels'].value_counts()

        # Identify the minority class
        minority_class = class_counts.idxmin()
        minority_indices = self.db[self.db['labels'] == minority_class].index
        additional_samples = self.db.loc[minority_indices]
        self.db = pd.concat([self.db, additional_samples], ignore_index=True)
        # Shuffle the dataframe
        self.db = self.db.sample(frac=1).reset_index(drop=True)
        self.data = self.db['id'].values
        self.labels = self.db['labels'].values.astype(np.float32)
        print(f"Dataset balanced. {class_counts[minority_class]} samples added for class {minority_class}.")
        print(f"New class distribution: {self.count_classes()}")

    def count_classes(self):
        unique, counts = np.unique(self.labels, return_counts=True)
        return dict(zip(unique, counts))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        label = self.labels[idx]
        ecg = np.load(sample)

        if self.augmented_dataset:
            ecg = ecg[:2048, :]

        if self.transform:
            ecg_signal = self.transform(ecg)
        else:
            ecg_signal = ecg

        return ecg_signal, label


class ConformerDatasetSupervised(Dataset):
    def __init__(self, csv_file, transform=None, balance_dataset=False, augmented_dataset=False):
        """
        Load the dataset for supervised learning (e.g. with labels)
        :param csv_file: csv file containing the path to the data ('id' column) and the labels ('labels' column)
        :param transform: transformation to apply to the data
        :param balance_dataset: if True, balance the dataset by doubling the observations of the least represented class
        :param augmented_dataset: if True, the dataset is made up of augmented ECG data which are 10s long (so we need
        to take first 4s)
        """
        self.csv_file = csv_file
        self.db = pd.read_csv(self.csv_file)
        self.transform = transform
        self.augmented_dataset = augmented_dataset

        if balance_dataset:
            self.balance_classes()
        else:
            self.data = self.db['id'].values
            self.labels = self.db['labels'].values.astype(np.float32)
            print(f"Class distribution: {self.count_classes()}")

    def balance_classes(self):
        class_counts = self.db['labels'].value_counts()

        # Identify the minority class
        minority_class = class_counts.idxmin()
        minority_indices = self.db[self.db['labels'] == minority_class].index
        additional_samples = self.db.loc[minority_indices]
        self.db = pd.concat([self.db, additional_samples], ignore_index=True)
        # Shuffle the dataframe
        self.db = self.db.sample(frac=1).reset_index(drop=True)
        self.data = self.db['id'].values
        self.labels = self.db['labels'].values.astype(np.float32)
        print(f"Dataset balanced. {class_counts[minority_class]} samples added for class {minority_class}.")
        print(f"New class distribution: {self.count_classes()}")

    def count_classes(self):
        unique, counts = np.unique(self.labels, return_counts=True)
        return dict(zip(unique, counts))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        label = self.labels[idx]
        ecg = np.load(sample)

        if self.augmented_dataset:
            ecg = ecg[:2048, :]

        if self.transform:
            ecg_signal = self.transform(ecg)
        else:
            ecg_signal = torch.tensor(ecg)

        # Add an extra dimension to the data
        # from [ecg_channels, ecg_samples] to [1, ecg_channels, ecg_samples] which is required by the Conformer model
        ecg_signal = ecg_signal.unsqueeze(0)

        return ecg_signal, label


# ======================
# Others
# ======================
def weights_counting(dataset):
    """
    Count the number of samples in each class
    :param dataset: dataset class from pytorch with labeled data
    :return: ratio between the minimum and maximum number of samples in each class
    """
    labels = [label for _, label in dataset]
    count = Counter(labels)
    w = min(count.values()) / max(count.values())
    return torch.tensor([w])


def sanity_check_dataloader_siamese(train_loader):
    """
    This function is used to check the dataloader.
    :param train_loader: data loader class from pytorch
    :return: print the shape of the data
    """
    num_epochs = 1
    for epoch in range(num_epochs):

        for batch_idx, (x, y) in enumerate(train_loader):
            if batch_idx >= 3:
                break
            print(" Batch index:", batch_idx, end="")
            print(" | Batch size:", y.shape[0], end="")
            print(" | x shape:", x.shape, end="")
            print(" | y shape:", y.shape)

    print("Labels from current batch:", y)
    return