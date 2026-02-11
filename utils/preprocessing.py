"""
Author: B Zanchi
Example of ECG data preprocessing used in the study.
"""
import numpy as np
import math
import pywt
import os
from scipy import signal

def filtering(data, fc_original, target_fc=500):
    """
    Performs resampling and Wavelet filtering.

    :param data: np.array (n_samples, n_channels)
    :param fc_original: Original sampling frequency (e.g., 1000 Hz)
    :param target_fc: Target frequency (500 Hz)
    :return: data_filtered, fc_new
    """
    # 1. Downsampling to 500 Hz using time-domain resampling
    if fc_original != target_fc:
        duration_sec = len(data) / fc_original
        new_n_samples = math.ceil(target_fc * duration_sec)
        data_resampled = signal.resample(data, new_n_samples, axis=0)
        fc_new = target_fc
    else:
        data_resampled = data
        fc_new = fc_original

    # 2. Noise reduction using Discrete Wavelet Transform (DWT)
    # Uses Daubechies 4 wavelet and soft thresholding (50 uV)
    if data_resampled.shape[0] % 2 != 0:
        data_resampled = data_resampled[:-1, :]

    data_filtered = np.zeros(data_resampled.shape)
    threshold = 50  # 50 uV threshold

    for i in range(data_resampled.shape[1]):
        coeffs = pywt.wavedec(data_resampled[:, i], 'db4')
        coeffs_thresholded = [pywt.threshold(c, threshold, mode='soft') for c in coeffs]
        data_filtered[:, i] = pywt.waverec(coeffs_thresholded, 'db4')

    return data_filtered, fc_new

def windowing(data, output_path, patient_id, fc=500, window_size_sec=4.096):
    """
    Segments signals into non-overlapping windows.

    :param data: Filtered signal (n_samples, n_channels)
    :param output_path: Base directory for saving segments
    :param patient_id: ID for the patient sub-folder
    :param fc: Sampling frequency (500 Hz)
    :param window_size_sec: 4.096s ensures exactly 2048 samples
    :return: List of paths to saved .npy files
    """
    path_list = []
    save_dir = os.path.join(output_path, patient_id)
    os.makedirs(save_dir, exist_ok=True)

    # 2048 samples per segment to optimize processing
    samples_per_window = int(window_size_sec * fc)

    index = 0
    # Non-overlapping windows
    for i in range(0, data.shape[0] - samples_per_window + 1, samples_per_window):
        segment = data[i : i + samples_per_window, :]

        file_name = f"{patient_id}_seg_{index}.npy"
        file_path = os.path.join(save_dir, file_name)

        # Saving as .npy
        np.save(file_path, segment)
        path_list.append(file_path)
        index += 1

    return path_list




if __name__ == "__main__":
    ORIGINAL_FC = 1000
    OUT_BASE = "./processed_ecgs"

    # Simulated raw data
    raw_ecg = np.random.normal(0, 1, (10000, 12))
    test_patient = "Brugada_001"
    print(f"Processing ECG for {test_patient}...")

    # Step 1: Filter and Downsample to 500Hz
    filtered_data, fc = filtering(raw_ecg, ORIGINAL_FC)

    # Step 2: Segment into 4.096s windows (2048 samples)
    segment_paths = windowing(
        data=filtered_data,
        output_path=OUT_BASE,
        patient_id=test_patient,
        fc=fc
    )

    data = np.load(segment_paths[0])
    print(f"First segment shape: {data.shape}")  # Should be (2048, 12)
    print("Processing complete.")

