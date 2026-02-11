# Deep Learning Architectures for Brugada Syndrome Detection: a Comparative Analysis with GAN-Generated ECG Data

This repository contains the official implementation and code used inthe paper: **"Deep Learning Architectures for Brugada Syndrome Detection: a Comparative Analysis with GAN-Generated ECG Data"**. 

## Abstract
This study investigates the potential of deep learning models for the automated detection of Brugada syndrome, a rare and life-threatening cardiac condition. Three neural network architectures—Conformer, EfficientNet, and ResNet18— are exploited using data from 87 Brugada syndrome patients and 207 controls. Given the limited availability of real-world electrocardiogram data for Brugada syndrome, we investigate the benefits of synthetic GAN-generated data to address data scarcity. Without data augmentation, EfficientNet emerged as the most balanced performer, (F1-score = 79. 7%, AUROC = 93.5%), while ResNet18 and Conformer exhibited trade-offs between sensitivity and precision. The enhancement of training data with synthetic Brugada samples improved performance in both Conformer (F1 = 79.4%, AUROC = 92.3%) and EfficientNet (F1 = 81.4%, AUROC = 94.7%), although ResNet18 showed a decrease in precision with an increased level of synthetic data. These results emphasize the importance of selecting an appropriate model architecture and augmentation strategy to optimize performance in automated medical diagnosis. Our findings highlight EfficientNet as a robust and effective model for detecting Brugada syndrome.


## Environment setup
To set up the required environment, use the provided `env.yml` file with Conda:
```bash
conda env create -f env.yml
conda activate project_env
```
## Data preparation & preprocessing
Input ECG signals must be processed to match the models' training constraints as defined in the study:
1. Resampling: All signals are downsampled to 500 Hz. 
2. Filtering: Noise reduction is performed using Discrete Wavelet Transform (Daubechies 4) with soft thresholding at 50 uV. 
3. Segmentation: Signals are segmented into non-overlapping 4.096-second windows (exactly 2048 samples).

The reference implementation is available in `utils/preprocessing.py`. Before training or inference, ensure that your ECG data is preprocessed and saved as `.npy` files.

### Dataset setup 
Once data is processed into `.npy` files, create a CSV file with:
- `id`: Full path to the `.npy` file.
- `label`: 1 (Brugada Syndrome) or 0 (Control/Healthy).

An example CSV structure:
```csv
id,label
/path/to/ecg1.npy,1
/path/to/ecg2.npy,0
/path/to/ecg3.npy,1
```
By doing so, you can take advantage of our `utils/data.py` module, which implements a PyTorch Dataset class to load and batch the data efficiently during training and inference.


## Example training from scratch and with augmentation
To train models from scratch or with synthetic data augmentation, use the training scripts in the `scripts/` folder. Each script corresponds to a specific architecture:
- `train_conformer.py`: Trains the Conformer model.
- `train_effnet.py`: Trains the Efficient Net model.
- `train_resnet.py`: Trains the ResNet18 model.

Training scripts in the `scripts/` folder support two modes:
- Baseline: Training on real clinical data only. 
- Augmented: Training with real data plus synthetic samples at 25%, 50%, or 75% augmentation levels. 

 GAN-generated synthetic data and test set used in this study can be downloaded from our Zenodo repository: TBD [link to be added upon publication].
 
## Inference 
We provide pre-trained weights for the best-performing models (trained with 75% synthetic augmentation) on Hugging Face: [link to our pretrained models](https://huggingface.co/meditech-SUPSI/brugada-detection-models).
To run inference using these pre-trained models, follow these steps:
1. Download the `.ckpt` files and place them in the `checkpoints/` folder.
2. Open the YAML configuration file for the desired model (e.g., `inference/config_effnet.yaml`).
3. Modify the `checkpoint_path` in the YAML file to point to your downloaded `.ckpt` file.
4. Run the prediction script:
```bash
   python inference/inference.py
```

## License

CC BY-NC 4.0


## 📚 Citation
If you use our models or find our work useful, please consider citing us:
```
tbd
```