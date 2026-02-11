"""
Author: B Zanchi
Inference script for ResNet/EffNet/Conformer
"""
import yaml
import torch
import os
import argparse
from utils.models import ResNetSupervised, ConformerSupervised, EffNetSupervised
from utils.utils import SupervisedTraining

def parse_arguments():
    parser = argparse.ArgumentParser()

    # Store current python file
    parser.add_argument("--py_file",
                        default=os.path.abspath(__file__))

    # Configuration file path
    parser.add_argument("--config_path",
                        default="config_effnet.yaml",
                        help="Path to the configuration YAML file")

    opt = parser.parse_args()
    return opt

def load_inference_model(config_path):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    model_type = config.get('model_type', 'resnet').lower()

    if model_type == "resnet":
        print('Loading ResNet model for inference...')
        print(f"Resnet initialization with parameters: {config['resnet']}")
        base_model = ResNetSupervised(**config['resnet'])
        in_ch = config['resnet']['in_channels']

    elif model_type == "conformer":
        print('Loading Conformer model for inference...')
        print(f"Conformer initialization with parameters: {config['conformer']}")
        base_model = ConformerSupervised(**config['conformer'])
        in_ch = config['training'].get('in_channels', 12)

    elif model_type == "effnet":
        print('Loading EfficientNet model for inference...')
        print(f"EfficientNet initialization with parameters: {config['effnet']}")
        base_model = EffNetSupervised(**config['effnet'])
        in_ch = config['training'].get('in_channels', 12)

    else:
        raise ValueError(f"Model '{model_type}' not supported.")

    pos_w_raw = config['training'].get('pos_weight', [1.0])
    pos_w_tensor = torch.tensor(pos_w_raw) if isinstance(pos_w_raw, list) else torch.tensor([pos_w_raw])

    lightning_model = SupervisedTraining.load_from_checkpoint(
        checkpoint_path=config['paths']['checkpoint_path'],
        model=base_model,
        lr=config['training']['lr'],
        pos_w=pos_w_tensor,
        map_location=torch.device('cpu')
    )

    model = lightning_model.model
    model.eval()

    # Note: Customized data can be uploaded following specific preprocessing (utils/preprocessing.py)
    # Compatible dataset (DatasetSupervised/ ConformerDatasetSupervised classes) can be found in utils/data.py

    if model_type == "conformer":
        dummy_input = torch.randn(1, 1, in_ch, 2048)
        with torch.no_grad():
            output = model(dummy_input)
            print('Dummy inference output shape:', output.shape)
    else:
        dummy_input = torch.randn(1, in_ch, 2048)
        with torch.no_grad():
            output = model(dummy_input)
            print('Dummy inference output shape:', output.shape)
    return model



if __name__ == "__main__":
    args = parse_arguments()

    config_file = args.config_path

    if not os.path.exists(config_file):
        print(f"Error: The file {config_file} does not exist!")
    else:
        try:
            model = load_inference_model(config_file)
            print('Model loaded successfully for inference.')

        except Exception as e:
            print(f"Error during loading: {e}")