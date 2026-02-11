"""
Author: B Zanchi
Example of training script for Efficient Net model on ECG data with optional synthetic data augmentation.
"""
import torchvision.transforms as transforms
from utils.models import *
from utils.data import *
from utils.utils import *
from torch.utils.data import DataLoader, ConcatDataset
import argparse
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
import os
import pandas as pd
import numpy as np
import pytorch_lightning as pl
import torch


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--py_file", default=os.path.abspath(__file__))

    # Directory and file handling
    parser.add_argument("--data_dir_training", default="/app/Data/4s_recordings_500Hz/kfoldcv/train_set_1.csv",
                        nargs="*", help="Data roots for training")
    parser.add_argument("--data_dir_validation", default="/app/Data/4s_recordings_500Hz/kfoldcv/val_set_1.csv",
                        nargs="*", help="Data roots for validation")
    parser.add_argument("--data_dir_test", default="/app/Data/4s_recordings_500Hz/kfoldcv/test_set.csv", nargs="*", help="Data roots for testing")
    parser.add_argument("--data_dir_synthetic", default="/app/Data/4s_recordings_500Hz/kfoldcv/25percent_fold0.csv", help="Data roots for synthetic data")
    parser.add_argument("--out_dir", help="Main output directory")
    parser.add_argument("--baseline", type=str2bool, help="Baseline model")

    # Model Parameters
    parser.add_argument("--ecg_samples", type=int, default=2048)
    parser.add_argument("--num_leads", type=int, default=12)

    # Optimized Hyperparameters for Efficient Net
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--ngpus", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.00025)

    opt = parser.parse_args()
    return opt


def main(opt):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Set experiment name
    if opt.baseline:
        exp_name = f"baseline_{opt.num_epochs}_epochs"
    else:
        if '25percent' in opt.data_dir_synthetic:
            exp_name = f"25_augmentation_{opt.num_epochs}_epochs"
        elif '50percent' in opt.data_dir_synthetic:
            exp_name = f"50_augmentation_{opt.num_epochs}_epochs"
        elif '75percent' in opt.data_dir_synthetic:
            exp_name = f"75_augmentation_{opt.num_epochs}_epochs"
        else:
            raise ValueError(f"Invalid synthetic data path: {opt.data_dir_synthetic}")

    # Folder handling
    ckpt_dir = os.path.join(opt.out_dir, exp_name, "checkpoints")
    param_dir = os.path.join(opt.out_dir, exp_name, "parameters")
    tensorboard_dir = os.path.join(opt.out_dir, "tensorboard_dir", exp_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(param_dir, exist_ok=True)
    os.makedirs(tensorboard_dir, exist_ok=True)

    # Save parameters
    with open(os.path.join(param_dir, 'params.txt'), 'w') as file:
        for arg, value in vars(opt).items():
            file.write(f"{arg}: {value}\n")

    # Dataset preparation
    transform_ecg = transforms.Compose([ToTensor(), Transpose(), ToMillivolts()])
    transform_ecg_augmented = transforms.Compose([ToFiltered(), ToTensor(), Transpose(), ToMillivolts()])

    # Load separate splits
    train_dataset = DatasetSupervised(opt.data_dir_training, transform=transform_ecg)
    val_dataset = DatasetSupervised(opt.data_dir_validation, transform=transform_ecg)
    test_dataset = DatasetSupervised(opt.data_dir_test, transform=transform_ecg)

    # Logic: Only Train set gets augmented
    if opt.baseline:
        final_train_dataset = train_dataset
    else:
        augmentation_dataset = DatasetSupervised(
            opt.data_dir_synthetic,
            transform=transform_ecg_augmented,
            augmented_dataset=True
        )
        final_train_dataset = ConcatDataset([train_dataset, augmentation_dataset])

    # DataLoaders - Persistent workers for efficiency
    train_dataloader = DataLoader(final_train_dataset, batch_size=opt.batch_size, shuffle=True, num_workers=8,
                                  persistent_workers=True)
    val_dataloader = DataLoader(val_dataset, batch_size=opt.batch_size, shuffle=False, num_workers=8,
                                persistent_workers=True)
    test_dataloader = DataLoader(test_dataset, batch_size=opt.batch_size, shuffle=False, num_workers=8,
                                 persistent_workers=True)

    w = weights_counting(final_train_dataset)
    logger = TensorBoardLogger(tensorboard_dir, name=exp_name, version='')

    # Monitor validation BinaryF1Score
    checkpoint_callback = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename='best-val-f1-{epoch:02d}',
        monitor='val_BinaryF1Score',
        mode='max',
        save_top_k=1,
        save_last=True,
        verbose=True
    )

    # Efficient Net Model
    net = EffNetSupervised().to(device)
    model = SupervisedTraining(
        net,
        opt.lr,
        warmup_epochs=opt.num_epochs * 0.1,  # Warm-up phase
        total_epochs=opt.num_epochs,  # Cosine decay schedule
        pos_w=w
    ).to(device)

    trainer = pl.Trainer(
        devices=opt.ngpus,
        accelerator="gpu",
        max_epochs=opt.num_epochs,
        logger=logger,
        callbacks=[checkpoint_callback],
        check_val_every_n_epoch=1
    )

    # Training with dedicated validation set
    trainer.fit(model, train_dataloader, val_dataloader)

    # Evaluation on the best performing checkpoint on test set
    trainer.test(dataloaders=test_dataloader, ckpt_path='best')
    results = model.test_output
    pd.DataFrame(results, index=[0]).to_csv(os.path.join(opt.out_dir, exp_name, 'results.csv'), index=False)

    return pd.DataFrame(results, index=[0])


if __name__ == "__main__":
    opt = parse_arguments()
    seeds = [124, 456, 789, 101112, 131415]
    all_results = []

    for seed in seeds:
        pl.seed_everything(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        result_df = main(opt)
        all_results.append(result_df)

    # Aggregate statistics as presented in your Results tables [cite: 238]
    combined_results = pd.concat(all_results, ignore_index=True)
    numeric_columns = combined_results.select_dtypes(include=[np.number]).columns
    stats_df = pd.DataFrame({
        'mean': combined_results[numeric_columns].mean(),
        'std': combined_results[numeric_columns].std()
    })

    # Saving final multi-seed analysis
    results_dir = os.path.join(opt.out_dir, f"final_stats_{opt.num_epochs}", 'multi_seed')
    os.makedirs(results_dir, exist_ok=True)
    combined_results.to_csv(os.path.join(results_dir, 'all_runs_results.csv'), index=False)
    stats_df.to_csv(os.path.join(results_dir, 'statistics_results.csv'))