"""
Author: B Zanchi
Example of training script for ResNet model on ECG data with optional synthetic data augmentation.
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

    # Store current python file
    parser.add_argument("--py_file",
                    default=os.path.abspath(__file__))

    # ==============================
    # Directory and file handling
    # ==============================
    parser.add_argument("--data_dir_training",
                    default="/app/Data/4s_recordings_500Hz/kfoldcv/train_set_1.csv",
                    help="Data roots for training",
                    nargs="*")

    parser.add_argument("--data_dir_validation",
                    default="/app/Data/4s_recordings_500Hz/kfoldcv/val_set_1.csv",
                    help="Data roots for validation",
                    nargs="*")

    parser.add_argument("--data_dir_test",
                    default="/app/Data/4s_recordings_500Hz/kfoldcv/test_set.csv",
                    help="Data roots for testing",
                    nargs="*")

    parser.add_argument("--data_dir_synthetic",
                        default="/app/Data/4s_recordings_500Hz/kfoldcv/25percent_fold0.csv",
                        help="Data roots for synthetic data")

    parser.add_argument("--baseline",
                        type=str2bool,
                        help="Baseline model")

    parser.add_argument("--out_dir",
                    help="Main output directory")

    # ======================
    # Parameters
    # ======================
    parser.add_argument("--ecg_samples",
                    type=int,
                    default=2048,
                    help="Length of the ECG signal")
    parser.add_argument("--num_leads",
                    type=int,
                    default=12,
                    help="Number of ECG leads")

    # ======================
    # Hyper parameters defined after optuna optimization
    # ======================
    parser.add_argument("--num_epochs",
                    type=int,
                    default=50,
                    help="number of epochs of training")
    parser.add_argument("--ngpus",
                    type=int,
                    default=1,
                    help="Number of GPUs used in models")
    parser.add_argument("--batch_size",
                    type=int,
                    default=128,
                    help="Batch size")
    parser.add_argument("--lr",
                    type=float,
                    default=1.64e-05,
                    help="Learning rate")
    # kernel size
    parser.add_argument("--kernel_size",
                        type=int,
                        default=31,
                        help="Kernel size")

    opt = parser.parse_args()
    return opt





def main(opt):
    # Initialize device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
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
                print("Error in synthetic data path")
    except ValueError as e:
        print(f"Error: {e}")

    print(exp_name)


    # Folder handling
    os.makedirs(opt.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(opt.out_dir, exp_name, "checkpoints")
    param_dir = os.path.join(opt.out_dir, exp_name, "parameters")
    tensorboard_dir = os.path.join(opt.out_dir, "tensorboard_dir", exp_name)
    print(ckpt_dir)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(param_dir, exist_ok=True)
    os.makedirs(tensorboard_dir, exist_ok=True)

    # Save parameters
    with open(os.path.join(param_dir, 'params.txt'), 'w') as file:
        for arg, value in vars(opt).items():
            file.write(f"{arg}: {value}\n")
        file.write(f"batch size: {opt.batch_size}\n")
        file.write(f"learning rate: {opt.lr}\n")
        file.write(f"num epochs: {opt.num_epochs}\n")
        file.write(f"kernel size: {opt.kernel_size}\n")
        if opt.baseline:
            file.write(f"baseline: True\n")
        else:
            file.write(f"baseline: {opt.data_dir_synthetic}\n")

    # Dataset preparation
    # Real ecgs have already been preprocessed and filtered
    transform_ecg = transforms.Compose([ToTensor(), Transpose(), ToMillivolts()])
    # Synthetic ecgs need filtering
    transform_ecg_augmented = transforms.Compose([ToFiltered(), ToTensor(), Transpose(), ToMillivolts()])

    # Load real data splits
    train_dataset = DatasetSupervised(opt.data_dir_training, transform=transform_ecg)
    val_dataset = DatasetSupervised(opt.data_dir_validation, transform=transform_ecg)
    test_dataset = DatasetSupervised(opt.data_dir_test, transform=transform_ecg)

    # Dataset Logic: Only add synthetic data to the TRAINING set
    if opt.baseline:
        final_train_dataset = train_dataset
    else:
        augmentation_dataset = DatasetSupervised(
            opt.data_dir_synthetic,
            transform=transform_ecg_augmented,
            augmented_dataset=True
        )
        # Combine real training data + synthetic brugada samples
        final_train_dataset = ConcatDataset([train_dataset, augmentation_dataset])

    # Data loaders: Now we include a dedicated validation loader
    train_dataloader = DataLoader(final_train_dataset, batch_size=opt.batch_size, shuffle=True, num_workers=8)
    val_dataloader = DataLoader(val_dataset, batch_size=opt.batch_size, shuffle=False, num_workers=8)
    test_dataloader = DataLoader(test_dataset, batch_size=opt.batch_size, shuffle=False, num_workers=8)

    # Calculate weights for the training set only
    w = weights_counting(final_train_dataset)

    # Logger
    logger = TensorBoardLogger(tensorboard_dir, name=exp_name, version='')

    checkpoint_callback = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename='best-val-f1-{epoch:02d}',
        monitor='val_BinaryF1Score',
        mode='max',
        save_top_k=1,
        save_last=True,
        verbose=True
    )

    # ResNet18 model initialization
    net = ResNetSupervised(
        conv_block=[2, 2, 2, 2],
        in_channels=opt.num_leads,
        out_channels=[64, 128, 256, 512],
        kernel_size=opt.kernel_size
    ).to(device)

    model = SupervisedTraining(
        net,
        opt.lr,
        warmup_epochs=opt.num_epochs * 0.1,  # Warm-up phase
        total_epochs=opt.num_epochs,  # Cosine decay schedule
        pos_w=w
    ).to(device)

    # Trainer
    trainer = pl.Trainer(
        devices=opt.ngpus,
        accelerator="gpu",
        max_epochs=opt.num_epochs,
        logger=logger,
        callbacks=[checkpoint_callback],
        check_val_every_n_epoch=1
    )

    # Fit the model with Train + Validation
    trainer.fit(model, train_dataloader, val_dataloader)

    # Evaluation on the held-out test set
    trainer.test(dataloaders=test_dataloader, ckpt_path='best')
    results = model.test_output
    # save results as excel file in the output folder
    pd.DataFrame(results, index=[0]).to_csv(opt.out_dir + f'/{exp_name}/results.csv', index=False)
    return pd.DataFrame(results, index=[0])


if __name__ == "__main__":
    opt = parse_arguments()
    seeds = [124, 456, 789, 101112, 131415]
    all_results = []

    # Run experiments with different seeds
    for seed in seeds:
        pl.seed_everything(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
        result_df = main(opt)
        all_results.append(result_df)

    # Combine results and calculate mean/std
    combined_results = pd.concat(all_results, ignore_index=True)
    numeric_columns = combined_results.select_dtypes(include=[np.number]).columns
    stats_df = pd.DataFrame({
        'mean': combined_results[numeric_columns].mean(),
        'std': combined_results[numeric_columns].std()
    })

    # Set exp_name for directory handling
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
            exp_name = "unknown_exp"

    results_dir = os.path.join(opt.out_dir, exp_name, 'multi_seed')
    os.makedirs(results_dir, exist_ok=True)

    # Save individual runs and final statistics
    combined_results.to_csv(os.path.join(results_dir, 'all_runs_results.csv'), index=False)
    stats_df.to_csv(os.path.join(results_dir, 'statistics_results.csv'))
