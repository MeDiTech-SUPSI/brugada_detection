"""
Author: B Zanchi
Example of training script for Conformer model on ECG data with optional synthetic data augmentation.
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
                        default="/app/Data/4s_recordings_500Hz/kfoldcv/75percent_fold0.csv",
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
                    default=32,
                    help="Batch size")
    parser.add_argument("--lr",
                    type=float,
                    default=0.00024,
                    help="Learning rate")
    parser.add_argument("--token_size",
                    type=int,
                    default=72,
                    help="Token size")
    parser.add_argument("--num_heads",
                    type=int,
                    default=4,
                    help="Number of heads in the transformer")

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

    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(param_dir, exist_ok=True)
    os.makedirs(tensorboard_dir, exist_ok=True)

    # Save parameters
    with open(os.path.join(param_dir, 'params.txt'), 'w') as file:
        for arg, value in vars(opt).items():
            file.write(f"{arg}: {value}\n")
        file.write(f"batch size: {opt.batch_size}\n")
        file.write(f"learning rate: {opt.lr}\n")
        file.write(f"token size: {opt.token_size}\n")
        file.write(f"number of heads: {opt.num_heads}\n")
        if opt.baseline:
            file.write(f"baseline: True\n")
        else:
            file.write(f"baseline: {opt.data_dir_synthetic}\n")

    # Dataset preparation
    transform_ecg = transforms.Compose([ToTensor(), Transpose(), ToMillivolts()])
    transform_ecg_augmented = transforms.Compose([ToFiltered(), ToTensor(), Transpose(), ToMillivolts()])

    train_dataset = ConformerDatasetSupervised(opt.data_dir_training,
                                      transform=transform_ecg,
                                      balance_dataset=False)
    val_dataset = ConformerDatasetSupervised(opt.data_dir_validation,
                                    transform=transform_ecg,
                                    balance_dataset=False)
    test_dataset = ConformerDatasetSupervised(opt.data_dir_test,
                                     transform=transform_ecg,
                                     balance_dataset=False)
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

    # DataLoaders
    train_dataloader = DataLoader(final_train_dataset,
                                  batch_size=opt.batch_size,
                                  shuffle=True,
                                  num_workers=8,
                                  persistent_workers=True)
    val_dataloader = DataLoader(val_dataset,
                                batch_size=opt.batch_size,
                                shuffle=False,
                                num_workers=8,
                                persistent_workers=True)
    test_dataloader = DataLoader(test_dataset,
                                 batch_size=opt.batch_size,
                                 shuffle=False,
                                 num_workers=8,
                                 persistent_workers=True)

    # Sanity check
    sanity_check_dataloader_siamese(train_dataloader)
    w = weights_counting(train_dataset)

    # Logger
    logger = TensorBoardLogger(tensorboard_dir, name=exp_name, version='')

    # Callbacks - Fixed implementation
    checkpoint_callback = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename='best-val-f1-{epoch:02d}',
        monitor='val_BinaryF1Score',
        mode='max',
        save_top_k=1,
        save_last=True,
        verbose=True
    )

    # Model
    net = ConformerSupervised(emb_size=40,
                              token_size=opt.token_size,
                              depth=opt.num_heads).to(device)
    model = SupervisedTraining(net,
                               opt.lr,
                               warmup_epochs=None,
                               total_epochs=opt.num_epochs,
                               pos_w=w).to(device)

    # Trainer with fixed callback configuration
    trainer = pl.Trainer(
        devices=opt.ngpus,
        accelerator="gpu",
        max_epochs=opt.num_epochs,
        logger=logger,
        callbacks=[checkpoint_callback],
        check_val_every_n_epoch=1
    )

    # Log hyperparameters
    trainer.logger.log_hyperparams({
        'token_size': opt.token_size,
        'learning_rate': opt.lr,
        'batch_size': opt.batch_size,
        'num_heads': opt.num_heads
    })

    trainer.fit(model, train_dataloader, val_dataloader)

    # Evaluation on the best performing checkpoint on test set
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

    # Combine all results
    combined_results = pd.concat(all_results, ignore_index=True)

    # Calculate mean and std for each metric
    numeric_columns = combined_results.select_dtypes(include=[np.number]).columns
    stats_df = pd.DataFrame({
        'mean': combined_results[numeric_columns].mean(),
        'std': combined_results[numeric_columns].std()
    })

    # Save results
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

    results_dir = os.path.join(opt.out_dir, exp_name, 'multi_seed')
    os.makedirs(results_dir, exist_ok=True)

    # Save individual runs
    combined_results.to_csv(os.path.join(results_dir, 'all_runs_results.csv'), index=False)

    # Save statistics
    stats_df.to_csv(os.path.join(results_dir, 'statistics_results.csv'))