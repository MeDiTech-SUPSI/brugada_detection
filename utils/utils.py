"""
Author: B Zanchi
Lightning class to train the models and WarmUpCosineLR custom class.
"""
import torch
from torch import nn
import pandas as pd
import pytorch_lightning as pl
import torchmetrics
import matplotlib.pyplot as plt
import math
import os
import shutil
import seaborn as sns
from pytorch_lightning.callbacks import ModelCheckpoint
from torchmetrics.classification import BinaryAccuracy, BinaryPrecision, BinaryRecall, BinaryF1Score, BinaryAUROC, AveragePrecision, PrecisionRecallCurve, BinarySpecificity

class WarmUpCosineLR(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        super(WarmUpCosineLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            return [self.min_lr + (base_lr - self.min_lr) * ((self.last_epoch + 1) / self.warmup_epochs) for base_lr in self.base_lrs]
        else:
            return [self.min_lr + (base_lr - self.min_lr) *
                    (1 + math.cos(math.pi * (self.last_epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs))) / 2
                    for base_lr in self.base_lrs]


class SupervisedTraining(pl.LightningModule):
    def __init__(self, model, lr, pos_w=None, warmup_epochs=10, total_epochs=100, min_lr=1e-6):
        super(SupervisedTraining, self).__init__()
        self.model = model
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.w = torch.tensor([1.0]) if pos_w is None else pos_w
        self.loss_func = nn.BCEWithLogitsLoss(pos_weight=self.w)
        self.lr = lr
        metrics = torchmetrics.MetricCollection([
            BinaryAccuracy(),
            BinaryPrecision(),
            BinaryRecall(),
            BinaryF1Score(),
            BinaryAUROC(),
            BinarySpecificity()
        ])
        self.train_metrics = metrics.clone(prefix='train_')
        self.valid_metrics = metrics.clone(prefix='val_')
        self.test_metrics = torchmetrics.MetricCollection([
            BinaryAccuracy(),
            BinaryPrecision(),
            BinaryRecall(),
            BinaryF1Score(),
            BinaryAUROC(),
            BinarySpecificity(),
            AveragePrecision(task='binary')
        ])
        self.validation_step_pred = []
        self.validation_step_y = []
        self.test_step_pred = []
        self.test_step_y = []
        self.test_output = {}
        hparams = {
            'lr': lr,
            'pos_w': self.w.tolist() if self.w is not None else None,
        }
        self.save_hyperparameters(hparams)

    def forward(self, x):
        x = x.float()
        x = self.model(x)
        return x

    def base_step(self, batch, loss_name):
        x, y = batch
        y_hat = self(x).squeeze()
        loss = self.loss_func(y_hat, y)
        self.log(loss_name, loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss, y_hat, y

    def training_step(self, batch, batch_idx):
        loss, y_hat, y = self.base_step(batch, 'train_loss')
        self.train_metrics(torch.sigmoid(y_hat), y)
        return loss

    def on_training_epoch_end(self):
        self.log_dict(self.train_metrics.compute(), on_step=False, on_epoch=True, prog_bar=False)
        self.train_metrics.reset()

    def validation_step(self, batch, batch_idx):
        loss, y_hat, y = self.base_step(batch, 'val_loss')
        self.valid_metrics(torch.sigmoid(y_hat), y)
        # self.validation_step_pred.append(torch.sigmoid(y_hat))
        # self.validation_step_y.append(y)
        return loss

    def on_train_batch_start(self, batch, batch_idx):
        # Log the learning rate at the start of each training batch
        optimizer = self.optimizers()
        if isinstance(optimizer, list):
            optimizer = optimizer[0]
        lr = optimizer.param_groups[0]['lr']
        self.log('learning_rate', lr, on_step=True, on_epoch=False, prog_bar=True)

    def on_validation_epoch_end(self):
        self.log_dict(self.valid_metrics.compute(), on_step=False, on_epoch=True, prog_bar=False)
        self.valid_metrics.reset()
        # Log confusion matrix
        # pred = torch.cat(self.validation_step_pred, dim=0)
        # y = torch.cat(self.validation_step_y, dim=0)
        # confusion_matrix = torchmetrics.ConfusionMatrix(task='binary', num_classes=2).to(y.device)
        # confusion_matrix(pred, y.int())
        # confusion_matrix_computed = confusion_matrix.compute().detach().cpu().numpy().astype(int)
        #
        # df_cm = pd.DataFrame(confusion_matrix_computed)
        # plt.figure(figsize=(10, 7))
        # fig_ = sns.heatmap(df_cm, annot=True, cmap='Blues', fmt='g').get_figure()
        # plt.close(fig_)
        # self.logger.experiment.add_figure('confusion_matrix', fig_, global_step=self.current_epoch)
        # self.validation_step_pred = []
        # self.validation_step_y = []

    def test_step(self, batch, batch_idx):
        loss, y_hat, y = self.base_step(batch, 'test_loss')
        y = y.to(torch.int64)  # Ensure target tensor is of type int64

        # Update test metrics
        preds = torch.sigmoid(y_hat)
        self.test_metrics.update(preds, y)
        self.test_step_y.append(y.cpu())
        self.test_step_pred.append(preds.cpu())
        return {'test_loss': loss, 'preds': preds, 'target': y}

    def on_test_end(self):
        output = self.test_metrics.compute()
        pred = torch.cat(self.test_step_pred, dim=0).cpu()
        y = torch.cat(self.test_step_y, dim=0).cpu()

        confusion_matrix = torchmetrics.ConfusionMatrix(task='binary', num_classes=2)
        confusion_matrix(pred, y.int())
        confusion_matrix_computed = confusion_matrix.compute().detach().cpu().numpy().astype(int)

        df_cm = pd.DataFrame(confusion_matrix_computed)
        plt.figure(figsize=(10, 7))
        sns.heatmap(df_cm, annot=True, cmap='Blues', fmt='g').get_figure()
        plt.show()

        self.logger.experiment.add_pr_curve('precision_recall_curve',
                                            labels=y.int(),
                                            predictions=pred,
                                            global_step=self.current_epoch)

        # negative predictive value
        npv = confusion_matrix_computed[0, 0] / (confusion_matrix_computed[0, 0] + confusion_matrix_computed[1, 0])

        self.test_output = {
            'Accuracy': output['BinaryAccuracy'].cpu().item(),
            'Precision': output['BinaryPrecision'].cpu().item(),
            'Recall': output['BinaryRecall'].cpu().item(),
            'Specificity': output['BinarySpecificity'].cpu().item(),
            'F1': output['BinaryF1Score'].cpu().item(),
            'NPV': npv,
            'AUROC': output['BinaryAUROC'].cpu().item()
        }

        return self.test_output

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

        if self.warmup_epochs is not None:

            scheduler = WarmUpCosineLR(optimizer,
                                       warmup_epochs=self.warmup_epochs,
                                       total_epochs=self.total_epochs,
                                       min_lr=self.min_lr)

            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1
                },
            }
        else:
            return optimizer

