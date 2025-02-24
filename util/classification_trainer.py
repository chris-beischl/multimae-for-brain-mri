import torch
import matplotlib.pyplot as plt

import os
from pathlib import Path
from typing import Union, Dict
from random import randint
from einops import rearrange
# from torchmetrics.segmentation import MeanIoU 
from torchmetrics.classification import Accuracy, F1Score, AUROC, MatthewsCorrCoef

import models
from util.trainer_base import MultiMAEBaseTrainer
from loss.crossentropyloss import CrossEntropyLoss

class MultiMAEClassificationTrainer(MultiMAEBaseTrainer):
    def __init__(self, cfg): 
        super().__init__(cfg)
        
        self.num_classes = cfg.model.model_params.num_classes
        self._get_metrics()
        self.save_hyperparameters(cfg,ignore="model")
        # TODO: input and output tasks
        # TODO: init: loss, model, metrics, hpyerparameters
        
    def _get_metrics(self):
        # Metrics for classification: 
        # Accuracy, F1, AUROC, MCC
        # TODO: handle binary classifciation case 
        # TODO: tasks can have different number of classes -> Need to handle this
        self.task = 'binary' if self.num_classes <= 2 else 'multiclass'
        average = 'none' if self.task == 'binary' else 'macro'
        self.metrics = torch.nn.ModuleDict({
            'label': torch.nn.ModuleDict({
                "acc": Accuracy(task=self.task, num_classes=self.num_classes,average=average),
                "f1": F1Score(task=self.task, num_classes=self.num_classes,average=average),
                "auroc": AUROC(task=self.task, num_classes=self.num_classes,average=average),
                "mcc": MatthewsCorrCoef(task=self.task, num_classes=self.num_classes,),
            # }) for mod in self.cfg.datasets.sequences_to_use if mod != "seg"
            })
        })

    def forward(self, batch: dict, **kwargs) -> dict:
        return self.model(batch, return_as_dict=True)
    
    def _training_loss(self, outputs: dict, batch: dict) -> tuple: 
        preds_targets = []
        for task, reconstructed in outputs['reconstructed_patches'].items(): 
            if self.task == "binary":
                reconstructed = reconstructed.flatten()
            preds_targets.append((reconstructed, batch[task]))
        total_loss, _ = self.loss(preds_targets)
        return total_loss
    
    def training_step(self, batch: dict, batch_idx: int) -> dict: 
        outputs = self(batch)
        total_loss = self._training_loss(outputs, batch)
        
        self.log("loss/train", total_loss, on_step=False, on_epoch=True, sync_dist=True)
        
        return total_loss
    
    # TODO: 
    def on_test_epoch_start(self):
        pass 
    
    def validation_step(self, batch: dict, batch_idx: int):
        outputs = self(batch)
        reconstructed = outputs['reconstructed_patches']
        
        pairs = []
        for task, pred in reconstructed.items(): 
            if self.task == "binary":   
                pair = (pred.flatten(), batch[task])
            else: 
                pair = (pred, batch[task])
            pairs.append(pair)
            if (self.trainer.current_epoch + 1) % (self.trainer.check_val_every_n_epoch * self.cfg.training.log_metrics_every_nth_val) == 0:
                for name, metric in self.metrics[task].items():
                # for name, metric in self.metrics[task].items():
                    # print(f"{name}:")
                    if name == 'auroc': 
                        metric_val = metric(pred, batch[task].long())
                    else:
                        metric_val = metric(*pair)
                    # print(f"{name}: {metric_val}")
                    # print(f"{name}: {metric_val}")
                    self.log(f"val/{name}/{task}", metric_val, on_epoch=True, sync_dist=True,batch_size=pred.shape[0])
        total_loss, _ = self.loss(pairs)
        self.log("loss/val", total_loss,on_step=False, on_epoch=True, sync_dist=True,)
        
    # TODO: 
    def test_step(self, batch: dict, batch_idx: int):
        pass 
    

class ClassificationTrainer(MultiMAEClassificationTrainer):
    def _get_model(self):
        self.model = getattr(models, self.cfg.model.model_name)(
            **self.cfg.model.model_params
            )
        
    def forward(self, batch: dict, **kwargs) -> dict:
        out = self.model(batch["images"])
        return {"reconstructed_patches": {"label": out}} # make it compatible with the parent class
    

    