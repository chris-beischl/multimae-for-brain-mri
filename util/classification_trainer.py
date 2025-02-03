import torch
import matplotlib.pyplot as plt

import os
from pathlib import Path
from typing import Union, Dict
from random import randint
from einops import rearrange
# from torchmetrics.segmentation import MeanIoU 
from torchmetrics.classification import Accuracy, F1Score, AUROC, MatthewsCorrCoef

from util.trainer_base import MultiMAEBaseTrainer
from models.multimae3d import create_multimae, unshuffle_patches, unpatchify, interpolate_pos_embed, MultiMAE3D, PatchedInputAdapter, SpatialOutputAdapter, calc_patchified_dim, patchify, shuffle_patches
from loss.crossentropyloss import CrossEntropyLoss

class MultiMAEClassificationTrainer(MultiMAEBaseTrainer):
    def __init__(self, cfg): 
        super.__init__(cfg)
        
        # TODO: input and output tasks
        # TODO: init: loss, model, metrics, hpyerparameters
        
    def _get_metrics(self):
        # Metrics for classification: 
        # Accuracy, F1, AUROC, MCC
        # TODO: handle binary classifciation case 
        # TODO: tasks can have different number of classes -> Need to handle this
        self.metrics = torch.nn.ModuleDict({
            mod: torch.nn.ModuleDict({
                "acc": Accuracy(),
                "f1": F1Score(),
                "auroc": AUROC(),
                "mcc": MatthewsCorrCoef(), 
            # }) for mod in self.cfg.datasets.sequences_to_use if mod != "seg"
            }) for mod in self.output_tasks
        })
    
    def _training_loss(self, outputs: dict, batch: dict) -> tuple: 
        pass
    
    def training_step(self, batch: dict, batch_idx: int) -> dict: 
        pass 
    
    def on_validation_epoch_start(self):
        pass 
    
    def on_test_epoch_start(self):
        pass 
    
    def validation_step(self, batch: dict, batch_idx: int):
        pass 
    
    def validation_epoch_end(self, outputs):
        pass
    
    def test_step(self, batch: dict, batch_idx: int):
        pass 
    
    