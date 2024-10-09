import json
import torch

import pytorch_lightning as pl
import wandb
from abc import ABC, abstractmethod
from monai.data.meta_tensor import MetaTensor

from loss import CombinedLoss



class BaseTrainer(pl.LightningModule): 
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    @staticmethod
    def gather_outputs(outputs: list[dict]):
        gathered_outputs = {}
        for key in outputs[0].keys():
            if key == "patient_id":
                gathered_outputs[key] = [outs for out in outputs for outs in out[key]]
            elif key == "partial_losses":
                # list of size <num_losses> of tensors with shape (<cohort_size>,)
                gathered_outputs[key] = torch.cat([torch.tensor(out[key]).unsqueeze(0) for out in outputs]).unbind(dim=1)
            elif not outputs[0][key].shape:
                gathered_outputs[key] = torch.tensor([out[key] for out in outputs])
            else:
                gathered_outputs[key] = torch.cat([out[key] for out in outputs])

            if isinstance(gathered_outputs[key], MetaTensor):
                gathered_outputs[key] = gathered_outputs[key].as_tensor()

        return gathered_outputs

    def configure_optimizers(self) -> dict:
        """Configure the optimizer for your classifier."""

        self.optimizer = [getattr(torch.optim, name)(self.parameters(), **values)
                           for name,values in self.cfg.training.optimizer.items()][0]  # get the class from the name
        if self.cfg.training.scheduler is not None:
            self.scheduler_constructor = [lambda x: getattr(torch.optim.lr_scheduler, name)(x, **values) 
                                          for name,values in self.cfg.training.scheduler.items()][0]
            self.scheduler = self.scheduler_constructor(self.optimizer)
            scheduler_dict = {
                "scheduler": self.scheduler,
                **self.cfg.training.monitoring, # for monitor and frequency params
            }
            return {"optimizer": self.optimizer, "lr_scheduler": scheduler_dict}
        else:
            self.scheduler_constructor = None
            return self.optimizer

    def _get_loss(self):
        loss_cfg = self.cfg.training.loss
        if not hasattr(loss_cfg, "loss_weights"):
            loss_cfg.loss_weights = None
        elif isinstance(loss_cfg.loss_weights, int) or isinstance(loss_cfg.loss_weights, float):
            loss_cfg.loss_weights = list(loss_cfg.loss_weights)
        self.loss = CombinedLoss(
            self.cfg, 
            loss_instances=loss_cfg.loss_instances, 
            loss_weights=loss_cfg.loss_weights,
            repeat_inputs=loss_cfg.repeat_inputs
            )
        
    @abstractmethod
    def _get_metrics(self):
        raise NotImplementedError


