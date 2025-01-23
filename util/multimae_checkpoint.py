import os
from typing import Optional, Dict
from datetime import timedelta
from weakref import proxy

import torch
from torch import Tensor
import pytorch_lightning as pl
from lightning_lite.utilities.types import _PATH
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.utilities.rank_zero import rank_zero_info

# log = logging.getLogger(__name__)
from util.autoencoder_trainer import MultiMAETrainer
# warning_cache = WarningCache()

class MultiMAECheckpoint(ModelCheckpoint):
    def __init__(
        self,
        dirpath: Optional[_PATH] = None,
        filename: Optional[str] = None,
        checkpoint_name: Optional[str] = None,
        monitor: Optional[str] = None,
        verbose: bool = False,
        save_last: Optional[bool] = None,
        save_top_k: int = 1,
        save_weights_only: bool = False,
        mode: str = "min",
        auto_insert_metric_name: bool = True,
        every_n_train_steps: Optional[int] = None,
        train_time_interval: Optional[timedelta] = None,
        every_n_epochs: Optional[int] = None,
        save_on_train_epoch_end: Optional[bool] = None,
    ):
        super().__init__(
            dirpath=dirpath,
            filename=filename,
            monitor=monitor,
            verbose=verbose,
            save_last=save_last,
            save_top_k=save_top_k,
            save_weights_only=save_weights_only,
            mode=mode,
            auto_insert_metric_name=auto_insert_metric_name,
            every_n_train_steps=every_n_train_steps,
            train_time_interval=train_time_interval,
            every_n_epochs=every_n_epochs,
            save_on_train_epoch_end=save_on_train_epoch_end,
        ) 
        self.checkpoint_name = checkpoint_name
    
    def format_checkpoint_path_name(
        self, metrics: Dict[str, Tensor], checkpoint_name: Optional[str] = None, ver: Optional[int] = None
    ) -> str: 
        checkpoint_name = checkpoint_name or self.checkpoint_name
        checkpoint_name = self._format_checkpoint_name(checkpoint_name, metrics, auto_insert_metric_name=self.auto_insert_metric_name)

        if ver is not None: 
            checkpoint_name = self.CHECKPOINT_JOIN_CHAR.join([checkpoint_name, f"v{ver}"])
        
        return os.path.join(self.dirpath, checkpoint_name) if self.dirpath else checkpoint_name
        
    def _save_checkpoint(self, trainer: "pl.Trainer", checkpoint_path: str) -> None: 
        # save the model 

        model : MultiMAETrainer = trainer.model
        print(type(model))
        for k, v in model.__dict__.items(): 
            print(k, type(v))
        if isinstance(model, pl.overrides.distributed.LightningDistributedModule) or isinstance(model, torch.nn.parallel.distributed.DistributedDataParallel): 
            print("Model is distributed")
            model = model.module
            for k, v in model.__dict__.items(): 
                print(k, type(v))
        print(type(model))
        print(model.__dict__.keys())
        if isinstance(model, pl.overrides.distributed.LightningDistributedModule): 
            print("Model is LightningDistributedModule")
            model = model.model
            for k, v in model.__dict__.items(): 
                print(k, type(v))
        print(type(model))
        
        
        model.create_model_checkpoints(checkpoint_path)
        
        self._last_global_step_saved = trainer.global_step
        
        # notify loggers
        if trainer.is_global_zero: 
            for logger in trainer.loggers: 
                logger.after_save_checkpoint(proxy(self))
                
    def _save_last_checkpoint(self, trainer: "pl.Trainer", monitor_candidates: Dict[str, Tensor]) -> None: 
        if not self.save_last: 
            return 
        
        checkpoint_path = self.format_checkpoint_path_name(monitor_candidates, self.CHECKPOINT_NAME_LAST)

        version_cnt = self.STARTING_VERSION
        while self.file_exists(checkpoint_path, trainer) and checkpoint_path != self.last_model_path: 
            version_cnt += 1
            checkpoint_path = self.format_checkpoint_path_name(monitor_candidates, self.CHECKPOINT_NAME_LAST, version_cnt)
        
        # set the last model path before saving because it will be part of the state.
        previous, self.last_model_path = self.last_model_path, checkpoint_path
        self._save_checkpoint(trainer, checkpoint_path)
        if previous and previous != checkpoint_path:
            self._remove_checkpoint(trainer, previous)
    
    def _save_monitor_checkpoint(self, trainer: "pl.Trainer", monitor_candidates: Dict[str, Tensor]) -> None:
        assert self.monitor
        current = monitor_candidates.get(self.monitor)
        if self.check_monitor_top_k(trainer, current):
            assert current is not None
            self._update_best_and_save(current, trainer, monitor_candidates)
        elif self.verbose:
            epoch = monitor_candidates["epoch"]
            step = monitor_candidates["step"]
            rank_zero_info(f"Epoch {epoch:d}, global step {step:d}: {self.monitor!r} was not in top {self.save_top_k}")

    def _get_metric_interpolated_checkpoint_name(
        self, monitor_candidates: Dict[str, Tensor], trainer: "pl.Trainer", del_checkpoint_path: Optional[str] = None
    ) -> str:
        checkpoint_path = self.format_checkpoint_path_name(monitor_candidates)

        version_cnt = self.STARTING_VERSION
        while self.file_exists(checkpoint_path, trainer) and checkpoint_path != del_checkpoint_path:
            checkpoint_path = self.format_checkpoint_name(monitor_candidates, ver=version_cnt)
            version_cnt += 1

        return checkpoint_path

    def _update_best_and_save(
        self, current: Tensor, trainer: "pl.Trainer", monitor_candidates: Dict[str, Tensor]
    ) -> None:
        k = len(self.best_k_models) + 1 if self.save_top_k == -1 else self.save_top_k

        del_checkpoint_path = None
        if len(self.best_k_models) == k and k > 0:
            del_checkpoint_path = self.kth_best_model_path
            self.best_k_models.pop(del_checkpoint_path)

        # do not save nan, replace with +/- inf
        if isinstance(current, Tensor) and torch.isnan(current):
            current = torch.tensor(float("inf" if self.mode == "min" else "-inf"), device=current.device)

        checkpoint_path = self._get_metric_interpolated_checkpoint_name(monitor_candidates, trainer, del_checkpoint_path)

        # save the current score
        self.current_score = current
        self.best_k_models[checkpoint_path] = current

        if len(self.best_k_models) == k:
            # monitor dict has reached k elements
            _op = max if self.mode == "min" else min
            self.kth_best_model_path = _op(self.best_k_models, key=self.best_k_models.get)  # type: ignore[arg-type]
            self.kth_value = self.best_k_models[self.kth_best_model_path]

        _op = min if self.mode == "min" else max
        self.best_model_path = _op(self.best_k_models, key=self.best_k_models.get)  # type: ignore[arg-type]
        self.best_model_score = self.best_k_models[self.best_model_path]

        if self.verbose:
            epoch = monitor_candidates["epoch"]
            step = monitor_candidates["step"]
            rank_zero_info(
                f"Epoch {epoch:d}, global step {step:d}: {self.monitor!r} reached {current:0.5f}"
                f" (best {self.best_model_score:0.5f}), saving model to {checkpoint_path!r} as top {k}"
            )
        self._save_checkpoint(trainer, checkpoint_path)

        if del_checkpoint_path is not None and checkpoint_path != del_checkpoint_path:
            self._remove_checkpoint(trainer, del_checkpoint_path)


    def _save_none_monitor_checkpoint(self, trainer: "pl.Trainer", monitor_candidates: Dict[str, Tensor]) -> None:
        checkpoint_path = self._get_metric_interpolated_checkpoint_name(monitor_candidates, trainer)
        # set the best model path before saving because it will be part of the state.
        previous, self.best_model_path = self.best_model_path, checkpoint_path
        self._save_checkpoint(trainer, checkpoint_path)
        if self.save_top_k == 1 and previous and previous != checkpoint_path:
            self._remove_checkpoint(trainer, previous)
