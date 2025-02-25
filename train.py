print("start importing...")
import os
import hydra
import wandb
from math import ceil
from pathlib import Path   
import torch
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor

from config import Config, load_config_store
from omegaconf import OmegaConf
from data import get_datasets, get_dataloaders
from util import init_experiment, wandblogger, MultiMAETrainer, MultiMAEClassificationTrainer, ClassificationTrainer, MultiMAESegmentationTrainer
from util.multimae_checkpoint import MultiMAECheckpoint

print("finished importing.") 
os.environ["WANDB__SERVICE_WAIT"] = "1000"

load_config_store()

def train(cfg, train_loader, val_loader):
    
    if 'training_type' not in cfg.general or cfg.general.training_type.name == 'autoencoder': 
        base = MultiMAETrainer(cfg)
    elif cfg.general.training_type.name == 'segmentation': 
        base = MultiMAESegmentationTrainer(cfg)
    elif cfg.general.training_type.name == 'multilabel_segmentation': 
        base = MultiMAESegmentationTrainer(cfg, multilabel=True)
    elif cfg.general.training_type.name == 'classifier': 
        base = MultiMAEClassificationTrainer(cfg)
    elif cfg.general.training_type.name == 'baseline_classifier':
        base = ClassificationTrainer(cfg)
    else: 
        raise NotImplementedError
    
    trainer_opts = {
        "max_epochs": cfg.training.num_epochs,
        # "log_every_n_steps": ceil(len(train_loader) / max(1,cfg.general.gpus)),
        "log_every_n_steps": 1,
        "logger": False,
        "accelerator": "gpu" if cfg.general.gpus else "cpu",
        "devices": cfg.general.gpus  if cfg.general.gpus else None, 
        "strategy": "ddp" if cfg.general.gpus > 1 else None,
        "check_val_every_n_epoch": cfg.training.monitoring.frequency,
        "accumulate_grad_batches": cfg.training.grad_acc_steps,
        "callbacks": [],
        "num_sanity_val_steps": 0, 
        "gradient_clip_val": cfg.training.gradient_clip_val,
        "gradient_clip_algorithm": cfg.training.gradient_clip_algorithm,
        "profiler": cfg.training.profiler,
        ##"logger": False # just write on csv (maybe improve later & do with wandb)
    }
    if cfg.general.log_wandb:
        logger = wandblogger(cfg, cfg.general.log_pth)
        trainer_opts["logger"] = logger

    if cfg.training.early_stopping is not None:
        trainer_opts["callbacks"].append(EarlyStopping(**cfg.training.early_stopping))

    # Load pretrained model, but needs to be saved through lightning
    if cfg.model.pretrain_path:
        # if str(cfg.training.continue_epoch).isdigit():
        #     ckpt_name = f"epoch={cfg.testing.test_epoch}.ckpt"
        # else:
        #     ckpt_name = f"best_model.ckpt"
        # load_path = cfg.training.continue_ckpt / "checkpoints" / ckpt_name
        
        # base.load_model_checkpoints(cfg.model.pretrain_path, cfg.model.pretrain_input_adapters, cfg.model.pretrain_output_adapters)
        base.load_model_checkpoints(cfg.model.pretrain_path, load_input_adapters=cfg.model.pretrain_input_adapters, load_output_adapters=cfg.model.pretrain_output_adapters)
        # base = MultiMAETrainer.load_from_checkpoint(
        #     cfg.model.pretrain_path,
        #     # cfg=cfg
        # )

    if "freeze_weights" in cfg.training and cfg.training.freeze_weights is not None: 
        base.freeze_weights(cfg.training.freeze_weights)

    log_path = cfg.general.log_pth
    model_checkpoints = [
            ModelCheckpoint(
                dirpath=log_path / "checkpoints",
                filename=f"best_model",
                save_top_k=1,
                verbose=True,
                monitor=cfg.training.monitoring.monitor,
                mode="max" if "loss" not in cfg.training.monitoring.monitor else "min",
            ),
            ModelCheckpoint(
                dirpath=log_path / "checkpoints",
                filename="epoch{epoch}",
                verbose=True,
                auto_insert_metric_name=False,
                every_n_epochs=cfg.training.ckpt_frequency,
                save_top_k=-1,
            ),
    ]

    trainer_opts["callbacks"].extend(
        [
            *(model_checkpoints if cfg.general.log_wandb else []),
            *([LearningRateMonitor(logging_interval="epoch")] if cfg.general.log_wandb else []),
        ]
    )

    trainer = Trainer(**trainer_opts)
    return trainer.fit(base, train_loader, val_loader)

@hydra.main(version_base=None, config_path=str(Path.cwd() / "config"))
def main(cfg: Config) -> None:

    cfg = init_experiment(cfg)
    
    print(OmegaConf.to_yaml(cfg))
    print(f"Has CUDA: {torch.cuda.is_available()}")
    
    torch.multiprocessing.set_sharing_strategy('file_system') 
    
    train_val_data, test_data, train_transforms, test_transforms = get_datasets(cfg)
    train_loader, val_loader, _ = get_dataloaders(cfg, train_val_data, test_data, train_transforms, test_transforms)
    
    train(cfg, train_loader, val_loader)


if __name__ == '__main__':
    main()
