import hydra
import wandb
from pathlib import Path   
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor

from config import Config, load_config_store
from data import get_datasets, get_dataloaders
from util import init_experiment, wandblogger, create_model, TrainingBase

load_config_store()

def train(cfg, train_loader, val_loaders):
    image_encoder, text_encoder, tokenizer, fuseModule, unibrain = create_model(cfg)

    base = TrainingBase(cfg, image_encoder, text_encoder, tokenizer, fuseModule, unibrain)
    trainer_opts = {
        "max_epochs": cfg.training.num_epochs,
        "log_every_n_steps": 1,
        "logger": False,
        "accelerator": "gpu" if cfg.general.gpus else "cpu",
        "devices": cfg.general.gpus  if cfg.general.gpus else None, 
        "strategy": "ddp" if cfg.general.gpus > 1 else None,
        "check_val_every_n_epoch": cfg.training.monitoring.frequency,
        "accumulate_grad_batches": cfg.training.grad_acc_steps,
        "callbacks": [],
        "num_sanity_val_steps": 0
        ##"logger": False # just write on csv (maybe improve later & do with wandb)
    }
    if cfg.general.log_wandb:
        logger = wandblogger(cfg, cfg.general.log_pth)
        trainer_opts["logger"] = logger

    if cfg.training.early_stopping is not None:
        trainer_opts["callbacks"].append(EarlyStopping(**cfg.training.early_stopping))

    log_path = cfg.general.log_pth
    trainer_opts["callbacks"].extend(
        [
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
                filename="{epoch}",
                verbose=True,
                every_n_epochs=cfg.training.ckpt_frequency,
                save_top_k=-1,
            ),
            *([LearningRateMonitor(logging_interval="epoch")] if cfg.general.log_wandb else []),
        ]
    )

    trainer = Trainer(**trainer_opts)
    return trainer.fit(base, train_loader, val_loaders)

@hydra.main(version_base=None, config_path=str(Path.cwd() / "config"))
def main(cfg: Config) -> None:

    cfg = init_experiment(cfg)
    train_val_data, test_data, train_transforms, test_transforms = get_datasets(cfg)
    train_loaders, val_loaders, _ = get_dataloaders(cfg, train_val_data, test_data, train_transforms, test_transforms)
    
    train(cfg, train_loaders, val_loaders)


if __name__ == '__main__':
    main()