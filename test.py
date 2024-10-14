import hydra
import wandb
from pathlib import Path   
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor

from config import Config, load_config_store
from data import get_datasets, get_dataloaders
from util import init_experiment, wandblogger, MultiMAETrainer

load_config_store()

def test(cfg, test_loader):
    
    base = MultiMAETrainer(cfg)
    trainer_opts = {
        "accelerator": "gpu" if cfg.general.gpus else "cpu",
        "devices": 1 if cfg.general.gpus else None, # test on one device
        ##"logger": False # just write on csv (maybe improve later & do with wandb)
    }
    if cfg.general.log_wandb:
        logger = wandblogger(cfg, cfg.general.log_pth)
        trainer_opts["logger"] = logger

    try:
        if str(cfg.testing.test_epoch).isdigit():
            ckpt_name = f"epoch={cfg.testing.test_epoch}.ckpt"
        else:
            ckpt_name = f"best_model.ckpt"
        load_path = cfg.general.log_pth / "checkpoints" / ckpt_name
        base = MultiMAETrainer.load_from_checkpoint(
            load_path,
            cfg=cfg
        )
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        load_path = None

    trainer = Trainer(**trainer_opts)
    return trainer.test(base, test_loader,ckpt_path=load_path)

@hydra.main(version_base=None, config_path=str(Path.cwd() / "config"))
def main(cfg: Config) -> None:

    cfg = init_experiment(cfg)
    train_val_data, test_data, train_transforms, test_transforms = get_datasets(cfg)
    _, _, test_loader = get_dataloaders(cfg, train_val_data, test_data, train_transforms, test_transforms)
    
    test(cfg, test_loader)


if __name__ == '__main__':
    main()