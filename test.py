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
        # "num_sanity_val_steps": 0, 
    }
    if cfg.general.log_wandb:
        logger = wandblogger(cfg, cfg.general.log_pth)
        trainer_opts["logger"] = logger

    
    # if str(cfg.testing.test_epoch).isdigit():
    #     ckpt_name = f"epoch={cfg.testing.test_epoch}.ckpt"
    # else:
    #     ckpt_name = f"best_model.ckpt"
    # load_path = cfg.general.log_pth / "checkpoints" / ckpt_name
    # base = MultiMAETrainer.better_load_model_checkpoints(
    #     load_path,
    #     cfg=cfg
    # )
    
    # if cfg.model.pretrain_path:
        # base.better_load_model_checkpoints(cfg.model.pretrain_path, cfg.model.pretrain_input_adapters, cfg.model.pretrain_output_adapters)

    if "checkpoint_path" in cfg.testing and cfg.testing.checkpoint_path is not None: 
        load_path = cfg.testing.checkpoint_path
    elif "pretrain_path" in cfg.model and cfg.model.pretrain_path is not None: 
        load_path = cfg.model.pretrain_path
    else:
        raise FileNotFoundError()
    
    base.load_model_checkpoints(load_path)
    
    trainer = Trainer(**trainer_opts)
    # return trainer.test(base, test_loader,ckpt_path=load_path)
    return trainer.test(base, test_loader)

@hydra.main(version_base=None, config_path=str(Path.cwd() / "config"))
def main(cfg: Config) -> None:

    cfg = init_experiment(cfg)
    train_val_data, test_data, train_transforms, test_transforms = get_datasets(cfg)
    _, _, test_loader = get_dataloaders(cfg, train_val_data, test_data, train_transforms, test_transforms)
    
    test(cfg, test_loader)


if __name__ == '__main__':
    main()