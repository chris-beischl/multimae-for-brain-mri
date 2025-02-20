import hydra
from omegaconf import OmegaConf
import os
from pathlib import Path
from typing import List, Union
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import numpy as np
from typing import Literal
import json

from util import init_experiment, MultiMAETrainer
from train import get_datasets, get_dataloaders
from models.multimae3d import create_multimae, unshuffle_patches, unpatchify, rearrange

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

def load_cfg(config_name: str = "config", config_path: str = "../config"):
    if isinstance(config_path, Path):
        config_path = str(config_path)
    with hydra.initialize(version_base=None, config_path=config_path):
        cfg = hydra.compose(config_name=config_name)
    # cfg = init_experiment(cfg)
    return cfg

def get_sequences_to_use(cfg): 
    return cfg.datasets.sequences_to_use

def load_experiment(experiment_path, checkpoint_name):
    cfg = load_cfg(config_path=experiment_path)
    checkpoint_path = os.path.join(experiment_path, "checkpoints", checkpoint_name)
    if not os.path.exists(checkpoint_path):
        raise ValueError(f"Checkpoint path {checkpoint_path} does not exist.")
    return cfg, checkpoint_path


def load_loaders(cfg, path: Union[str, dict] = None, labels: str = None, batch_size: int = None):
# def load_loaders(cfg, single: bool = False, path: str = None, on_workstation: bool = False, batch_size: int = None):
    root_dir = Path("..")
    # if single: 
    #     path_data = root_dir.joinpath(Path("datasets/paths_brats_single.json"))
    # # else:
    # #     path_data = root_dir.joinpath(Path("datasets/bratsmets_mini_paths.json"))
    # elif path is not None: 
    #     path_data = root_dir.joinpath(Path(path))
    # print(f"{path_data=}")
    if path is not None: 
        if isinstance(path, dict): 
            cfg.datasets.train_paths_json = Path(root_dir.joinpath(path['train']))
            cfg.datasets.val_paths_json = Path(root_dir.joinpath(path['val']))
            cfg.datasets.test_paths_json = Path(root_dir.joinpath(path['test']))
        else: 
            cfg.datasets.train_paths_json = Path(root_dir.joinpath(path))
            cfg.datasets.val_paths_json = Path(root_dir.joinpath(path))
            cfg.datasets.test_paths_json = Path(root_dir.joinpath(path))
    else:    
        cfg.datasets.train_paths_json = Path(root_dir.joinpath(cfg.datasets.train_paths_json))
        cfg.datasets.val_paths_json = Path(root_dir.joinpath(cfg.datasets.val_paths_json))
        cfg.datasets.test_paths_json = Path(root_dir.joinpath(cfg.datasets.test_paths_json))
    # if on_workstation: 
    #     cfg.datasets.label_csv = Path(root_dir.joinpath("datasets/labels_all.csv"))
    # else:
    
    if labels is not None: 
        cfg.datasets.label_csv = Path(root_dir.joinpath(labels))
    else:
        cfg.datasets.label_csv = Path(root_dir.joinpath(cfg.datasets.label_csv))
    cfg.datasets.cached_dataset = False
   
    if "disease_order" in cfg.datasets and cfg.datasets.disease_order is not None: 
        cfg.datasets.disease_order = Path(root_dir.joinpath(cfg.datasets.disease_order))
    
    if batch_size is not None: 
        cfg.loader.batch_size.train = batch_size
        cfg.loader.batch_size.test = batch_size

    print(cfg.datasets)
    train_val_data, test_data, train_transforms, test_transforms = get_datasets(cfg)
    train_loader, val_loader, test_loader = get_dataloaders(
        cfg, train_val_data, test_data, train_transforms, test_transforms
    )
    return train_loader, val_loader, test_loader

def load_batch(loader, device="cpu"): 
    batch = next(iter(loader))
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(device)
    return batch

def load_trainer_model(
    cfg,
    checkpoint_path,
    load_input_adapters: List[str] = None,
    load_output_adapters: List[str] = None,
    device="cpu",
):
    trainer = MultiMAETrainer(cfg)
    trainer.load_model_checkpoints(
        checkpoint_path,
        load_input_adapters=load_input_adapters,
        load_output_adapters=load_output_adapters,
    )
    return trainer.to(device)

CONVERSIONS = [
    ("/vol/miltank/datasets/glioma/glioma_public/", "/data/cerdur/glioma/"),
    ("/vol/miltank/projects/bratsmets/", "/data/cerdur/brats-mets/"), 
    ("/vol/miltank/datasets/AURORA/", "/data/cerdur/aurora/Data/Aurora_Data/"), 
]

def convert_paths_file(path, to: Literal["workstation", "cluster"] = "workstation", target_path: str = None): 
    assert to in ["workstation", "cluster"], f"'to' argument must be either 'workstation' or 'cluster'! Is '{to}'."
    fr, to = (0, 1) if to =="workstation" else (1, 0)
    
    with open(path, 'r') as f: 
        paths_buffer = json.load(f)
        
    new_paths = []
    for path in paths_buffer:
        for conv in CONVERSIONS: 
            if path.startswith(conv[fr]): 
                path = path.replace(conv[fr], conv[to])
                break
        new_paths.append(path)
   
    target_path = target_path if target_path is not None else path
   
    with open(target_path, 'w') as f: 
        json.dump(new_paths, )