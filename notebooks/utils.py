import hydra
from omegaconf import OmegaConf
import os
from pathlib import Path
from typing import List, Union, Literal
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import numpy as npd
import json
import pandas as pd

# from util import init_experiment, MultiMAETrainer
from train import get_datasets, get_dataloaders
from models.multimae3d import create_multimae, unshuffle_patches, unpatchify, rearrange
# from util.setup_functions import init_trainer

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# ok this is a really ugly fix but I can't be bothered to fix it properly rn, I want to go home
def load_cfg(config_name: str = "config", config_path: str = "../config", not_called_from_notebook: bool = False):
    if isinstance(config_path, Path):
        config_path = str(config_path)
    # print absolute path: 
    if not_called_from_notebook:
        config_path = os.path.join("..", config_path)
    with hydra.initialize(version_base=None, config_path=config_path):
        cfg = hydra.compose(config_name=config_name)
    # cfg = init_experiment(cfg)
    return cfg


def get_sequences_to_use(cfg):
    return cfg.datasets.sequences_to_use


def load_experiment(experiment_path, checkpoint_name, not_called_from_notebook: bool = False):
    abs_experiment_path = os.path.abspath(experiment_path)
    print(abs_experiment_path)
    cfg = load_cfg(config_path=experiment_path, not_called_from_notebook=not_called_from_notebook)
    # print absolute path: 
    checkpoint_path = os.path.join(experiment_path, "checkpoints", checkpoint_name)
    if not os.path.exists(checkpoint_path):
        raise ValueError(f"Checkpoint path {checkpoint_path} does not exist.")
    return cfg, checkpoint_path


def load_loaders(
    cfg, path: Union[str, dict] = None, labels: str = None, batch_size: int = None, root_dir: str = None
):
    # def load_loaders(cfg, single: bool = False, path: str = None, on_workstation: bool = False, batch_size: int = None):
    root_dir = Path("..") if root_dir is None else Path(root_dir)
    # if single:
    #     path_data = root_dir.joinpath(Path("datasets/paths_brats_single.json"))
    # # else:
    # #     path_data = root_dir.joinpath(Path("datasets/bratsmets_mini_paths.json"))
    # elif path is not None:
    #     path_data = root_dir.joinpath(Path(path))
    # print(f"{path_data=}")
    if path is not None:
        if isinstance(path, dict):
            cfg.datasets.train_paths_json = Path(root_dir.joinpath(path["train"]))
            cfg.datasets.val_paths_json = Path(root_dir.joinpath(path["val"]))
            cfg.datasets.test_paths_json = Path(root_dir.joinpath(path["test"]))
        else:
            cfg.datasets.train_paths_json = Path(root_dir.joinpath(path))
            cfg.datasets.val_paths_json = Path(root_dir.joinpath(path))
            cfg.datasets.test_paths_json = Path(root_dir.joinpath(path))
    else:
        cfg.datasets.train_paths_json = Path(
            root_dir.joinpath(cfg.datasets.train_paths_json)
        )
        cfg.datasets.val_paths_json = Path(
            root_dir.joinpath(cfg.datasets.val_paths_json)
        )
        cfg.datasets.test_paths_json = Path(
            root_dir.joinpath(cfg.datasets.test_paths_json)
        )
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
    # print(test_transforms.transforms)
    print('train_transforms:')
    for t in train_transforms.transforms:
        print(t)
    print('test_transforms:')
    for t in test_transforms.transforms:
        print(t)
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
    from util.setup_functions import init_trainer

    trainer = init_trainer(cfg)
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


def convert_paths_file(
    path, to: Literal["workstation", "cluster"] = "workstation", target_path: str = None
):
    assert to in [
        "workstation",
        "cluster",
    ], f"'to' argument must be either 'workstation' or 'cluster'! Is '{to}'."
    fr, to = (0, 1) if to == "workstation" else (1, 0)

    with open(path, "r") as f:
        paths_buffer = json.load(f)

    new_paths = []
    for data_path in paths_buffer:
        for conv in CONVERSIONS:
            if data_path.startswith(conv[fr]):
                data_path = data_path.replace(conv[fr], conv[to])
                break
        new_paths.append(data_path)

    target_path = target_path if target_path is not None else path
    
    print(target_path)
    with open(target_path, "w") as f:
        json.dump(
            new_paths, f, 
        )


def visualize(
    batch=None,
    pred=None,
    sample_idx: int = 0,
    mode: Literal["vertical", "horizontal"] = "horizontal",
    input_tasks: List[str] = None,
    output_tasks: List[str] = None,
    slice: int = None,
    seg_key: str = None,
    label_remapper = None, 
    reconstructed_name: str = "reconstructed_patches"
):
    has_batch = batch is not None
    has_pred = pred is not None
    batch_uses_images = False
    if has_batch and 'images' in batch.keys():
        batch_uses_images = True
        if input_tasks is None or len(input_tasks) != batch['images'].shape[-4]:
            raise ValueError(
                f"Batch has {batch['images'].shape[1]} images, but input_tasks is {input_tasks}"
            )
    select_uses_images = ('images' in pred['selected_patches'].keys()) if pred is not None else False 
    pred_uses_images = ('images' in pred['reconstructed_patches'].keys()) if pred is not None else False 
    # if has_pred and 'images' in pred['selected_patches'].keys(): 
    #     pred_uses_images = True
    #     if output_tasks is None or len(output_tasks) != pred['selected_patches']['images'].shape[-4]:
    #         raise ValueError(
    #             f"Pred has {pred['selected_patches']['images'].shape[-4]} images, but output_tasks is {output_tasks}"
    #         )

    if not has_batch and not has_pred:
        raise ValueError("Either batch or pred must be provided")

    # if an input batch is provided we use the input tasks from the batch
    # else: we use the pred selected patches keys
    if has_batch:
        if input_tasks is None:
            input_tasks = ["t1", "t1c", "t2", "fla", "seg"]
            input_tasks = [t for t in input_tasks if t in batch.keys()]
    else:
        input_tasks = []
    # if a pred is provided we use the pred selected patches keys to determine. 
    # both input and output tasks. 
    # It overwrites the batch input_tasks. 
    # If no pred is provided, there are no output tasks.  
    if has_pred:
        if output_tasks is None:
            output_tasks = ["t1", "t1c", "t2", "fla", "seg"]
            output_tasks = [
                t for t in output_tasks if t in pred[reconstructed_name].keys()
            ]
        input_tasks = ["t1", "t1c", "t2", "fla", "seg"] if input_tasks is None else input_tasks
        input_tasks = [t for t in input_tasks if t in pred["selected_patches"].keys()] if not pred_uses_images else input_tasks
    else:
        output_tasks = []
    
    
    # compute all tasks to visualize by combining input and output tasks 
    # without duplicates
    all_tasks = input_tasks + [t for t in output_tasks if t not in input_tasks]

    # if batch is provided, we add one row / column for the input tasks
    # if pred is available, we add two rows / columns, one for the selected 
    # patches and one for the reconstructed patches.
    n_images_per_task = 2 * has_pred + 1 * has_batch

    # two visualization modes: 
    if mode == "horizontal":
        x_elem = len(all_tasks)
        y_elem = n_images_per_task
    elif mode == "vertical":
        x_elem = n_images_per_task
        y_elem = len(all_tasks)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # if batch is provided, we use the batch size to determine the number of slices
    # else: we use the pred selected patches shape
    if has_batch:
        if batch_uses_images: 
            n_slices = batch["images"].shape[-1]
        else:
            n_slices = batch[input_tasks[0]].shape[-1]
    else:
        n_slices = pred["selected_patches"][
            list(pred["selected_patches"].keys())[0]
        ].shape[-1]

    # if no slice is specified, we use the middle slice
    if slice is None: 
       slice = n_slices // 2
    elif isinstance(slice, float):
        assert 0 <= slice <= 1, f"Slice must be between 0 and 1. Is {slice}."
        slice = int(slice * n_slices)
    else: 
        assert isinstance(slice, int), f"Slice must be an int or a float. Is {slice}."
        # assert 0 <= slice < n_slices, f"Slice must be between 0 and {n_slices - 1}. Is {slice}."
        # if slice is provided, we use the slice modulo the number of slices
        # to avoid out of bounds errors
        slice = slice % n_slices
    fig, axs = plt.subplots(y_elem, x_elem, figsize=(5 * x_elem, 5 * y_elem), squeeze=False)

    # iterate over all tasks: 
    for i, task in enumerate(all_tasks):
        # if the task is in the input tasks, we plot the input
        if task in input_tasks:
            # if batch is provided, we plot the input image
            if has_batch:
                # if only one image is provided per task, axis cannot be 
                # accessed by 2d index. 
                ax = axs[i, 0] if mode == "vertical" else axs[0, i]
                # if n_images_per_task > 1:
                # else:
                #     ax = axs[i]
                
                # load image
                if task == seg_key: 
                    img = batch[task][sample_idx]
                else: 
                    if batch_uses_images:
                        img = batch['images'][sample_idx, input_tasks.index(task), ...]
                    else: 
                        img = batch[task][sample_idx, 0]
                
                # determine vmin and vmax for the image
                vmin, vmax = -1, 1
                # vmin, vmax = None, None
                
                # if the task is a segmentation task, we set the vmin and vmax
                # to the number of classes
                if task == seg_key:
                    vmin = 0
                    img = label_remapper(img[None, ...])[0] if label_remapper is not None else img[0]
                    vmax = img.max().item()
                img_slice = img[ ..., slice].detach().cpu().numpy()
                ax.set_ylabel(task)
                ax.imshow(img_slice, cmap="viridis", vmin=vmin, vmax=vmax)
                ax.set_title(f"{task} input")

            # if it is a input task and pred is provided, render the selected 
            # patches
            if has_pred:
                # we don't need to check if only one image is provided per task, 
                # because using pred will always lead to at least two images 
                # per task (selected and reconstructed)
                ax = (
                    axs[i, 1 * has_batch]
                    if mode == "vertical"
                    else axs[1 * has_batch, i]
                )
                if pred_uses_images:
                    img = pred["selected_patches"]['images'][sample_idx, input_tasks.index(task)][None, ...]
                    # img = batch['images'][sample_idx, input_tasks.index(task), ...]
                else: 
                    # img = batch[task][sample_idx, 0]
                    img = pred["selected_patches"][task][sample_idx]
                vmin, vmax = -1, 1
                # vmin, vmax = None, None

                # if the task is a segmentation task, we set the vmin and vmax
                # to the number of classes
                if task == seg_key:
                    if img.shape[-4] > 1 and label_remapper is not None: 
                        # img = img.sigmoid() > 0.5
                        img = label_remapper(img[None, ...])
                    # img = torch.argmax(img, dim=-4, keepdim=True)
                    vmin = 0
                    # vmax = pred[reconstructed_name][task].shape[-4] - 1
                    vmax = pred[reconstructed_name][task].shape[-4]
                img_slice = img[0, ..., slice].detach().cpu().numpy()
                ax.set_ylabel(task)
                ax.imshow(img_slice, cmap="viridis", vmin=vmin, vmax=vmax)
                ax.set_title(f"{task} selected patches")

        # if the task is in the output tasks, we plot the reconstructed patches
        # if pred is provided, we plot the reconstructed patches
        if task in output_tasks:
            # we don't need to check if only one image is provided per task, 
            # because using pred will always lead to at least two images 
            # per task (selected and reconstructed) 
            ax = (
                axs[i, 1 + 1 * has_batch]
                if mode == "vertical"
                else axs[1 + 1 * has_batch, i]
            )
            if pred_uses_images:
                img = pred[reconstructed_name]['images'][sample_idx, output_tasks.index(task)][None, ...]
                # img = batch['images'][sample_idx, input_tasks.index(task), ...]
            else: 
                # img = batch[task][sample_idx, 0]
                img = pred[reconstructed_name][task][sample_idx]
            # img = pred[reconstructed_name][task][sample_idx]
            vmin, vmax = -1, 1
            # vmin, vmax = None, None
            
            # if image is segmentation, and multilabel, we need to remap
            # the labels to the default labels. 
            # Otherwise we set the vmin and vmax to the number of classes. 
            cmap = "viridis"
            if task == seg_key:
                vmin = 0
                if label_remapper is not None: 
                    img = img[None, ...]
                    img = img.sigmoid() > 0.5
                    img = label_remapper(img)
                    vmax = img.max()
                else:
                    vmax = img.shape[-4] - 1
                    img = torch.argmax(img, dim=-4, keepdim=True)
                if vmax > 5: 
                    cmap = 'tab20b'
            img_slice = img[0, ..., slice].detach().cpu().numpy()
            ax.set_ylabel(task)
            ax.imshow(img_slice, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(f"{task} reconstruction")

    plt.tight_layout()
    return fig

# =============================================================================
# Dataframe loader
# 

def load_test_results(path, checkpoint_name): 
    path = Path(path) if isinstance(path, str) else path
    test_path = path.joinpath('test')
    available_dirs = [file_or_dir.parts[-1] for file_or_dir in test_path.iterdir() if file_or_dir.is_dir()]
    assert checkpoint_name in available_dirs, f"{checkpoint_name} is not in dir {test_path}, available are {available_dirs}"
    test_path = test_path.joinpath(checkpoint_name)
    results = {}
    for file in test_path.iterdir(): 
        if file.is_file() and file.suffix == '.csv': 
            with open(file, 'r') as f: 
                results[file.parts[-1][:-4]] = pd.read_csv(f, delimiter=',')
    print(f"loaded following files:")
    for name in results: 
        print(f"- {name}")
    return results

def get_loo_metrics(results, input_tasks, metrics): 
    dataframes = []
    columns = []
    for task in input_tasks: 
        df = results.get(f"sw-results-no-{task}", None)
        if df is None: 
            continue
        columns.append(task)
        df = df.loc[df['task'] == task].mean(numeric_only=True)
        dataframes.append(df)
    result_df = pd.concat(dataframes, axis=1)
    result_df.columns = columns
    result_df = result_df.drop(['Unnamed: 0', 'batch_idx'], axis=0)
    result_df = result_df.loc[metrics]
    return result_df

def get_recon_loo_metrics(results): 
    input_tasks = ['images', 't1', 't1c', 't2', 'fla']
    metrics = ['ssim', 'psnr', 'mse']
    return get_loo_metrics(results, input_tasks, metrics)

def get_seg_loo_metrics(results): 
    input_tasks = ['seg']
    metrics = ['dice', 'dice-no-bg', 'mIoU', 'mIoU-no-bg']
    return get_loo_metrics(results, input_tasks, metrics)