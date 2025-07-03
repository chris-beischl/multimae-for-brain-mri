from pathlib import Path
import os
import argparse
from typing import Union
from itertools import combinations

import torch
from pytorch_lightning.trainer import Trainer
import hydra
from omegaconf import DictConfig, open_dict
import pandas as pd

from util import init_trainer, wandblogger
from data.create_datasets import get_datasets, get_dataloaders
from config import load_config_store

load_config_store()

device = "cuda" if torch.cuda.is_available() else "cpu"


def reresolve_path(path: Union[str, Path]):
    if isinstance(path, str):
        path = Path(path)
    parts = list(path.parts)
    repo_name = "multimae-for-brain-mri"
    if repo_name in parts:
        path = Path(".").joinpath(*parts[parts.index(repo_name) + 1 :]).resolve()
    return path


def resolve_dataset_paths(cfg):
    variables_to_resolve = [
        "train_paths_json",
        "val_paths_json",
        "test_paths_json",
        "label_csv",
    ]

    for variable in variables_to_resolve:
        value = cfg["datasets"].get(variable, None)
        if value is not None:
            cfg["datasets"][variable] = reresolve_path(value)
    return cfg


def get_absolute_path(dest: Union[str, Path] = None, src: Union[str, Path] = None):
    # use current working directory if src is None
    src = Path.cwd() if src is None else src

    dest = dest if isinstance(dest, Path) else Path(dest)
    src = src if isinstance(src, Path) else Path(src)

    # get absolute paths as strings if paths are relative
    # we need paths as strings since this code was developed with Python 3.10
    # and thus Path.relative_to(...) doesn't support walk_up.
    # Hence this code uses os.path.relpath which requires strings not Path
    src = str(src.resolve())
    dest = str(dest.resolve())
    rel_path = os.path.relpath(dest, src)
    return Path(rel_path)


def get_test_loader(cfg, data_cfg=None, batch_size=None, mask_tasks=None):
    if data_cfg is None:
        data_cfg = cfg
    else:
        with hydra.initialize(version_base=None, config_path="config"):
            data_cfg = hydra.compose(config_name=data_cfg)

    # ensure data has the same shape
    data_cfg.datasets.combined_image = cfg.datasets.combined_image
    data_cfg.loader.num_workers = n_workers
    if batch_size is not None:
        data_cfg.loader.batch_size.test = batch_size

    print(data_cfg.shape_transforms)

    if (
        mask_tasks is not None
        and mask_tasks != [None]
        and mask_tasks != [[None]]
        and "ZeroOutChanneld" in data_cfg["shape_transforms"]
    ):
        data_cfg["shape_transforms"]["ZeroOutChanneld"]["keys"] = "images"
        print(cfg.datasets.sequences_to_use)
        tasks = list(cfg.datasets.sequences_to_use)
        channel_idx = [tasks.index(task) for task in mask_tasks]
        print(channel_idx)
        data_cfg["shape_transforms"]["ZeroOutChanneld"]["channel_idx"] = channel_idx

    # load test_data
    train_val_data, test_data, train_transforms, test_transforms = get_datasets(
        data_cfg
    )
    _, _, test_loader = get_dataloaders(
        data_cfg, train_val_data, test_data, train_transforms, test_transforms
    )

    return test_loader


def test(base, exclude, test_path, checkpoint_name, sliding_window, test_loader):
    base.set_test_type(exclude=exclude, checkpoint_name=checkpoint_name)

    mask_ratio = {task: 0.0 for task in base.input_tasks}

    if isinstance(exclude, str):
        mask_ratio[exclude] = 1.0
    else:
        for e in exclude:
            mask_ratio[e] = 1.0

    base.model.full_masked_val = -1 
    base.model.leave_one_out = False
    base.model.deep_copy_batch = True 

    print(f"{mask_ratio=}")
    base.model.mask_ratio = mask_ratio
    trainer = Trainer(**trainer_opts)
    trainer.test(base, test_loader)

    exclude_str = base.test_exclude
    
    test_path.mkdir(parents=True, exist_ok=True)
    for task, task_module in base.task_modules.items():
        filename = f"{'sw-' if sliding_window else ''}sample-results-{task}-{exclude_str}.csv"
        results_file = test_path.joinpath(filename)
        print(f"Saving {task} sample results at {results_file}")
        pd.DataFrame(task_module.test_results).to_csv(results_file) 

    filename = f"{'sw-' if sliding_window else ''}results-{exclude_str}.csv"
    results_file = test_path.joinpath(filename)
    print(f"Saving results at {results_file}")
    pd.DataFrame(base.test_results).to_csv(results_file)

if __name__ == "__main__":
    # argparse: experiment path and checkpoint file:
    parser = argparse.ArgumentParser(description="Evaluation")
    parser.add_argument(
        "--name",
        "-n",
        type=str,
        required=True,
        help="Name of experiment in checkpoints folder",
    )
    parser.add_argument(
        "--checkpoint",
        "-c",
        type=str,
        help="Name of checkpoint file",
        default="best_model.ckpt",
    )
    parser.add_argument(
        "--data-cfg",
        "-d",
        type=str,
        required=False,
        help="Name of data config",
        default=None,
    )
    parser.add_argument(
        "--batchsize", "-b", type=int, required=False, help="Batchsize", default=None
    )
    parser.add_argument(
        "--exclude",
        "-e",
        type=str,
        action="append",
        required=False,
        help="Which modality to exclude. ALL will exclude all once and once None.",
        default=[],
    )
    parser.add_argument(
        "--exclude-type",
        "-t",
        type=str,
        required=False,
        help="Can be single or multi. Single runs each exclude task seprrately, multi does all of them at once.",
        default="single",
    )
    parser.add_argument(
        "--gpus",
        "-g",
        type=int,
        required=False,
        help="Number of GPUs to be used.",
        default=1,
    )
    # parser.add_argument('--sliding-window', '-s', type=bool, required=False, help='Activate sliding window evaluation.', default=False)
    parser.add_argument(
        "--sliding-window",
        "-s",
        action="store_true",
        required=False,
        help="Activate sliding window evaluation.",
        default=False,
    )
    parser.add_argument(
        "--sliding-window-overlap",
        required=False,
        help="Activate sliding window evaluation.",
        default=0.0,
        type=float,
    )
    parser.add_argument(
        "--num-workers",
        "-w",
        type=int,
        required=False,
        help="Number of dataloader worker.",
        default=0,
    )

    args = parser.parse_args()
    experiment_name = args.name
    checkpoint = args.checkpoint
    data_cfg = args.data_cfg
    batch_size = args.batchsize
    exclude = args.exclude
    if exclude == []:
        exclude.append(None)
    exclude_type = args.exclude_type
    n_gpus = args.gpus
    sliding_window = args.sliding_window
    sliding_window_overlap = args.sliding_window_overlap
    n_workers = args.num_workers

    # strip .ckpt
    if checkpoint.endswith(".ckpt"):
        checkpoint = checkpoint[:-5]

    experiment_path = Path(experiment_name)
    # this is so convoluted, but this way we ensure that experiment path is relative,
    # which is necessary for hydra to instantiate!
    experiment_path = get_absolute_path(experiment_path)
    checkpoint_file = experiment_path.joinpath("checkpoints", f"{checkpoint}.ckpt")
    test_path = experiment_path.joinpath("test", checkpoint)

    print(f"{f' settings ':=^80}")
    indent = 20
    print(f"{'Experiment Path:':<{indent}}{experiment_path}")
    print(f"{'Checkpoint File:':<{indent}}{checkpoint_file}")
    print(f"{'Test Path:':<{indent}}{test_path}")
    print(f"{'Data Config Name:':<{indent}}{data_cfg}")
    print(f"{'Use Sliding Window:':<{indent}}{sliding_window}")
    print(f"{'SW Overlap:':<{indent}}{sliding_window_overlap}")
    print(f"{'Exclude Tasks:':<{indent}}{exclude}")
    print(f"{'Exclude Type:':<{indent}}{exclude_type}")
    print(f"{'Number of GPUs:':<{indent}}{n_gpus}")
    print(f"{'Number of Workers:':<{indent}}{n_workers}")
    print("=" * 80)

    with hydra.initialize(version_base=None, config_path=str(experiment_path)):
        cfg = hydra.compose(config_name="config.yaml")

    cfg = resolve_dataset_paths(cfg)
    seg_type = cfg.datasets.get("seg_type", "seg")
    input_tasks = cfg.model.model_params.get("input_tasks")
    output_tasks = cfg.model.model_params.get("output_tasks")
    seg_channels = cfg.model.model_params.get("num_seg_classes", 3)
    img_size = cfg.model.model_params.get("img_size")

    new_output_tasks = [] 
    for i, task in enumerate(output_tasks): 
        if isinstance(task, str): 
            new_output_tasks.append(task)
        else: 
            new_output_tasks.append(list(task.keys())[0])
    output_tasks = new_output_tasks



    # ensure no masking is applied:
    cfg.model.model_params.mask_ratio = 0.0
    cfg.model.model_params.use_dirichlet = False

    if sliding_window:
        with open_dict(cfg):
            cfg["transforms"]["sliding_window"] = DictConfig(
                {
                    "seg_type": seg_type,
                    "seg_channels": seg_channels,
                    "input_tasks": input_tasks,
                    "output_tasks": output_tasks,
                    "patch_size": img_size,
                    "overlap": sliding_window_overlap,
                    "offset": 0,
                    "device": "cuda",
                }
            )

    # if data_cfg is None:
    #     data_cfg = cfg
    # else:
    #     with hydra.initialize(version_base=None, config_path='config'):
    #         data_cfg = hydra.compose(config_name=data_cfg)

    # # ensure data has the same shape
    # data_cfg.datasets.combined_image = cfg.datasets.combined_image
    # data_cfg.loader.num_workers = n_workers
    # if batch_size is not None:
    #     data_cfg.loader.batch_size.test = batch_size

    # # load test_data
    # train_val_data, test_data, train_transforms, test_transforms = get_datasets(data_cfg)
    # _, _, test_loader = get_dataloaders(
    #     data_cfg, train_val_data, test_data, train_transforms, test_transforms
    # )

    with open_dict(cfg):
        cfg["testing"]["test_stage"] = True

    print(f"{cfg.testing}")

    base = init_trainer(cfg)

    if exclude == ["ALL"]:
        exclude = base.input_tasks + [None]
        print(f"Exclude ALL: set exclude to: {exclude}")
    if exclude == ["ALL_COMB"]:
        exclude_type = "All_COMB"
        a = base.input_tasks
        res = [list(combinations(a, r)) for r in range(1, len(a))]
        res = [list(sublist) for g in res for sublist in g]
        exclude = res + [[None]]

    trainer_opts = {
        "accelerator": "gpu" if cfg.general.gpus else "cpu",
        "devices": n_gpus,
        "strategy": "ddp" if n_gpus > 1 else None,
    }

    if cfg.general.log_wandb:
        logger = wandblogger(cfg, cfg.general.log_pth)
        trainer_opts["logger"] = logger

    base.load_model_checkpoints(checkpoint_file)

    if exclude_type == "All_COMB":
        print(f"eclude all combinations: {exclude}")
        for mask_tasks in exclude:
            print(f"{f' exclude {mask_tasks} ':=^80}")
            test_loader = get_test_loader(
                cfg, data_cfg, batch_size, mask_tasks=mask_tasks
            )
            test(
                base,
                exclude=mask_tasks,
                test_path=test_path,
                checkpoint_name=checkpoint,
                sliding_window=sliding_window,
                test_loader=test_loader,
            )
    elif exclude_type == "single":
        for task in exclude:
            print(f"{f' exclude {task} ':=^80}")
            test_loader = get_test_loader(cfg, data_cfg, batch_size, mask_tasks=[task])
            test(
                base,
                exclude=[task],
                test_path=test_path,
                checkpoint_name=checkpoint,
                sliding_window=sliding_window,
                test_loader=test_loader,
            )
    elif exclude_type == "multi":
        print(f"{f' exclude {exclude} ':=^80}")
        test_loader = get_test_loader(
            cfg, data_cfg, batch_size, mask_tasks=exclude_type
        )
        test(
            base,
            exclude=exclude,
            test_path=test_path,
            checkpoint_name=checkpoint,
            sliding_window=sliding_window,
            test_loader=test_loader,
        )
    else:
        raise NotImplementedError
