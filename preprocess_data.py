from pathlib import Path
import hydra 

import monai.transforms
import torch
import monai
from monai import transforms
import numpy as np
import json 
from omegaconf import OmegaConf
import argparse
from tqdm import tqdm

from util import init_experiment
from train import get_datasets

def compute_deterministic_transforms(default_tarnsform_list, transform_list):
    has_randomizable_transforms = False
    n_non_randomizable_transforms = 0
    for transform in transform_list: 
        if hasattr(transform, "randomize"): 
            has_randomizable_transforms = True
            break
        else: 
            n_non_randomizable_transforms += 1
    
    if has_randomizable_transforms:
        deterministic_transform_list = [*default_tarnsform_list[:-3], *transform_list[:n_non_randomizable_transforms]]
        nondeterministic_transform_list = [*transform_list[n_non_randomizable_transforms:], *default_tarnsform_list[-3:]]
    else: 
        deterministic_transform_list = [*default_tarnsform_list[:-3], *transform_list, *default_tarnsform_list[-3:]]
        nondeterministic_transform_list = []
        
    print(f"Train transforms has randomizable transforms: {has_randomizable_transforms}")
    print(f"deterministic_transform_list contains {len(deterministic_transform_list)} transforms")
    print(f"nondeterministic_transform_list contains {len(nondeterministic_transform_list)} transforms")

    return deterministic_transform_list, nondeterministic_transform_list, n_non_randomizable_transforms

def store_dataset(dataset, preprocessed_dir):
    paths = [] 
    for data in tqdm(dataset):
        dataset_name = data['dataset']
        patient_id = data['patient_id']
        # print(patient_id) 
        # Path(preprocessed_dir).joinpath(dataset_name).joinpath(patient_id).mkdir(parents=True, exist_ok=True)
        patient_dir = Path(preprocessed_dir).joinpath(patient_id)
        # print(patient_dir)
        patient_dir.mkdir(parents=True, exist_ok=True)
        non_tensor_keys = []
        for key, value in data.items(): 
            # print(f"{key}: {type(value)}")
            if isinstance(value, torch.Tensor): 
                # store as memmap file 
                value = value.numpy()
                # np.save(Path(preprocessed_dir).joinpath(dataset_name).joinpath(f"{patient_id}/{key}.npy"), value)
                np.save(patient_dir.joinpath(f"{key}.npy"), value)
            else: 
                non_tensor_keys.append(key)
        # store dict with non-tensor keys as .pt file 
        misc_dict = {key: data[key] for key in non_tensor_keys}
        # torch.save(misc_dict, Path(preprocessed_dir).joinpath(dataset_name).joinpath(f"{patient_id}/misc.pt"))
        torch.save(misc_dict, patient_dir.joinpath(f"misc.pt"))
        # paths.append(Path(preprocessed_dir).joinpath(dataset_name).joinpath(patient_id).as_posix())
        paths.append(patient_dir.as_posix())
    return paths

def main(config_name, preprocessed_dir, preprocessed_name, datasets_to_preprocess = ['train', 'val', 'test']) -> None:
    print(f"preprocessed_dir: {preprocessed_dir}")
    print(f"preprocessed_name: {preprocessed_name}")
    print(f"datasets_to_preprocess: {datasets_to_preprocess}")

    with hydra.initialize(version_base=None, config_path="config"): 
        cfg = hydra.compose(config_name=config_name)    
    cfg = init_experiment(cfg)
    train_transform_list = []
    
    
    for name, options in cfg.transforms.train.items():    
        print(name, options)
        train_transform_list.append(getattr(transforms, name)(**options))

    test_transform_list = []
    for name, options in cfg.transforms.test.items():
        test_transform_list.append(getattr(transforms, name)(**options))  # empty if no test transforms given

    norm_transform_list = [] 
    for name, options in cfg.transforms.get("norm", {}).items(): 
        norm_transform_list.append(getattr(transforms, name)(**options))

    # if no normalization is given, default to NormalizeIntensityd
    if not norm_transform_list: 
        print(f"norm_transformation: defaulting to NormalizeIntensityd")
        norm_transform_list = [transforms.NormalizeIntensityd(keys="images", channel_wise=True, nonzero=True)]
    print(f"norm_transform_list: {norm_transform_list}")     

    # Define transforms
    keys = ["images", "seg"] if "seg" in cfg.datasets.sequences_to_use else ["images"]
    modalities = [x for x in cfg.datasets.sequences_to_use if x != "seg"]
    default_transforms = [
        transforms.LoadImaged(keys=["images","seg","seg_aurora"],image_only=False,ensure_channel_first=True,allow_missing_keys=True),
        # do label mapping and unite under "seg" key
        transforms.MapLabelValued(keys="seg",orig_labels=[0,1,2,4],target_labels=[0,1,2,3],allow_missing_keys=True),
        transforms.MapLabelValued(keys="seg_aurora",orig_labels=[0,1,2],target_labels=[0,2,3],allow_missing_keys=True),
        transforms.Lambda(func=lambda data: {k.replace("_aurora",""):v for k,v in data.items()}),
        transforms.Orientationd(keys=keys, axcodes="RAS"),
        *norm_transform_list,
        transforms.EnsureTyped(keys=keys,dtype=np.float32),
        transforms.ToTensord(keys=keys),
        transforms.SplitDimd(keys="images",output_postfixes=modalities,dim=0,update_meta=True),
        transforms.DeleteItemsd(keys=["images","images_meta_dict"]),
        transforms.Lambda(func=lambda data: {k.replace("images_",""):v for k,v in data.items()}),
    ]

    # prepare transforms, check if randomizable transforms are present
    deterministic_train_transform_list, nondeterministic_train_transform_list, n_non_randomizable_train_transforms = compute_deterministic_transforms(default_transforms, train_transform_list)
    deterministic_test_transform_list, nondeterministic_test_transform_list, n_non_randomizable_test_transforms = compute_deterministic_transforms(default_transforms, test_transform_list)
    
    applied_train_transform_list = OmegaConf.create(dict(list(cfg.transforms.train.items())[:n_non_randomizable_train_transforms]))
    applied_test_transform_list = OmegaConf.create(dict(list(cfg.transforms.test.items())[:n_non_randomizable_test_transforms]))
    leftover_train_transform_list = OmegaConf.create(dict(list(cfg.transforms.train.items())[n_non_randomizable_train_transforms:]))
    leftover_test_transform_list = OmegaConf.create(dict(list(cfg.transforms.test.items())[n_non_randomizable_test_transforms:]))
    print(f"applied train transforms: {applied_train_transform_list}")
    print(f"applied test transforms: {applied_test_transform_list}")
    print(f"leftover_train_transforms: {leftover_train_transform_list}")
    print(f"leftover_test_transforms: {leftover_test_transform_list}")
 
    # setup directories: 
    datasets_path = Path(preprocessed_dir).joinpath(preprocessed_name)
    datasets_path.mkdir(exist_ok=True)
    for dataset_type in datasets_to_preprocess: 
        dataset_path = datasets_path.joinpath(dataset_type)
        dataset_path.mkdir(exist_ok=True)
        
    # get datasets to process 
    train_val_data, test_data, _, _ = get_datasets(cfg)
    for dataset_type in datasets_to_preprocess: 
        dataset_path = Path(datasets_path).joinpath(dataset_type)
        dataset_path.mkdir(exist_ok=True)
        
        data_transforms = None
        if dataset_type == "train":
            data = train_val_data[0]
            data_transforms = transforms.Compose(deterministic_train_transform_list)
        elif dataset_type == "val": 
            data = train_val_data[1]
            data_transforms = transforms.Compose(deterministic_train_transform_list)
        elif dataset_type == "test":
            data = test_data[0]
            data_transforms = transforms.Compose(deterministic_test_transform_list)
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}") 
        
        dataset = monai.data.Dataset(data=data, transform=data_transforms)
        
        paths = store_dataset(dataset, dataset_path)

        with open(Path(datasets_path).joinpath(f"{dataset_type}_paths.json"), "w") as f: 
            json.dump(paths, f)
    
    # save applied and leftover transforms     
    if "train" in datasets_to_preprocess or "val" in datasets_to_preprocess: 
        OmegaConf.save(applied_train_transform_list, Path(datasets_path).joinpath("applied_train_transforms.yaml"))
        OmegaConf.save(leftover_train_transform_list, Path(datasets_path).joinpath("leftover_train_transforms.yaml"))
    if "test" in datasets_to_preprocess: 
        OmegaConf.save(applied_test_transform_list, Path(datasets_path).joinpath("applied_test_transforms.yaml"))
        OmegaConf.save(leftover_test_transform_list, Path(datasets_path).joinpath("leftover_test_transforms.yaml"))  

if __name__ == '__main__':
    preprocessed_dir = "datasets/preprocessed"
    # preprocessed_name = "brats_mini"
    datasets_to_preprocess = ['train', 'val', 'test']
    # config_name = "debug_config_96_brats_mini"
    
    # parse arguments: 
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-name", "-c", type=str, required=True)
    parser.add_argument("--preprocessed_dir", "-d", type=str, default=preprocessed_dir)
    parser.add_argument("--preprocessed_name", "-n", type=str)
    parser.add_argument("--datasets_to_preprocess", "-s", type=str, nargs="+", default=datasets_to_preprocess)
    
    args = parser.parse_args()
    config_name = args.config_name
    preprocessed_dir = args.preprocessed_dir
    preprocessed_name = args.preprocessed_name
    datasets_to_preprocess = args.datasets_to_preprocess 
    
    if preprocessed_name is None: 
        preprocessed_name = config_name
    
    # print parsed arguments:
    print(f"config_name: {config_name}")
    print(f"preprocessed_dir: {preprocessed_dir}")
    print(f"preprocessed_name: {preprocessed_name}")
    print(f"datasets_to_preprocess: {datasets_to_preprocess}")
    
    main(config_name, preprocessed_dir, preprocessed_name, datasets_to_preprocess)
