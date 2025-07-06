import json
from pathlib import Path
import math
import random
from typing import Union, Literal

import numpy as np
import pandas as pd

from monai.data import Dataset, PersistentDataset, CacheDataset, list_data_collate
from monai.data.utils import no_collation
from torch.utils.data import DataLoader

import data.transforms as transforms

bratsmets_sequence_mapper = {
    "fla": "t2f",
    "t1": "t1n",
    "t1c": "t1c",
    "t2": "t2w",
}

def get_patient_dict(path: str, cfg, df, label_key="disease"):
    patient = Path(path)
    parts = patient.parts
    dataset = parts[-3]
    patient_id = parts[-2]
    
    images = []
    for seq_name in cfg.datasets.sequences_to_use:
        if seq_name not in ["seg", "synthseg", "synthseg_coarse"]:
            try:
                imgs = list(
                    filter(
                        lambda x: not x.parts[-1].startswith("."),
                        list(patient.glob(f"*{seq_name}.nii.gz")),
                    )
                )
                if len(imgs) > 1:
                    imgs = list(filter(lambda x: "sri" in str(x), imgs))
                images.append(str(imgs[0]))
            except:
                try:
                    seq_name = bratsmets_sequence_mapper[seq_name]
                    imgs = list(
                        filter(
                            lambda x: not x.parts[-1].startswith("."),
                            list(patient.glob(f"*{seq_name}.nii.gz")),
                        )
                    )
                    if len(imgs) > 1:
                        imgs = list(filter(lambda x: "sri" in str(x), imgs))
                    images.append(str(imgs[0]))
                except:
                    if seq_name == "fla" or seq_name == "t2f":
                        seq_name = "flair"
                    imgs = list(
                        filter(
                            lambda x: not x.parts[-1].startswith("."),
                            list(patient.glob(f"*{seq_name}.nii.gz")),
                        )
                    )
                    if len(imgs) > 1:
                        imgs = list(filter(lambda x: "sri" in str(x), imgs))
                    images.append(str(imgs[0]))

    patient_dict = {"dataset": dataset, "patient_id": patient_id, "images": images}
    if "seg" in cfg.datasets.sequences_to_use:
        if "seg_type" not in cfg.datasets or cfg.datasets.seg_type == "seg":
            seg = list(
                # hot fix since some ucsf files have multiple segmentation maps, 
                # those that contain "-original" are to be ignored, since the 
                # seg mask is not integer. 
                filter(
                    lambda x: not x.parts[-1].startswith(".")
                    and ("synthseg" not in str(x))
                    and ("ucsf-" not in str(x) or "-original" not in str(x)),
                    list(patient.glob(f"*seg*")),
                )
            )
            if len(seg) > 1:
                imgs = list(filter(lambda x: ("sri" in str(x)), seg))
            seg = seg[0]
            if "aurora" in path.lower():
                patient_dict["seg_aurora"] = str(seg)
            else:
                patient_dict["seg"] = str(seg)
        elif cfg.datasets.seg_type == "synthseg_coarse":
            seg = list(
                filter(
                    lambda x: not x.parts[-1].startswith(".") and ("coarse" in str(x)),
                    list(patient.glob(f"*synthseg*")),
                )
            )
            patient_dict["seg"] = str(seg[0])
        elif cfg.datasets.seg_type == "snythseg":
            seg = list(
                filter(
                    lambda x: not x.parts[-1].startswith(".")
                    and ("coarse" not in str(x)),
                    list(patient.glob(f"*synthseg*")),
                )
            )
            patient_dict["seg"] = str(seg[0])
        else:
            raise ValueError(f"Unknown synthseg_type: {cfg.datasets.synthseg_type}")

    # some patients need to be skipped according to df
    try:
        label = df.loc[patient_id][label_key]
        if isinstance(label, pd.Series): 
            label = label.iloc[0]
        patient_dict["label"] = label
    except KeyError:
        # try aurora naming convention
        patient_id = parts[-1] + "_" + parts[-2]
        patient_dict["patient_id"] = patient_id
        label = df.loc[patient_id][label_key]
        if isinstance(label, pd.Series): 
            label = label.iloc[0]
        patient_dict['label'] = label
    return patient_dict


def get_datasets(
    cfg,
):
    """
    Assuming folder structure:

    data_path / CTs
    """
    print("Creating datasets...")
    train_paths = cfg.datasets.train_paths_json.expanduser().resolve()
    print(f"Train paths: {train_paths}")
    with open(train_paths, "r") as f:
        train_patients = json.load(f)
    val_paths = cfg.datasets.val_paths_json.expanduser().resolve()
    with open(val_paths, "r") as f:
        val_patients = json.load(f)
    test_paths = cfg.datasets.test_paths_json.expanduser().resolve()
    with open(test_paths, "r") as f:
        test_patients = json.load(f)

    #
    df = pd.read_csv(cfg.datasets.label_csv.expanduser().resolve())
    df = df.set_index("Patient")

    # Construct dataset as a list(dict) containing relevant MRI sequences
    train_data = []
    train_labels = []
    
    # label_map = {'glioma': 0, 'metastasis': 1}
    label_name = cfg.datasets.get("label_name", "gbm_vs_met")
    for patient in train_patients:
        try:
            patient_dict = get_patient_dict(patient, cfg, df, label_key=label_name)
        except Exception as e:
            continue
        if math.isnan(patient_dict['label']): 
            continue
        patient_dict['label'] = patient_dict['label']
        train_data.append(patient_dict)

    val_data = []
    for patient in val_patients:
        try:
            patient_dict = get_patient_dict(patient, cfg, df, label_key=label_name)
        except Exception as e:
            continue
        if math.isnan(patient_dict['label']): 
            continue
        patient_dict['label'] = patient_dict['label']
        val_data.append(patient_dict)

    test_data = []
    for patient in test_patients:
        try:
            patient_dict = get_patient_dict(patient, cfg, df, label_key=label_name)
        except Exception as e:
            continue
        if math.isnan(patient_dict['label']): 
            continue
        patient_dict['label'] = patient_dict['label']
        test_data.append(patient_dict)

    # Read transforms from config that are applied during training and validation
    train_transform_list = []
    for name, options in cfg.transforms.train.items():
        print(name, options)
        train_transform_list.append(getattr(transforms, name)(**options))

    # Read transforms from config that are applied during testing
    test_transform_list = []
    for name, options in cfg.transforms.test.items():
        test_transform_list.append(
            getattr(transforms, name)(**options)
        )  # empty if no test transforms given

    # Read normalization transforms from config
    norm_transform_list = []
    for name, options in cfg.transforms.get("norm", {}).items():
        norm_transform_list.append(getattr(transforms, name)(**options))

    # Read shape transforms from config that are applied at the beginning of 
    # the pipeline to all datasets 
    shape_transform_list = []
    for name, options in cfg.transforms.get("shape", {}).items():
        shape_transform_list.append(getattr(transforms, name)(**options))

    # Define transforms
    keys = ["images"]
    if "seg" in cfg.datasets.sequences_to_use:
        keys.append("seg")
    if cfg.datasets.combined_seg:
        keys.append(cfg.datasets.combined_seg_key)
    modalities = [
        x
        for x in cfg.datasets.sequences_to_use
        if x not in ["seg", "synthseg", "synthseg_coarse"]
    ]

    print("modalities: ", modalities)

    if cfg.datasets.use_orientation_transform:
        orientation_transform = [transforms.Orientationd(keys=keys, axcodes="RAS")]
    else:
        orientation_transform = []

    # preparing the transformations that are used on the segmentation maps
    # only necessary if standard segmenation maps are used, transforms are
    # implicitly applied to synthseg
    if "seg_type" not in cfg.datasets or cfg.datasets.seg_type == "seg":
        seg_transforms = [
            transforms.MapLabelValued(
                keys="seg",
                orig_labels=[0, 1, 2, 4],
                target_labels=[0, 1, 2, 3],
                allow_missing_keys=True,
            ),
            transforms.MapLabelValued(
                keys="seg_aurora",
                orig_labels=[0, 1, 2],
                target_labels=[0, 2, 3],
                allow_missing_keys=True,
            ),
            transforms.Lambda(
                func=lambda data: {k.replace("_aurora", ""): v for k, v in data.items()}
            ),
        ]
    else:
        seg_transforms = []

    # Compose the data loading transforms
    loading_transforms = [
        transforms.LoadImaged(
            keys=["images", "seg", "seg_aurora", "synthseg", "synthseg_coarse"],
            image_only=False,
            ensure_channel_first=True,
            allow_missing_keys=True,
        ),
        *seg_transforms,
        *orientation_transform,
        transforms.EnsureTyped(keys=keys, dtype=np.float32),
        transforms.ToTensord(keys=keys),
    ]

    # Transformations applied at the end of the pipeline
    cleanup_transforms = [
        transforms.SplitDimd(
            keys="images", output_postfixes=modalities, dim=0, update_meta=True
        ),
        transforms.DeleteItemsd(keys=["images",]),
        transforms.Lambda(
            func=lambda data: {k.replace("images_", ""): v for k, v in data.items()}
        ),
    ]
    
    training_type = cfg.general.training_type
    if not isinstance(training_type, str): 
        training_type = training_type.name
    if "baseline" in training_type or cfg.datasets.get('combined_image', False) or cfg.transforms.sliding_window:
        cleanup_transforms = []

    # Compose the transforms applied during training and validation 
    train_transforms = transforms.Compose(
        [
            *loading_transforms,
            *shape_transform_list,
            *train_transform_list,
            *norm_transform_list,
            *cleanup_transforms,
        ]
    )

    # Compose the transforms applied during testing
    test_transforms = transforms.Compose(
        [
            *loading_transforms,
            *shape_transform_list,
            *test_transform_list,
            *norm_transform_list,
            *cleanup_transforms,
        ]
    )

    return (train_data, val_data), (test_data, None), train_transforms, test_transforms


def read_splits(train_data, splits):
    train_split = []
    # train_events = []
    val_split = []
    for patient in train_data:
        if patient["patient_id"] in splits["train"]:
            train_split.append(patient)
            # train_events.append(patient["labels"][0])
        elif patient["patient_id"] in splits["val"]:
            val_split.append(patient)
        else:
            continue
    return (train_split, val_split)


def get_dataloaders(cfg, train_val_split, test_data, train_transforms, test_transforms):

    train_data, val_data = train_val_split
    test_data, _ = test_data

    balanced_oversample = cfg.datasets.get('balanced_oversample', None)
    if balanced_oversample is not None: 
        print(f"Do balanced resampling with mode {balanced_oversample}")
        train_label = [x['label'] for x in train_data] 
        train_data = balanced_sample(train_data, train_label, mode=balanced_oversample)

    # Only for debugging / statistics
    train_label = np.array([x['label'] for x in train_data])
    val_label = np.array([x['label'] for x in val_data])
    test_label = np.array([x['label'] for x in test_data])
    # count the number of unique labels in the training set
    unique_labels, counts = np.unique(train_label, return_counts=True)
    print(f"\nLabels in training set:")
    print("Label \tCount")
    for i, label in enumerate(unique_labels):
        print(f" {label}  \t{counts[i]}")
    unique_labels, counts = np.unique(val_label, return_counts=True)
    print(f"\nLabels in validation set:")
    print("Label \tCount")
    for i, label in enumerate(unique_labels):
        print(f" {label}  \t{counts[i]}")
    unique_labels, counts = np.unique(test_label, return_counts=True)
    print(f"\nLabels in test set:")
    print("Label \tCount")
    for i, label in enumerate(unique_labels):
        print(f" {label}  \t{counts[i]}")

    # define datasets
    if cfg.datasets.cache_dir:
        cache = cfg.datasets.cache_dir.expanduser().resolve()
        cache = cache / cfg.general.run_id
        [
            dir.mkdir(parents=True, exist_ok=True)
            for dir in [cache, cache / "train", cache / "val", cache / "test"]
        ]

        print(f"Using persistent dataset cached in {cache}")
        train_dataset = PersistentDataset(
            data=train_data, transform=train_transforms, cache_dir=cache / "train"
        )
        val_dataset = PersistentDataset(
            data=val_data, transform=test_transforms, cache_dir=cache / "val"
        )
        test_dataset = PersistentDataset(
            data=test_data, transform=test_transforms, cache_dir=cache / "test"
        )
    elif cfg.datasets.cached_dataset:
        print(f"Using cached dataset")
        cache_train = float(cfg.general.train)
        print(f"Train cache rate: {cache_train}")
        train_dataset = CacheDataset(
            data=train_data,
            transform=train_transforms,
            cache_rate=cache_train,
            num_workers=cfg.loader.num_workers,
            progress=True,
        )
        val_dataset = CacheDataset(
            data=val_data,
            transform=test_transforms,
            cache_rate=cache_train,
            num_workers=cfg.loader.num_workers,
            progress=True,
        )
        cache_test = float(not cfg.general.train)
        test_dataset = CacheDataset(
            data=test_data,
            transform=test_transforms,
            cache_rate=cache_test,
            num_workers=cfg.loader.num_workers,
        )
    else:
        train_dataset = Dataset(data=train_data, transform=train_transforms)
        val_dataset = Dataset(data=val_data, transform=test_transforms)
        test_dataset = Dataset(data=test_data, transform=test_transforms)

    # define dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.loader.batch_size.train,
        num_workers=cfg.loader.num_workers,
        collate_fn=list_data_collate,
        shuffle=cfg.loader.shuffle.train,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.loader.batch_size.test,
        num_workers=cfg.loader.num_workers,
        collate_fn=list_data_collate,
        shuffle=cfg.loader.shuffle.test,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.loader.batch_size.test,
        num_workers=cfg.loader.num_workers,
        collate_fn=list_data_collate,
        shuffle=cfg.loader.shuffle.test,
    )

    print("#" * 45 + " DataLoaders created " + "#" * 45)
    print(
        f"Training images: {len(train_dataset)}",
        f"Validation images: {len(val_dataset)}",
        f"Test images: {len(test_dataset)}",
        sep="\n",
    )

    return train_loader, val_loader, test_loader

def oversample(input: list, k: int): 
    n_input = len(input)
    n_full_oversample = k // n_input
    n_additional_sample = k % n_input
    return input * n_full_oversample + random.sample(input, n_additional_sample)

def balanced_sample(input: list, labels: list, mode: Union[Literal['min', 'max', 'eq'], int] = 'min'): 
    sample_size = len(input)
    label_classes = list(set(labels))
    n_classes = len(label_classes)

    class_samples = {label: [] for label in label_classes}
    for sample, label in zip(input, labels): 
        class_samples[label].append(sample)
    
    class_sizes = {label: len(samples) for label, samples in class_samples.items()}
    
    if mode == 'eq': 
        mode = sample_size
    
    if mode == 'min': 
        samples_per_class = [min(list(class_sizes.values())) for _ in range(n_classes)]
    elif mode == 'max': 
        samples_per_class = [max(list(class_sizes.values())) for _ in range(n_classes)]
    elif isinstance(mode, int): 
        samples_per_class = [mode // n_classes for _ in range(n_classes)]
        for idx in range(mode % n_classes): 
            samples_per_class[idx] += 1 
    else: 
        raise NotImplementedError

    output = [] 
    for idx, (label, samples) in enumerate(class_samples.items()): 
        output += oversample(samples, k=samples_per_class[idx])
    return output
