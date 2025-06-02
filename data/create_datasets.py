import json
from pathlib import Path

# from typing import List, Optional, Tuple, Union
import numpy as np
import pandas as pd

# from math import ceil
# from sklearn.model_selection import train_test_split  # , KFold, StratifiedKFold
# from sklearn.preprocessing import LabelEncoder
from monai.data import Dataset, PersistentDataset, CacheDataset, list_data_collate
# from .transforms import LoadPreprocessedData, CombineSegmentation, ExtractLargestTumor
from monai.data.utils import no_collation
import data.transforms as transforms
from torch.utils.data import DataLoader
# from torch import tensor, zeros, load as torch_load, from_numpy as torch_from_numpy
import os
import math
import random
from typing import Union, Literal

# from pytorch_lightning.trainer.supporters import CombinedLoader

bratsmets_sequence_mapper = {
    "fla": "t2f",
    "t1": "t1n",
    "t1c": "t1c",
    "t2": "t2w",
}


def get_patient_dict(path: str, cfg, df, label_key="disease"):
    # disease_book = ["glioma", "meningioma", "metastasis"]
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

    # images = [
    #     str(list(patient.glob(f"*{seq_name}.nii.gz"))[0])
    #     for seq_name in cfg.datasets.sequences_to_use
    #     if seq_name != "seg"
    # ]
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

    # handle synthseg input:
    # print(f"get_patient_dict: Combined segmentation: {cfg.datasets.combined_seg}")
    if cfg.datasets.combined_seg:
        # print(f"get_patient_dict: Combined segmentation: {cfg.datasets.combined_seg}")
        # combined_seg_key: str = "synthseg_coarse":
        if cfg.datasets.combined_seg_key == "synthseg":
            # print("handling synthseg")
            synthseg = list(
                filter(
                    lambda x: not x.parts[-1].startswith(".")
                    and ("coarse" not in str(x)),
                    list(patient.glob(f"*synthseg*")),
                )
            )
            if len(synthseg) > 1:
                imgs = list(filter(lambda x: "sri" in str(x), synthseg))
            synthseg = synthseg[0]
            patient_dict["synthseg"] = str(synthseg)
        elif cfg.datasets.combined_seg_key == "synthseg_coarse":
            # print("handling synthseg_coarse")
            synthseg_coarse = list(
                filter(
                    lambda x: not x.parts[-1].startswith(".") and ("coarse" in str(x)),
                    list(patient.glob(f"*synthseg*")),
                )
            )
            # print(f"synthseg_coarse: {synthseg_coarse}")
            if len(synthseg_coarse) > 1:
                imgs = list(filter(lambda x: "sri" in str(x), synthseg_coarse))
            synthseg_coarse = synthseg_coarse[0]
            patient_dict["synthseg_coarse"] = str(synthseg_coarse)

    # some patients need to be skipped according to df
    try:
        label = df.loc[patient_id][label_key]
        if isinstance(label, pd.Series): 
            label = label.iloc[0]
        patient_dict["label"] = label
        # labels = [int(disease_order.index(disease)) for disease in df.loc[patient_id][label_key].split(",")]
        # patient_dict["label"] = zeros(len(disease_order)).scatter_(dim=0, index=tensor(labels).long(), value=1)
    except KeyError:
        # try aurora naming convention
        patient_id = parts[-1] + "_" + parts[-2]
        patient_dict["patient_id"] = patient_id
        label = df.loc[patient_id][label_key]
        if isinstance(label, pd.Series): 
            label = label.iloc[0]
        patient_dict['label'] = label
        # labels = [int(disease_order.index(disease)) for disease in df.loc[patient_id][label_key].split(",")]
        # patient_dict["label"] = zeros(len(disease_order)).scatter_(dim=0, index=tensor(labels).long(), value=1)
    return patient_dict


def get_datasets(
    cfg,
):
    """
    Assuming folder structure:

    data_path / CTs
    """

    if cfg.datasets.preprocessed_dataset:
        return get_preprocessed_datasets(cfg)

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
    # labels
    df = pd.read_csv(cfg.datasets.label_csv.expanduser().resolve())
    df = df.set_index("Patient")
    # label_key = cfg.datasets.label_name if "label_name" in cfg.datasets else "disease"
    # # label_lookup = cfg.datasets.label_lookup[label_key]
    # df = df.dropna(subset=[label_key])
    # if "disease_order" in cfg.datasets and cfg.datasets.disease_order is not None:
    #     disease_order = json.load(open(cfg.datasets.disease_order.expanduser().resolve(),"r"))
    # else: 
    #     disease_order = ["glioma", "metastasis"]
    # num_labels = len(disease_order)

    # Construct dataset as a list(dict) containing relevant MRI sequences
    train_data = []
    train_labels = []
    
    # label_map = {'glioma': 0, 'metastasis': 1}
    label_name = cfg.datasets.get("label_name", "gbm_vs_met")
    for patient in train_patients:
        try:
            patient_dict = get_patient_dict(patient, cfg, df, label_key=label_name)
        except Exception as e:
            # print(f"Train Patient {patient} had an exception {e}")
            continue
        if math.isnan(patient_dict['label']): 
            continue
        # print(f"{math.isnan(patient_dict['label'])=}")
        patient_dict['label'] = patient_dict['label']
        train_data.append(patient_dict)

    val_data = []
    for patient in val_patients:
        try:
            patient_dict = get_patient_dict(patient, cfg, df, label_key=label_name)
        except Exception as e:
            # print(f"Val Patient {patient} had an exception {e}")
            continue
        if math.isnan(patient_dict['label']): 
            continue
        patient_dict['label'] = patient_dict['label']
        val_data.append(patient_dict)

    test_data = []
    for patient in test_patients:
        try:
            patient_dict = get_patient_dict(patient, cfg, df, label_key=label_name)
            # print(f"Test Patient without exception: {patient}")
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

    # if no normalization is given, default to NormalizeIntensityd
    # Unsure if this is a good idea! 
    # if not norm_transform_list:
    #     print(f"norm_transformation: defaulting to NormalizeIntensityd")
    #     norm_transform_list = [
    #         transforms.NormalizeIntensityd(
    #             keys="images", channel_wise=True, nonzero=True
    #         )
    #     ]
    # print(f"norm_transform_list: {norm_transform_list}")

    # Define transforms
    # keys = ["images", "seg"] if "seg" in cfg.datasets.sequences_to_use else ["images"]
    # modalities = [x for x in cfg.datasets.sequences_to_use if x != "seg"]
    keys = ["images"]
    if "seg" in cfg.datasets.sequences_to_use:
        keys.append("seg")
    if cfg.datasets.combined_seg:
        keys.append(cfg.datasets.combined_seg_key)
    # if "synthseg" in cfg.datasets.sequences_to_use:
    #     keys.append("synthseg")
    # if "synthseg_coarse" in cfg.datasets.sequences_to_use:
    #     keys.append("synthseg_coarse")
    modalities = [
        x
        for x in cfg.datasets.sequences_to_use
        if x not in ["seg", "synthseg", "synthseg_coarse"]
    ]

    print("modalities: ", modalities)

    # If orientation transform is used
    # Is made optional since during testing it did not influence the performance and takes a lot of time
    if cfg.datasets.use_orientation_transform:
        orientation_transform = [transforms.Orientationd(keys=keys, axcodes="RAS")]
    else:
        orientation_transform = []

    # If combined segmentation is used (i.e. original segmentation + synthseg)
    if cfg.datasets.combined_seg:
        print(f"Combined segmentation: {cfg.datasets.combined_seg}")
        print(f"Combining segmentation maps under key: {cfg.datasets.combined_seg_key}")
        seg_key = cfg.datasets.combined_seg_key
        seg_shift = cfg.datasets.combined_seg_shift
        combined_seg_transforms = [
            transforms.CombineSegmentation(
                keys=["seg", seg_key],
                a_key=seg_key,
                b_key="seg",
                result_key="seg",
                b_key_shift=seg_shift,
            ),
            transforms.DeleteItemsd(keys=[seg_key]),
        ]
    else:
        combined_seg_transforms = []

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
        # transforms.EnsureTyped(keys=['images'], dtype=np.float32),
        transforms.ToTensord(keys=keys),
        *combined_seg_transforms,
    ]

    # Transformations applied at the end of the pipeline
    cleanup_transforms = [
        transforms.SplitDimd(
            keys="images", output_postfixes=modalities, dim=0, update_meta=True
        ),
        transforms.DeleteItemsd(keys=["images",]),# "images_meta_dict"]),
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
            # *norm_transform_list,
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
            # *norm_transform_list,
            *test_transform_list,
            *norm_transform_list,
            *cleanup_transforms,
        ]
    )

    return (train_data, val_data), (test_data, None), train_transforms, test_transforms




def get_preprocessed_datasets(
    cfg,
):
    print("Loading preprocessed datasets...")

    train_paths = cfg.datasets.train_paths_json.expanduser().resolve()
    with open(train_paths, "r") as f:
        train_data = json.load(f)
    val_paths = cfg.datasets.val_paths_json.expanduser().resolve()
    with open(val_paths, "r") as f:
        val_data = json.load(f)
    test_paths = cfg.datasets.test_paths_json.expanduser().resolve()
    with open(test_paths, "r") as f:
        test_data = json.load(f)

    # Read transforms
    train_transform_list = []
    for name, options in cfg.transforms.train.items():
        print(name, options)
        train_transform_list.append(getattr(transforms, name)(**options))

    test_transform_list = []
    for name, options in cfg.transforms.test.items():
        test_transform_list.append(
            getattr(transforms, name)(**options)
        )  # empty if no test transforms given

    # Define transforms
    # keys = ["images", "seg"] if "seg" in cfg.datasets.sequences_to_use else ["images"]
    # modalities = [x for x in cfg.datasets.sequences_to_use if x != "seg"]
    keys = ["images"]
    if "seg" in cfg.datasets.sequences_to_use:
        keys.append("seg")
    if "synthseg" in cfg.datasets.sequences_to_use:
        keys.append("synthseg")
    if "synthseg_coarse" in cfg.datasets.sequences_to_use:
        keys.append("synthseg_coarse")
    modalities = [
        x
        for x in cfg.datasets.sequences_to_use
        if x not in ["seg", "synthseg", "synthseg_coarse"]
    ]

    print("modalities: ", modalities)

    mmap_transform = transforms.LoadPreprocessedData()

    default_transforms = [
        transforms.SplitDimd(
            keys="images", output_postfixes=modalities, dim=0, update_meta=True
        ),
        transforms.DeleteItemsd(keys=["images", "images_meta_dict"]),
        transforms.Lambda(
            func=lambda data: {k.replace("images_", ""): v for k, v in data.items()}
        ),
        # ])
    ]

    if train_transform_list:
        train_transforms = transforms.Compose(
            [mmap_transform, *train_transform_list, *default_transforms]
        )
    else:
        train_transforms = transforms.Compose([mmap_transform])

    if test_transform_list:
        test_transforms = transforms.Compose(
            [mmap_transform, *test_transform_list, *default_transforms]
        )
    else:
        test_transforms = transforms.Compose([mmap_transform])

    # train_transforms = transforms.Compose(
    #     [mmap_transform, *train_transform_list, *default_transforms]
    # )
    # test_transforms = transforms.Compose(
    #     [mmap_transform, *test_transform_list, *default_transforms]
    # )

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
    # print(f"Unique labels in training set: {unique_labels}, counts: {counts}")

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
        # lookup_dataset = PersistentDataset(
        #     data=lookup_data, transform=test_transforms, cache_dir=cache / "train"
        # )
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
        # maybe no need to keep test in cache during training
        cache_test = float(not cfg.general.train)
        test_dataset = CacheDataset(
            data=test_data,
            transform=test_transforms,
            cache_rate=cache_test,
            num_workers=cfg.loader.num_workers,
        )
        # lookup_dataset = CacheDataset(data=lookup_data, transform=test_transforms, cache_rate=cache_test, num_workers=cfg.loader.num_workers)
    else:
        train_dataset = Dataset(data=train_data, transform=train_transforms)
        val_dataset = Dataset(data=val_data, transform=test_transforms)
        test_dataset = Dataset(data=test_data, transform=test_transforms)
        # lookup_dataset = Dataset(data=lookup_data, transform=test_transforms)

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
    # lookup_loader = DataLoader(
    #     lookup_dataset,
    #     batch_size=cfg.loader.batch_size.test,
    #     num_workers=cfg.loader.num_workers,
    #     collate_fn=list_data_collate,
    #     shuffle=cfg.loader.shuffle.test,
    # )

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
        # print(f"sample {samples_per_class[idx]} instances of class {label}")
    return output
