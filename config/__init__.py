from pathlib import Path

import yaml
from easydict import EasyDict
from enum import Enum
from pathlib import Path
from hydra.core.config_store import ConfigStore
from dataclasses import dataclass, field
from omegaconf import MISSING
from typing import Any, List, Optional, Union


@dataclass
class GeneralConfig:
    train: bool = True
    test: bool = False
    gpus: int = 0
    log_wandb: bool = False
    seed: int = 0
    log_pth: Path = Path("./logs")
    run_id: Optional[str] = None


# @dataclass
# class WandbConfig:
#     project: str = MISSING
#     entity: str = MISSING
#     group: str = MISSING
#     tags: List[str] = field(default_factory=list)
#     notes: str = ""
#     name: str = MISSING
#     log_model: bool = False
#     id: str = MISSING
#     save_dir: Optional[Path] = None

@dataclass
class TransformConfig:
    # tf_library: TransformLibrary = TransformLibrary.torchio
    train: dict[str, Any] = field(default_factory=dict)
    test: dict[str, Any] = field(default_factory=dict)

@dataclass
class DataConfig:
    train_paths_json: Path = MISSING
    val_paths_json: Path = MISSING
    test_paths_json: Path = MISSING
    lookup_paths_json: Optional[Path] = None #for threshold computation
    label_csv: Path = MISSING
    label_name: str = "disease"
    disease_order: Path = MISSING
    disease_book: Path = MISSING
    cache_dir: Optional[Path] = None
    cached_dataset: bool = False
    sequences_to_use: List[str] = field(default_factory=lambda: ["t1c", "fla", "seg"])
    
# @dataclass
# class SplitConfig:
#     precomputed_splits: Optional[Path] = None
#     train: Optional[Union[int, float]] = None
#     cross_val: Optional[int] = 5

@dataclass
class LoaderConfig:
    num_workers: int = 8
    batch_size: dict[str, Union[int,str]] = field(default_factory=lambda: {"train": 10, "test": 10})
    shuffle: dict[str, bool] = field(default_factory=lambda: {"train": True, "test": False})
    # stratified_batch: bool = True


class MetricNames(Enum):
    none = 0
    mcc = 1
    auroc = 2
    accuracy = 3
    f1 = 4

@dataclass
class ModelConfig:
    checkpoint: Optional[Path] = None
    resnet_depth: int = 34
    resnet_kwargs: dict[str, Any] = field(default_factory=dict)
    text_encoder: Optional[str] = None
    feature_dim: int = 768 # d_model in original
    dropout: float = 0.1
    attribute_set_size: int = 1
    H: int = 4
    N: int = 4

    n_input_channels: int = 3
    num_target_classes: List[int] = field(default_factory=lambda: [1])
    num_tabular_features: int = 0
    additional_args: dict[str, Any] = field(default_factory=dict)

@dataclass
class LossConfig:
    loss_instances: dict[str, Any] = MISSING
    loss_weights: Optional[List[float]] = None
    repeat_inputs: bool = False

@dataclass
class MonitorConfig:
    monitor: str = "loss/val"
    frequency: int = 1

@dataclass
class TrainParamsConfig:
    num_epochs: int = MISSING
    grad_acc_steps: int = 1
    continue_epoch: Optional[Union[int,str]] = None
    continue_fold: int = 0
    continue_ckpt: Optional[Path] = None
    ckpt_frequency: int = 50
    overfit: Optional[int] = None
    loss: LossConfig = field(default_factory=LossConfig)
    optimizer: dict[str, Any] = MISSING
    scheduler: Optional[dict[str, Any]] = None
    monitoring: MonitorConfig = field(default_factory=MonitorConfig)
    early_stopping: Optional[dict[str, Any]] = None
    train_stages: Optional[dict[str, Any]] = None
    additional_args: dict[str, Any] = field(default_factory=dict)
    # placeholder attributes to be set later
    len_train_loader: Optional[int] = None
    len_val_loader: Optional[int] = None
    fold: Optional[int] = None
    
@dataclass
class TestParamsConfig:
    test_epoch: Optional[int] = None
    use_adaptive_thresholds: bool = False
    per_label_thresholds_path: Optional[Path] = None


@dataclass
class Config:
    name: str = MISSING
    general: GeneralConfig = field(default_factory=GeneralConfig)
    datasets: DataConfig = field(default_factory=DataConfig)
    # split: SplitConfig = field(default_factory=SplitConfig)
    loader: LoaderConfig = field(default_factory=LoaderConfig)
    transforms: TransformConfig = field(default_factory=TransformConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainParamsConfig = field(default_factory=TrainParamsConfig)
    # wandb: WandbConfig = field(default_factory=WandbConfig)
    metrics: dict[str, Any] = field(default_factory=dict)
    testing: TestParamsConfig = field(default_factory=TestParamsConfig)
    
    
def load_config_store():
    configstore = ConfigStore.instance()
    configstore.store(name="base_config", node=Config)

