from pathlib import Path

import yaml
from easydict import EasyDict
from enum import Enum
from pathlib import Path
from hydra.core.config_store import ConfigStore
from dataclasses import dataclass, field
from omegaconf import MISSING
from typing import Any, List, Optional, Union, Dict

class TrainingType(Enum):
    autoencoder = 0
    classifier = 1
    baseline_classifier = 2
    baseline_segmentation = 3
    segmentation = 4
    multilabel_segmentation = 5
    contrastive_autoencoder = 6
    multilabel_autoencoder = 7
    modular = 8

@dataclass
class TaskConfig: 
    type: Optional[List[dict[str, Any]]] = None

@dataclass
class GeneralConfig:
    train: bool = True
    test: bool = False
    gpus: int = 0
    log_wandb: bool = False
    seed: int = 0
    log_pth: Path = Path("./logs")
    run_id: Optional[str] = None
    training_type: TrainingType = TrainingType.autoencoder # training_type: str = "autoencoder"
    # tasks: Optional[TaskConfig] = None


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
    norm: dict[str, Any] = field(default_factory=dict)
    shape: dict[str, Any] = field(default_factory=dict)
    sliding_window: dict[str, Any] = field(default_factory=dict)

@dataclass
class DataConfig:
    train_paths_json: Path = MISSING
    val_paths_json: Path = MISSING
    test_paths_json: Path = MISSING
    # lookup_paths_json: Optional[Path] = None #for threshold computation
    label_csv: Optional[Path] = None # not necessary for MAE 
    label_name: str = "gbm_vs_met"
    # disease_order: Path = MISSING
    # disease_book: Path = MISSING
    cache_dir: Optional[Path] = None
    cached_dataset: bool = False
    preprocessed_dataset: bool = False
    use_orientation_transform: bool = True
    sequences_to_use: List[str] = field(default_factory=lambda: ["t1", "t1c","t2", "fla", "seg"])
    seg_type: str = "seg"
    combined_seg: bool = False
    combined_seg_key: str = "synthseg_coarse"
    combined_seg_shift: int = 60
    combined_image: bool = False
    balanced_oversample: Optional[Union['str', int]] = None
    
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


# class MetricNames(Enum):
#     none = 0
#     mcc = 1
#     auroc = 2
#     accuracy = 3
#     f1 = 4

@dataclass
class ModelConfig:
    pretrain_path: Optional[Path] = None
    pretrain_input_adapters: Optional[List[str]] = None
    pretrain_output_adapters: Optional[List[str]] = None
    only_masked_loss: bool = False
    model_name: str = "multimae" # placeholder for monai models
    model_params: dict[str, Any] = field(default_factory=dict)

@dataclass
class LossConfig:
    loss_instances: List[dict[str, Any]] = MISSING
    loss_weights: Optional[List[float]] = None
    repeat_inputs: bool = False

@dataclass
class MonitorConfig:
    monitor: str = "loss/val"
    frequency: int = 2 # also validation frequency

@dataclass
class TrainParamsConfig:
    num_epochs: int = MISSING
    grad_acc_steps: int = 1
    continue_epoch: Optional[Union[int,str]] = None
    ckpt_frequency: int = 50
    overfit: Optional[int] = None
    loss: LossConfig = field(default_factory=LossConfig)
    optimizer: dict[str, Any] = MISSING
    scheduler: Optional[dict[str, Any]] = None
    monitoring: MonitorConfig = field(default_factory=MonitorConfig)
    early_stopping: Optional[dict[str, Any]] = None
    log_images_every_nth_val: int = 1
    log_metrics_every_nth_val: int = 1  # Los every nth val
    additional_args: dict[str, Any] = field(default_factory=dict)
    # placeholder attributes to be set later
    # add gradient clipping
    gradient_clip_val: float = 0.0
    gradient_clip_algorithm: str ="norm"
    profiler: Optional[str] = None
    freeze_weights: Optional[List[str]] = None 
    tasks: Optional[TaskConfig] = None
    adversarial_eta: Optional[float] = 0.0
    
@dataclass
class TestParamsConfig:
    test_epoch: Optional[int] = None
    checkpoint_path: Optional[Path] = None
    test_stage: Optional[bool] = False
    # per_modality_masking: List[int] = field(default_factory=[0,0,0,0,0])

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

