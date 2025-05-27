from pathlib import Path
from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig
from numpy.random import seed as npseed
from random import seed as rseed
from torch import manual_seed, load
from monai.utils.misc import set_determinism
from omegaconf.listconfig import ListConfig
from omegaconf.dictconfig import DictConfig
from typing import Literal

# from transformers import AutoModel, BertTokenizer
from pytorch_lightning.loggers import WandbLogger
# from models import UniBrain, beforeFuse, ModelRes


import wandb.util

# from data import get_datasets, get_dataloaders

# def get_tokenizer(tokenizer,target_text):
#     target_tokenizer = tokenizer(list(target_text), padding='max_length', truncation=True, max_length=128,return_tensors="pt")
#     return target_tokenizer

# def _get_bert_basemodel(bert_model_name):
#     try:
#         model = AutoModel.from_pretrained(bert_model_name)
#         print("text feature extractor:", bert_model_name)
#     except:
#         raise ("Invalid model name. Check the config file and pass a BERT model from transformers library")

#     for param in model.parameters():
#         param.requires_grad = False

#     return model

# def create_model(cfg):

#     model_config = cfg.model
#     no_cuda = cfg.general.gpus == 0
#     image_encoder = ModelRes(model_config, no_cuda)
#     text_encoder = _get_bert_basemodel(model_config.text_encoder)
#     tokenizer = BertTokenizer.from_pretrained(model_config.text_encoder)
#     fuseModule = beforeFuse(model_config, number=len(cfg.datasets.sequences_to_use))
#     disease_order = cfg.datasets.disease_order.expanduser().resolve()
#     unibrain = UniBrain(model_config, disease_order)

#     if model_config.checkpoint:
#         checkpoint = load(cfg.model.checkpoint, map_location="cpu",weights_only=False)
#         image_encoder.load_state_dict(checkpoint["image_encoder"])
#         fuseModule.load_state_dict(checkpoint["fuseModule"])
#         unibrain.load_state_dict(checkpoint["model"])


#     return image_encoder, text_encoder, tokenizer, fuseModule, unibrain

def get_training_type(cfg):
    """
    Get training type name from the config. 
    """
    training_type = cfg.general.get('training_type', 'autoencoder')
    if not isinstance(training_type, str):
        training_type = training_type.name
    return training_type

def init_trainer(cfg): 
    from util.autoencoder_trainer import MultiMAETrainer, BaseTrainer
    from util.classification_trainer import MultiMAEClassificationTrainer, ClassificationTrainer
    from util.contrastive_autoencoder_trainer import ContrastiveMultiMAETrainer
    from util.segmentation_trainer import MultiMAESegmentationTrainer
    from util.modular_trainer import MAEModularTrainer
    available_trainer = {
        "autoencoder": MultiMAETrainer,
        "contrastive_autoencoder": ContrastiveMultiMAETrainer,
        "segmentation": MultiMAESegmentationTrainer,
        "multilabel_segmentation": MultiMAESegmentationTrainer,
        "classifier": MultiMAEClassificationTrainer,
        "baseline_classifier": ClassificationTrainer,
        "multilabel_autoencoder": MultiMAETrainer,
        "modular": MAEModularTrainer, 
    }
    
    training_type = get_training_type(cfg)
    multilabel = 'multilabel' in training_type

    if training_type not in available_trainer:
        raise NotImplementedError(f"Training type {training_type} not implemented.")
    
    return available_trainer[training_type](cfg, multilabel=multilabel)
    
    # if training_type == 'autoencoder': 
    #     return MultiMAETrainer(cfg)
    # elif training_type == 'contrastive_autoencoder': 
    #     return ContrastiveMultiMAETrainer(cfg)
    # elif training_type == 'segmentation': 
    #     return MultiMAESegmentationTrainer(cfg)
    # elif training_type == 'multilabel_segmentation': 
    #     return MultiMAESegmentationTrainer(cfg, multilabel=multilabel)
    # elif training_type == 'classifier': 
    #     return MultiMAEClassificationTrainer(cfg)
    # elif training_type == 'baseline_classifier':
    #     return ClassificationTrainer(cfg)
    # elif training_type == 'multilabel_autoencoder':
    #     return MultiMAETrainer(cfg, multilabel=True)
    # else: 
    #     raise NotImplementedError

def init_experiment(cfg):
    print("#" * 40 + " Experiment: {} ".format(cfg.name) + "#" * 40)
    # seed_everything(cfg.general.seed)
    manual_seed(cfg.general.seed)
    npseed(cfg.general.seed)
    rseed(cfg.general.seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False
    set_determinism(seed=cfg.general.seed)

    # control_config(cfg)

    if not hasattr(cfg.general, "run_id") or not cfg.general.run_id:
        cfg.general.run_id = wandb.util.generate_id()

    cfg.general.log_pth = cfg.general.log_pth.expanduser().resolve()    
    cfg.general.log_pth = cfg.general.log_pth / cfg.name / cfg.general.run_id
    cfg.general.log_pth.mkdir(parents=True, exist_ok=True)
   
    print("Log directory created: {}".format(cfg.general.log_pth))

    save_config(cfg)

    return cfg

def save_config(cfg):
    """
    Turn nested EasyDicts & PosixPaths into yaml readable format and save
    """
    cfg_dict = _recursive_confdict2dict(cfg)
    OmegaConf.save(DictConfig(cfg_dict), cfg.general.log_pth / "config.yaml")


def _recursive_confdict2dict(cfg_dict):
    cfg_dict_new = dict(cfg_dict.copy())
    for k, v in cfg_dict.items():
        if isinstance(v, DictConfig):
            cfg_dict_new[k] = _recursive_confdict2dict(v)
        elif isinstance(v, Path):
            cfg_dict_new[k] = str(v.expanduser().resolve())
        
    return cfg_dict_new

def wandblogger(cfg, log_path):
    return WandbLogger(
        project="multimae3d",
        save_dir=log_path,
        name=cfg.name,
        # version="",
        log_model=False,
        # group=cfg.name,  # + f"-fold-{fold}" if fold is not None else cfg.name
        entity="aim-christian-beischl",
        config=dict(cfg),
        id=cfg.general.run_id,
    )

def resolve_listconfig_of_dicts(list_cfg: ListConfig):
    if any([isinstance(key_value, DictConfig) for key_value in list_cfg]) is False:
        print(f"resolve listconfig that is not a list of dict, return as is {list_cfg=}")
        return list_cfg
    return {
        key: value
        for key_value in list_cfg
        for key, value in key_value.items()
    }

def get_adapter_opts(cfg, task: str, adapter_type: Literal['input', 'output'] = 'output'):
    model_params_cfg = cfg.model.model_params
    adapter_cfg = model_params_cfg.get('output_tasks') if adapter_type == 'output' else model_params_cfg.get('input_tasks')
    adapter_cfg = resolve_listconfig_of_dicts(adapter_cfg)
    adapter_opts = adapter_cfg[task]
    if isinstance(adapter_opts, ListConfig):
        adapter_opts = resolve_listconfig_of_dicts(adapter_opts)
    if isinstance(adapter_opts, DictConfig):
        raise NotImplementedError
    if isinstance(adapter_opts, str):
        adapter_opts = {}
    adapter_opts = {k: v for k, v in adapter_opts.items() if k != 'type'} 
    return adapter_opts