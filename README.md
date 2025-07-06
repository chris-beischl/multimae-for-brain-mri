# MultiMAE for Brain MRIs  
**Robustness to Missing Inputs Using Multi-modal Masked Autoencoder**

This repository provides code to pretrain and finetune MultiMAE on brain MRI data for classification and segmentation tasks, focusing on robustness to missing modalities.

## Installation

Create and activate a conda environment:
```bash
conda create -n mbm python=3.10
conda activate mbm  # 'M'ultiMAE for 'B'rain 'M'RIs
```

Install required packages:
```bash
python -m pip install -r requirements.txt
```
# Dataset Preparation

To run the project, prepare the following four files in the datasets/ directory:
```
- paths_train.json
- paths_val.json
- paths_test.json
- labels_all.csv
```

Each sample path must point to .nii.gz files for the following modalities:

- T1w (t1)
- T1ce (t1c)
- T2w (t2)
- FLAIR (fla)
- Segmentation

The labels_all.csv file must follow this structure:
```
Patient,gbm_vs_met,glioma_subtype
```
We will release the full list of IDs and splits used in the paper at a later time.

# Logging

To use Weights & Biases, create a wandb_config.json file with project and entity fields.

# Training
(Default checkpoint directory: ./logs)

## Pretraining or Training from Scratch
``` bash
python train.py --config-name=<CONFIG_NAME>
```
## Finetuning from a Pretrained Checkpoint

### Frozen encoder (linear evaluation):
```bash
python train.py --config-name=<CONFIG_NAME> \
  ++model.pretrain_path=path/to/checkpoint_dir/checkpoints/epoch1199.ckpt ++training.linear=True
```

### Full finetuning:
```bash 
python train.py --config-name=<CONFIG_NAME> \
  ++model.pretrain_path=path/to/checkpoint_dir/checkpoints/epoch1199.ckpt ++training.linear=False
```

# Evaluation

Evaluation results are saved to `path/to/checkpoint_dir/test/` as `.csv` files per subject.

## Classification
```bash
python eval.py --name=path/to/checkpoint_dir/ --checkpoint=epoch99 --gpus=1 -w 0
```
## Segmentation
```bash
python eval.py -n path/to/checkpoint_dir/ -checkpoint=epoch99 -b 2 \
  --gpus=1 -w 0 \
  --data-cfg=dataloader_full-image_multilabel \
  --sliding-window --sliding-window-overlap=0.25
```
## Excluding Modalities
To exclude a modality during evaluation:
```
-e <MOD>
```
To exclude multiple modalities:
```
-e <MOD_1> <MOD_2> ... --exclude-type=multi
```