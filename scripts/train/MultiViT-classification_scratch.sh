#!/bin/sh
 
#SBATCH --job-name=MultiViT-classification_scratch
#SBATCH --output=outputs/slurm/multivit-classification_scratch-%A.out  # Standard output of the script (Can be absolute or relative path). %A adds the job id to the file name so you can launch the same script multiple times and get different logging files
#SBATCH --error=outputs/slurm/multivit-classification_scratch-%A.err  # Standard error of the script
#SBATCH --time=7-0:00:00  # Limit on the total run time (format: days-hours:minutes:seconds)
#SBATCH --gres=gpu:4  # Number of GPUs if needed
#SBATCH --cpus-per-task=16  # Number of CPUs (Don't use more than 24 per GPU)
#SBATCH --mem-per-gpu=64G  # Memory in GB (Don't use more than 48GB per GPU unless you absolutely need it and know what you are doing)

python train.py --config-name=down_gbm-vs-mets_multivit_v4;
python train.py --config-name=down_gbm-subtype_multivit_v4;
