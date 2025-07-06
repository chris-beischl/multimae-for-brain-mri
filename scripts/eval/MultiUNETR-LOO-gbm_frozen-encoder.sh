#!/bin/sh

#SBATCH --job-name=eval_MultiUNETR-LOO-gbm_frozen-encoder
#SBATCH --output=/vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_gbm-seg_linaer_pretrain_MultiMAE-E3_linear/s0dhxz5h/eval-%A.out  # Standard output of the script (Can be absolute or relative path). %A adds the job id to the file name so you can launch the same script multiple times and get different logging files
#SBATCH --error=/vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_gbm-seg_linaer_pretrain_MultiMAE-E3_linear/s0dhxz5h/eval-%A.err  # Standard error of the script
#SBATCH --time=1-0:00:00  # Limit on the total run time (format: days-hours:minutes:seconds)
#SBATCH --gres=gpu:1  # Number of GPUs if needed
#SBATCH --cpus-per-task=16  # Number of CPUs (Don't use more than 24 per GPU)
#SBATCH --mem-per-gpu=48G  # Memory in GB (Don't use more than 48GB per GPU unless you absolutely need it and know what you are doing)

python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_gbm-seg_linaer_pretrain_MultiMAE-E3_linear/s0dhxz5h -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s --sliding-window-overlap=0.25 -t multi; 
python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_gbm-seg_linaer_pretrain_MultiMAE-E3_linear/s0dhxz5h -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s --sliding-window-overlap=0.25 -t multi -e t1; 
python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_gbm-seg_linaer_pretrain_MultiMAE-E3_linear/s0dhxz5h -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s --sliding-window-overlap=0.25 -t multi -e t1c; 
python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_gbm-seg_linaer_pretrain_MultiMAE-E3_linear/s0dhxz5h -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s --sliding-window-overlap=0.25 -t multi -e t2; 
python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_gbm-seg_linaer_pretrain_MultiMAE-E3_linear/s0dhxz5h -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s --sliding-window-overlap=0.25 -t multi -e fla; 
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_gbm-seg_linaer_pretrain_MultiMAE-E3_linear/s0dhxz5h -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s --sliding-window-overlap=0.25 -t multi -e t1 -e t1c; 
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_gbm-seg_linaer_pretrain_MultiMAE-E3_linear/s0dhxz5h -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s --sliding-window-overlap=0.25 -t multi -e t1 -e t2; 
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_gbm-seg_linaer_pretrain_MultiMAE-E3_linear/s0dhxz5h -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s --sliding-window-overlap=0.25 -t multi -e t1 -e fla; 
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_gbm-seg_linaer_pretrain_MultiMAE-E3_linear/s0dhxz5h -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s --sliding-window-overlap=0.25 -t multi -e t1c -e t2; 
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_gbm-seg_linaer_pretrain_MultiMAE-E3_linear/s0dhxz5h -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s --sliding-window-overlap=0.25 -t multi -e t1c -e fla; 
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_gbm-seg_linaer_pretrain_MultiMAE-E3_linear/s0dhxz5h -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s --sliding-window-overlap=0.25 -t multi -e t2 -e fla; 
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_gbm-seg_linaer_pretrain_MultiMAE-E3_linear/s0dhxz5h -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s --sliding-window-overlap=0.25 -t multi -e t1 -e t1c -e t2; 
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_gbm-seg_linaer_pretrain_MultiMAE-E3_linear/s0dhxz5h -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s --sliding-window-overlap=0.25 -t multi -e t1 -e t1c -e fla; 
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_gbm-seg_linaer_pretrain_MultiMAE-E3_linear/s0dhxz5h -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s --sliding-window-overlap=0.25 -t multi -e t1 -e t2 -e fla; 
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_gbm-seg_linaer_pretrain_MultiMAE-E3_linear/s0dhxz5h -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s --sliding-window-overlap=0.25 -t multi -e t1c -e t2 -e fla; 

