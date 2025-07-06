#!/bin/sh

#SBATCH --job-name=eval_MultiUNETR-LOO-met_frozen-encoder
#SBATCH --output=/vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_met-seg_linear_pretrain_MultiMAE-E3_linear/l1v4568n/eval-%A.out
#SBATCH --error=/vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_met-seg_linear_pretrain_MultiMAE-E3_linear/l1v4568n/eval-%A.err
#SBATCH --time=1-0:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=48G

python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_met-seg_linear_pretrain_MultiMAE-E3_linear/l1v4568n -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s -s --sliding-window-overlap=0.25 -t multi;
python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_met-seg_linear_pretrain_MultiMAE-E3_linear/l1v4568n -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s -s --sliding-window-overlap=0.25 -t multi -e t1;
python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_met-seg_linear_pretrain_MultiMAE-E3_linear/l1v4568n -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s -s --sliding-window-overlap=0.25 -t multi -e t1c;
python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_met-seg_linear_pretrain_MultiMAE-E3_linear/l1v4568n -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s -s --sliding-window-overlap=0.25 -t multi -e t2;
python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_met-seg_linear_pretrain_MultiMAE-E3_linear/l1v4568n -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s -s --sliding-window-overlap=0.25 -t multi -e fla;
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_met-seg_linear_pretrain_MultiMAE-E3_linear/l1v4568n -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s -s --sliding-window-overlap=0.25 -t multi -e t1 -e t1c;
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_met-seg_linear_pretrain_MultiMAE-E3_linear/l1v4568n -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s -s --sliding-window-overlap=0.25 -t multi -e t1 -e t2;
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_met-seg_linear_pretrain_MultiMAE-E3_linear/l1v4568n -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s -s --sliding-window-overlap=0.25 -t multi -e t1 -e fla;
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_met-seg_linear_pretrain_MultiMAE-E3_linear/l1v4568n -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s -s --sliding-window-overlap=0.25 -t multi -e t1c -e t2;
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_met-seg_linear_pretrain_MultiMAE-E3_linear/l1v4568n -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s -s --sliding-window-overlap=0.25 -t multi -e t1c -e fla;
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_met-seg_linear_pretrain_MultiMAE-E3_linear/l1v4568n -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s -s --sliding-window-overlap=0.25 -t multi -e t2 -e fla;
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_met-seg_linear_pretrain_MultiMAE-E3_linear/l1v4568n -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s -s --sliding-window-overlap=0.25 -t multi -e t1 -e t1c -e t2;
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_met-seg_linear_pretrain_MultiMAE-E3_linear/l1v4568n -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s -s --sliding-window-overlap=0.25 -t multi -e t1 -e t1c -e fla;
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_met-seg_linear_pretrain_MultiMAE-E3_linear/l1v4568n -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s -s --sliding-window-overlap=0.25 -t multi -e t1 -e t2 -e fla;
# python eval.py -n /vol/miltank/projects/bratsmets/multimae_project/final_runs/MultiUNETR-LOO_met-seg_linear_pretrain_MultiMAE-E3_linear/l1v4568n -c epoch99 -b 2 -g 1 -w 0 -d dataloader_full-image_multilabel -s -s --sliding-window-overlap=0.25 -t multi -e t1c -e t2 -e fla;
