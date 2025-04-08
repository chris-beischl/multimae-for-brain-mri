from notebooks.utils import *
import argparse
from tqdm import tqdm
from util.sw_inferer import MultiMAESlidingWindowInferer
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
import pandas as pd

def evaluate_sw_recon(trainer, loader, tasks, mask_ratio, eval_perc, evaluate_patches=False): 
    psnr = PeakSignalNoiseRatio().to(device)
    ssim = StructuralSimilarityIndexMeasure().to(device)

    sw_interface = MultiMAESlidingWindowInferer(seg_type="seg", 
                                                input_tasks=tasks, 
                                                output_tasks=tasks, 
                                                patch_size=trainer.model.img_size,
                                                overlap=0.0, 
                                                offset=0,
                                                device=device, 
                                                return_patches=evaluate_patches
                                                )

    trainer.model.mask_ratio = mask_ratio
    trainer.model.use_dirichlet = False

    psnr_results = []
    ssim_results = []
    psnr_patch_results = [] if evaluate_patches else None
    ssim_patch_results = [] if evaluate_patches else None
    datasets = []
    ids = [] 

    total_batches = len(loader)

    n_batches = int(total_batches * eval_perc)
    loader = iter(loader)
    for batch in tqdm(range(n_batches)):
        batch = next(loader)
        datasets.append(batch['dataset'])
        ids.append(batch['patient_id'])
        # load the batch to the device
        batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
        with torch.no_grad(): 
            sw_preds = sw_interface.forward(batch, trainer.model)
        psnr_values = []
        ssim_values = []

        psnr_patch_values = []
        ssim_patch_values = []
        
        # print(len(sw_preds['reconstructed_patches']))
        # print(sw_preds['reconstructed_patches'][0].keys())
        # print(len(sw_preds['patches']))
        # print(sw_preds['patches'][0].keys())
        
        for idx, task in enumerate(tasks): 
            pred = sw_preds['reconstructed_image'][task][:, 0]
            # target = sw_preds['selected_patches'][task]
            target = batch['images'][:, idx]
            psnr_values.append(psnr(pred, target))
            ssim_values.append(ssim(pred, target))
            sample_psnr_patch_values = []
            sample_ssim_patch_values = []
            
            if evaluate_patches: 
                for i in range(len(sw_preds['reconstructed_patches'])): 
                    pred = sw_preds['reconstructed_patches'][i][task][:, 0]
                    target = sw_preds['patches'][i][task].squeeze(1)
                    sample_psnr_patch_values.append(psnr(pred, target))
                    sample_ssim_patch_values.append(ssim(pred, target))
                sample_psnr_patch_values = torch.stack(sample_psnr_patch_values)
                sample_ssim_patch_values = torch.stack(sample_ssim_patch_values)
                psnr_patch_values.append(sample_psnr_patch_values[None, :])
                ssim_patch_values.append(sample_ssim_patch_values[None, :])
            
        psnr_results.append(torch.Tensor(psnr_values))
        ssim_results.append(torch.Tensor(ssim_values))
        if evaluate_patches: 
            psnr_patch_results.append(torch.cat(psnr_patch_values, dim=0))
            ssim_patch_results.append(torch.cat(ssim_patch_values, dim=0))
        break
         
    ret = {
        'PSNR': torch.cat([r[None, :] for r in psnr_results], dim=0).mean(dim=0), 
        'psnr_results': psnr_results,
        'psnr_patch_results': psnr_patch_results,
        'SSIM': torch.cat([r[None, :] for r in ssim_results], dim=0).mean(dim=0), 
        'ssim_results': ssim_results,
        'ssim_patch_results': ssim_patch_results,
        'datasets': datasets, 
        'ids': ids,
    }
       
    print(f"{ret['PSNR']=}") 
    print(f"{ret['SSIM']=}") 
    return ret

if __name__ == "__main__":
    # argparse: experiment path and checkpoint file: 
    parser = argparse.ArgumentParser(description='Sliding Window Evaluation')
    parser.add_argument('--name', type=str, required=True, help='Name of experiment in checkpoints folder')
    parser.add_argument('--checkpoint', type=str, required=True, help='Name of checkpoint file')
    
    args = parser.parse_args()
    experiment_name = args.name
    checkpoint = args.checkpoint
    
    mask_ratios = {
        'full' : 0.0, 
        't1_loo': {'t1': 1.0, 't1c': 0.0, 't2': 0.0, 'fla': 0.0},
        't1c_loo': {'t1': 0.0, 't1c': 1.0, 't2': 0.0, 'fla': 0.0},
        't2_loo': {'t1': 0.0, 't1c': 0.0, 't2': 1.0, 'fla': 0.0},
        'fla_loo': {'t1': 0.0, 't1c': 0.0, 't2': 0.0, 'fla': 1.0},  
    }
    perc = {
        'full': 0.5,
        't1_loo': 0.2,
        't1c_loo': 0.2,
        't2_loo': 0.2,
        'fla_loo': 0.2,
    }
    tasks = ['t1', 't1c', 't2', 'fla']
    
    # for segmentation tasks with multiple labels:
    data_cfg = load_cfg("dataloader_multilabel", config_path="config", not_called_from_notebook=True)

    # for SW, combine all images into one is necessary
    data_cfg.datasets.combined_image = True 

    # load dataloaders 
    train_loader, val_loader, test_loader = load_loaders(data_cfg, batch_size=2, root_dir=".")
    # batch = load_batch(test_loader, device=device)
    
    cfg, name = load_experiment(f"checkpoints/{experiment_name}", f"{checkpoint}.ckpt", not_called_from_notebook=True)
    trainer = load_trainer_model(cfg, name, device=device)
    
    results = {}

    for title, mask_ratio in mask_ratios.items(): 
        print(f"\n{title}")
        eval_perc = perc[title]
        print(f"eval perc: {eval_perc}")
        
        results[title] = evaluate_sw_recon(trainer, test_loader, tasks, mask_ratio, eval_perc, evaluate_patches=False)

    tmp_psnr_results = results['fla_loo']['psnr_results']
    tmp_ssim_results = results['fla_loo']['ssim_results']
    datasets = results['fla_loo']['datasets']

    datasets_df = pd.DataFrame([d[0] for d in datasets], columns=['dataset'])
    psnr_df = pd.DataFrame(torch.cat([r[None, :] for r in tmp_psnr_results], dim=0), columns=['psnr_t1', 'psnr_t1c', 'psnr_t2', 'psnr_fla'])
    ssim_df = pd.DataFrame(torch.cat([r[None, :] for r in tmp_ssim_results], dim=0), columns=['ssim_t1', 'ssim_t1c', 'ssim_t2', 'ssim_fla'])

    df = pd.concat([datasets_df, psnr_df, ssim_df], axis=1)
    # df = pd.concat([datasets_df, ssim_df], axis=1)
    print(df)
    # df.groupby('dataset').mean().T.plot.bar(legend=False)