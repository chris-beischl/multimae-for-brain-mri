import torch
import matplotlib.pyplot as plt

import os
from pathlib import Path
from typing import Union, Dict
from random import randint
from einops import rearrange
from torchmetrics.image import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio
# from torchmetrics.segmentation import MeanIoU
from monai.metrics import MeanIoU 
from torchmetrics import MeanSquaredError, Dice
from torchmetrics.segmentation import MeanIoU

from util.trainer_base import BaseTrainer
from models.multimae3d import create_multimae, unshuffle_patches, unpatchify, interpolate_pos_embed, MultiMAE3D, PatchedInputAdapter, SpatialOutputAdapter, calc_patchified_dim, patchify, shuffle_patches
from loss.crossentropyloss import CrossEntropyLoss

class AutoEncoderTrainer(BaseTrainer):
    def __init__(self, cfg, model):
        super().__init__(cfg)
        self._get_loss()
        self._get_metrics()

    def _get_metrics(self):
        self.metrics = {
            "mse": {
                "MSE": lambda x, y: torch.nn.functional.mse_loss(x, y)
            }
        }

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch: dict, batch_idx: int) -> dict:
        preds = self(batch["images"]) # (recon, img)
        total_loss, partial_losses = self.loss([preds]) 
        out_dict = {"loss": total_loss, "partial_losses": partial_losses}        

        return out_dict
    
    def validation_step(self, batch: dict, batch_idx: int) -> dict:
        *preds, _ = self(batch["images"],tabular=None,return_image=True) # (recon, img)
        total_loss, partial_losses = self.loss([preds]) #mse should be same whether on voxel space or flattened space
        out_dict = {"loss": total_loss, "partial_losses": partial_losses}        
        out_dict["recon"] = preds[0].detach()
        out_dict["image"] = preds[1].detach()

        return out_dict
    
    def test_step(self, batch: dict, batch_idx: int) -> dict:
        return self.validation_step(batch, batch_idx)
    
    def training_epoch_end(self, outputs: list[dict]):
        outputs = BaseTrainer.gather_outputs(outputs)
        self.log("epoch", int(self.current_epoch))
        self.log("loss/train", torch.mean(outputs["loss"]))
        for i, name in enumerate(self.loss.loss_names):
            self.log(name + "/train", torch.mean(outputs["partial_losses"][i]))

    def validation_epoch_end(self, outputs: list[dict]):
        if not self.trainer.sanity_checking:
            outputs = BaseTrainer.gather_outputs(outputs)
            self.log("epoch", int(self.current_epoch))
            self.log("loss/val", torch.mean(outputs["loss"]))
            for i, name in enumerate(self.loss.loss_names):
                self.log(name + "/val", torch.mean(outputs["partial_losses"][i]))

            for i, label in enumerate(self.metrics):
                for name, func in self.metrics[label].items():
                    self.log(name.lower() + "/val", func(outputs[f"recon"], outputs[f"image"]))

            rand_idx = randint(0,outputs["recon"].shape[0] - 1)
            rand_modality = randint(0,outputs["recon"].shape[1] - 1)
            vis_img = outputs["image"][rand_idx,rand_modality,...,outputs["image"].shape[-1]//2].cpu().numpy()
            vis_recon = outputs["recon"][rand_idx,rand_modality,...,outputs["recon"].shape[-1]//2].cpu().numpy()
            # fig = visualize_images(vis_img, vis_recon)
            # # self.log("reconstructions", fig)
            # self.logger.log_image(key="reconstructions", images=[fig])

    def test_epoch_end(self, outputs: list[dict]):
    
        outputs = BaseTrainer.gather_outputs(outputs)
        self.log("epoch", int(self.current_epoch))
        self.log("loss/test", torch.mean(outputs["loss"]))
        for i, name in enumerate(self.loss.loss_names):
            self.log(name + "/test", torch.mean(outputs["partial_losses"][i]))

        for i, label in enumerate(self.metrics):
            for name, func in self.metrics[label].items():
                self.log(name.lower() + "/test", func(outputs[f"recon"], outputs[f"image"]))




class MultiMAETrainer(BaseTrainer):
    def __init__(self, cfg):
        super().__init__(cfg)
        
        self.input_tasks = cfg.model.model_params.input_tasks if "input_tasks" in cfg.model.model_params else cfg.datasets.sequences_to_use
        self.output_tasks = cfg.model.model_params.output_tasks if "output_tasks" in cfg.model.model_params else cfg.datasets.sequences_to_use
        
        self._get_loss()
        self._get_model()
        self._get_metrics()
        self.save_hyperparameters(cfg,ignore="model")

    def _get_model(self):
        self.model = create_multimae(
            self.cfg,
            **self.cfg.model.model_params
            )
        self.only_masked_loss = self.cfg.model.only_masked_loss

    def _get_metrics(self):
        
        self.metrics = torch.nn.ModuleDict({
            mod: torch.nn.ModuleDict({
                "mse": MeanSquaredError(),
                "ssim": StructuralSimilarityIndexMeasure(),
                "psnr": PeakSignalNoiseRatio(),
            # }) for mod in self.cfg.datasets.sequences_to_use if mod != "seg"
            }) for mod in self.output_tasks if mod != "seg"
        })
        # if "seg" in self.cfg.datasets.sequences_to_use:
        if "seg" in self.output_tasks:
            self.metrics["seg"] = torch.nn.ModuleDict({
                "dsc": Dice(
                num_classes=self.model.output_adapters.seg.out_channels,
                ignore_index=0
                ), 
                "ce": CrossEntropyLoss(ignore_index=0), 
                "mIoU": MeanIoU(num_classes=self.model.output_adapters.seg.out_channels, include_background=False, input_format='index'), 
            })
    
    def _training_loss(self, outputs: dict, batch: dict) -> tuple:
        (selected_patches,
        masked_patches,
        perm_indices,
        tokens,
        encoder_tokens,
        pred_distances,
        distances,
        task_ranges,
        reconstructed_patches) = outputs
        
        # selected_patches = outputs['selected_patches']
        # masked_patches = outputs['masked_patches']
        # perm_indices = outputs['perm_indices']
        # reconstructed_patches = outputs['reconstructed_patches']

        preds_targets = []
        preds_seg = None
        targets_seg = None

        for task, reconstructed in reconstructed_patches.items():
            # check if task is in input_tasks: 
            if (task in self.input_tasks) and (task != "seg"): 
                # if task is in input_task, we can compute the loss w.r.t. selected_patches
                if self.only_masked_loss: 
                    num_selected = selected_patches[task].shape[1]
                    reconstructed = reconstructed[:,num_selected:,...]
                    target = masked_patches[task]
                else: 
                    target = torch.cat([selected_patches[task], masked_patches[task]], dim=1)
            
                # do the entire seg part? 
            else: 
                # TODO: check for reconstruction_ratio < 1.0 
                # if task is NOT in input_task, we need to use the original batch to compute the loss
                # and musst fully reconstruct the image
                if reconstructed.shape[1] == self.model.num_patches:
                    # if all patches are reconstructed, transform to image space
                    
                    # if the modality is segmentation and its also in the 
                    # input_tasks, we need to unshuffle it first, otherwise
                    # the patches are not shuffled
                    if (task == "seg") and (task in self.input_tasks): 
                        reconstructed = unshuffle_patches(reconstructed, perm_indices[task])  
                    reconstructed = unpatchify(reconstructed, self.model.img_size, self.model.patch_size)
                    target = batch[task]
                else: 
                    reconstructed = rearrange(reconstructed, "b l c h w d -> (b l) c h w d")
                    target = patchify(batch[task], self.model.patch_size)
                    target = shuffle_patches(target, patch_size=self.model.patch_size, permutations=perm_indices[task])
                    raise NotImplementedError("Patch-wise dice computation is not implemented yet")
            preds_targets.append((reconstructed, target))

        total_loss, _ = self.loss(preds_targets)

        return total_loss
        


    def training_step(self, batch: dict, batch_idx: int) -> dict:
        outputs = self.model(batch, return_as_image=False) # patch space okay for training
        total_loss = self._training_loss(outputs, batch)

        self.log("loss/train", total_loss, on_step=False, on_epoch=True, sync_dist=True)

        return total_loss
    
    def on_validation_epoch_start(self) -> None:
        
        self.random_batch_idx = randint(0,len(self.trainer.val_dataloaders[0]) - 1)
        self.random_idx = randint(0,self.trainer.val_dataloaders[0].batch_size - 1)

    def on_test_epoch_start(self) -> None:
        self.test_random_batch_idx = randint(0,len(self.trainer.test_dataloaders[0]) - 1)
        self.test_random_idx = randint(0,self.trainer.test_dataloaders[0].batch_size - 1)
        # return self.on_validation_epoch_start()

    def validation_step(self, batch: dict, batch_idx: int) -> dict:
        outputs = self.model(batch, return_as_image=True) # val metrics are calculated in image space
        reconstructed = outputs[-1]
        # reconstructed = outputs['reconstructed_patches']

        pairs = []
        for task, pred in reconstructed.items():
            pair = (pred, batch[task]) if task != "seg" else (pred, batch[task].int())
            pairs.append(pair)

            if (self.trainer.current_epoch + 1) % (self.trainer.check_val_every_n_epoch * self.cfg.training.log_metrics_every_nth_val) == 0:
                for name, metric in self.metrics[task].items():
                    if name == "mIoU":
                        metric_val = metric(pair[0].argmax(dim=1, keepdim=True).long(), pair[1].long())
                    else:
                        metric_val = metric(*pair)
                    # print(f"metric: {name}: metric.device: {metric.device}, pair[0].device: {pair[0].device}, pair[1].device: {pair[1].device}")
                    # self.log(f"val/{name}/{task}", metric(*pair), on_epoch=True, sync_dist=True,batch_size=pred.shape[0])    
                    self.log(f"val/{name}/{task}", metric_val, on_epoch=True, sync_dist=True,batch_size=pred.shape[0])    
        
        total_loss, _ = self.loss(pairs) 
        self.log("loss/val", total_loss,on_step=False, on_epoch=True, sync_dist=True,)

        
        if batch_idx == self.random_batch_idx:
                # outputs[0] is image with selected patches & zeros for masked 
                # selected_with_masked = outputs['selected_patches']
                selected_with_masked = outputs[0]
                return selected_with_masked, reconstructed

    def validation_epoch_end(self, outputs) -> None:
        # log here on one gpu only
        if self.trainer.is_global_zero:
            if (self.trainer.current_epoch + 1) % (self.trainer.check_val_every_n_epoch * self.cfg.training.log_images_every_nth_val) == 0:
                inputs, outputs = outputs[0]
                fig = MultiMAETrainer.visualize_reconstructions(inputs,outputs,self.random_idx,self.model.img_size,self.model.patch_size)
                if self.logger:
                    self.logger.log_image(key="reconstructions", images=[fig])


    def test_step(self, batch: dict, batch_idx: int) -> dict:
        outputs = self.model(batch, return_as_image=True) # calculate val metrics in image space
        # reconstructed = outputs['reconstructed_patches']
        reconstructed = outputs[-1]

        for task, pred in reconstructed.items():
            pair = (pred, batch[task]) if task != "seg" else (pred, batch[task].int())
            values = []
            for name, metric in self.metrics[task].items():
                value = metric(*pair)
                self.log(f"test/{name}/{task}", value, on_epoch=True, sync_dist=True,batch_size=pred.shape[0])
                values.append(value)
            if task != "seg":
                self.log(f"test/{name}/avg", torch.tensor(values).mean(), on_epoch=True, sync_dist=True,batch_size=pred.shape[0])

        if batch_idx == self.test_random_batch_idx:
            # outputs[0] is image with selected patches & zeros for masked 
            # testing always on one gpu so we can visualize here
            # selected_with_masked = outputs['selected_patches']
            selected_with_masked = outputs[0]
            fig = MultiMAETrainer.visualize_reconstructions(selected_with_masked, reconstructed, self.test_random_idx, self.model.img_size, self.model.patch_size)
            if self.logger:
                self.logger.log_image(key="reconstructions", images=[fig])


    @staticmethod
    def visualize_reconstructions(inputs:dict, outputs: dict, idx: int, img_size: tuple, patch_size) -> plt.Figure:        
        input_tasks = list(inputs.keys())
        output_tasks = list(outputs.keys())
        sequences = input_tasks.copy()
        sequences += [seq for seq in output_tasks if seq not in sequences]
        num_sequences = len(sequences)
        
        # fig, axs = plt.subplots(num_modalities, 2, figsize=(15, num_modalities * 5))
        fig, axs = plt.subplots(num_sequences, 2, figsize=(15, num_sequences * 5))

        for i, seq in enumerate(sequences): 
            cmap = "tab20b" if seq == "seg" else "viridis"
            ax = axs[i]
            
            if seq in input_tasks: 
                # print(f"{input_tasks=}")
                batch_size = inputs[seq].shape[0]
                input_img = inputs[seq][idx % batch_size,0,...,inputs[seq].shape[-1]//2].cpu().numpy() 
                # print(f"inputs[{seq}].shape: {inputs[seq].shape}")
                ax[0].imshow(input_img, cmap=cmap)
                ax[0].set_title(f"input_{seq}")
            
            if seq in output_tasks: 
                batch_size = outputs[seq].shape[0]
                if seq == "seg": 
                    outputs[seq] = outputs[seq].argmax(dim=1, keepdim=True)
                # print(f"outputs[{seq}].shape: {outputs[seq].shape}")
                recon_img = outputs[seq][idx % batch_size,0,...,outputs[seq].shape[-1]//2].detach().cpu().numpy() 
                ax[1].imshow(recon_img, cmap=cmap)
                ax[1].set_title(f"reconstructed_{seq}")
                for x in ax:
                    x.set_yticklabels([])
                    x.set_yticks([])
                    x.set_xticklabels([])
                    x.set_xticks([]) 
        return fig      
             
    def load_model_checkpoints(self, checkpoint_path: str, load_input_adapters=None, load_output_adapters=None):    
        map_location = None if torch.cuda.is_available() else torch.device("cpu")
        
        state_dict = self.state_dict()
        model_patchified_dim = self.model.patchified_dim
        
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        checkpoint_state_dict = checkpoint['state_dict']
        checkpoint_model_img_size = checkpoint['hyper_parameters']['model']['model_params']['img_size']
        checkpoint_model_patch_size = checkpoint['hyper_parameters']['model']['model_params']['patch_size']
        checkpoint_patchified_dim = calc_patchified_dim(checkpoint_model_img_size, checkpoint_model_patch_size)
        
        def check_and_interpolate_pos_embed(pos_embed): 
            if not model_patchified_dim == checkpoint_patchified_dim:
                pos_embed = interpolate_pos_embed(pos_embed, checkpoint_patchified_dim, model_patchified_dim)
            return pos_embed
        
        exclude_loading = ["pos_embed"]
        exclude_loading += [] if load_input_adapters is None else ["input_adapters"]
        exclude_loading += [] if load_output_adapters is None else ["output_adapters"]
        
        for key in checkpoint_state_dict.keys(): 
            if not any([ex in key for ex in exclude_loading]):
                state_dict[key] = checkpoint_state_dict[key]
            elif ("input_adapters" in key) and (load_input_adapters is not None):
                if any([adapter in key for adapter in load_input_adapters]):
                    state_dict[key] = check_and_interpolate_pos_embed(checkpoint_state_dict[key]) if "pos_embed" in key else checkpoint_state_dict[key]
            elif ("output_adapters" in key) and (load_output_adapters is not None):
                if any([adapter in key for adapter in load_output_adapters]):
                    state_dict[key] = check_and_interpolate_pos_embed(checkpoint_state_dict[key]) if "pos_embed" in key else checkpoint_state_dict[key]
            elif "pos_embed" in key:
                state_dict[key] = check_and_interpolate_pos_embed(checkpoint_state_dict[key])
            else: 
                raise ValueError(f"Key {key} not found in model state dict") 
    
        self.load_state_dict(state_dict)