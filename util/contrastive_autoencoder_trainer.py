import torch
import matplotlib.pyplot as plt

import os
from pathlib import Path
from typing import Union, Dict
from random import randint
from einops import rearrange
from torchmetrics.image import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio

# from torchmetrics.segmentation import MeanIoU
from monai.metrics import MeanIoU, DiceHelper
from torchmetrics import MeanSquaredError, Dice  # 1.3.2
from torchmetrics.segmentation import DiceScore

from data.transforms import MultiLabelsToBraTSClasses
from util.trainer_base import BaseTrainer, MultiMAEBaseTrainer
from models import (
    create_multimae,
    unshuffle_patches,
    unpatchify,
    interpolate_pos_embed,
    MultiMAE3D,
    PatchedInputAdapter,
    SpatialOutputAdapter,
    calc_patchified_dim,
    patchify,
    shuffle_patches,
)
from loss.crossentropyloss import CrossEntropyLoss


class AutoEncoderTrainer(BaseTrainer):
    def __init__(self, cfg, model):
        super().__init__(cfg)
        self._get_loss()
        self._get_metrics()

    def _get_metrics(self):
        self.metrics = {"mse": {"MSE": lambda x, y: torch.nn.functional.mse_loss(x, y)}}

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch: dict, batch_idx: int) -> dict:
        preds = self(batch["images"])  # (recon, img)
        total_loss, partial_losses = self.loss([preds])
        out_dict = {"loss": total_loss, "partial_losses": partial_losses}

        return out_dict

    def validation_step(self, batch: dict, batch_idx: int) -> dict:
        *preds, _ = self(
            batch["images"], tabular=None, return_image=True
        )  # (recon, img)
        total_loss, partial_losses = self.loss(
            [preds]
        )  # mse should be same whether on voxel space or flattened space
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
                    self.log(
                        name.lower() + "/val",
                        func(outputs[f"recon"], outputs[f"image"]),
                    )

            rand_idx = randint(0, outputs["recon"].shape[0] - 1)
            rand_modality = randint(0, outputs["recon"].shape[1] - 1)
            vis_img = (
                outputs["image"][
                    rand_idx, rand_modality, ..., outputs["image"].shape[-1] // 2
                ]
                .cpu()
                .numpy()
            )
            vis_recon = (
                outputs["recon"][
                    rand_idx, rand_modality, ..., outputs["recon"].shape[-1] // 2
                ]
                .cpu()
                .numpy()
            )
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
                self.log(
                    name.lower() + "/test", func(outputs[f"recon"], outputs[f"image"])
                )


# class MultiMAETrainer(BaseTrainer):
class ContrastiveMultiMAETrainer(MultiMAEBaseTrainer):
    def __init__(self, cfg, multilabel: bool = False):
        super().__init__(cfg)

        self.multilabel = multilabel
        self._get_metrics()
        self.save_hyperparameters(cfg, ignore="model")
        self.label_remapper = MultiLabelsToBraTSClasses()

    def _get_metrics(self):

        self.metrics = torch.nn.ModuleDict(
            {
                mod: torch.nn.ModuleDict(
                    {
                        "mse": MeanSquaredError(),
                        "ssim": StructuralSimilarityIndexMeasure(),
                        "psnr": PeakSignalNoiseRatio(),
                        # }) for mod in self.cfg.datasets.sequences_to_use if mod != "seg"
                    }
                )
                for mod in self.output_tasks
                if mod != "seg"
            }
        )
        # if "seg" in self.cfg.datasets.sequences_to_use:
        if "seg" in self.output_tasks:
            # self.metrics = {}
            # self.metrics["seg"] = {
            #     "dsc": DiceHelper(
            #         include_background=True,
            #         sigmoid=True,
            #         get_not_nans=False,
            #         reduction="mean",
            #     ),
            self.metrics["seg"] = torch.nn.ModuleDict(
                {
                    "dsc": DiceScore(
                        num_classes=self.model.output_adapters.seg.out_channels,
                        average="macro",
                        # ignore_index=0
                    ),
                    # "ce": CrossEntropyLoss(ignore_index=0),
                    # "ce": CrossEntropyLoss(),
                    # "mIoU": MeanIoU(num_classes=self.model.output_adapters.seg.out_channels, include_background=False, input_format='index'),
                }
            )

    def _contrastive_loss(self, outputs: dict): 
        cls_token = outputs['encoder_tokens'][-1][:, 0]
        batch_size = cls_token.shape[0]
        
        # normalize cls_token: 
        # cls_token = torch.nn.functional.normalize(cls_token, dim=-1)
        cls_token = cls_token / cls_token.norm(dim=-1, keepdim=True)
        
        labels = torch.arange(batch_size // 2, device=cls_token.device)
        labels = torch.cat([labels, labels], dim=0)
        t = 0.07 

        return torch.nn.functional.cross_entropy(cls_token / t, labels)

    def _training_loss(self, outputs: dict, batch: dict) -> tuple:
        # (selected_patches,
        # masked_patches,
        # perm_indices,
        # tokens,
        # encoder_tokens,
        # pred_distances,
        # distances,
        # task_ranges,
        # reconstructed_patches) = outputs

        selected_patches = outputs["selected_patches"]
        masked_patches = outputs["masked_patches"]
        perm_indices = outputs["perm_indices"]
        reconstructed_patches = outputs["reconstructed_patches"]

        preds_targets = []
        preds_seg = None
        targets_seg = None

        contrastive_loss = self._contrastive_loss(outputs)

        for task, reconstructed in reconstructed_patches.items():
            # check if task is in input_tasks:
            if (task in self.input_tasks) and (task != "seg"):
                # if task is in input_task, we can compute the loss w.r.t. selected_patches
                if self.only_masked_loss:
                    num_selected = selected_patches[task].shape[1]
                    reconstructed = reconstructed[:, num_selected:, ...]
                    target = masked_patches[task]
                else:
                    target = torch.cat(
                        [selected_patches[task], masked_patches[task]], dim=1
                    )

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
                        reconstructed = unshuffle_patches(
                            reconstructed, perm_indices[task]
                        )
                    reconstructed = unpatchify(
                        reconstructed, self.model.img_size, self.model.patch_size
                    )
                    target = batch[task]
                else:
                    reconstructed = rearrange(
                        reconstructed, "b l c h w d -> (b l) c h w d"
                    )
                    target = patchify(batch[task], self.model.patch_size)
                    target = shuffle_patches(
                        target,
                        patch_size=self.model.patch_size,
                        permutations=perm_indices[task],
                    )
                    raise NotImplementedError(
                        "Patch-wise dice computation is not implemented yet"
                    )
            preds_targets.append((reconstructed, target))

        total_loss, _ = self.loss(preds_targets)

        total_loss += contrastive_loss
        return total_loss

    def training_step(self, batch: dict, batch_idx: int) -> dict:
        # print(f"{self.cfg.datasets.sequences_to_use=}")
        for seq in self.cfg.datasets.sequences_to_use:
            batch[seq] = torch.cat([batch[seq], batch[seq]], dim=0)
        
        outputs = self.model(
            batch, return_as_image=False, return_as_dict=True
        )  # patch space okay for training
        total_loss = self._training_loss(outputs, batch)

        self.log("loss/train", total_loss, on_step=False, on_epoch=True, sync_dist=True)

        return total_loss

    def on_validation_epoch_start(self) -> None:
        self.val_cls_tokens = []
        self.random_batch_idx = randint(0, len(self.trainer.val_dataloaders[0]) - 1)
        self.random_idx = randint(0, self.trainer.val_dataloaders[0].batch_size - 1)

    def on_test_epoch_start(self) -> None:
        self.test_cls_tokens = []
        self.test_random_batch_idx = randint(
            0, len(self.trainer.test_dataloaders[0]) - 1
        )
        self.test_random_idx = randint(
            0, self.trainer.test_dataloaders[0].batch_size - 1
        )
        # return self.on_validation_epoch_start()

    def validation_step(self, batch: dict, batch_idx: int) -> dict:
        for seq in self.cfg.datasets.sequences_to_use:
            batch[seq] = torch.cat([batch[seq], batch[seq]], dim=0)
            
        outputs = self.model(
            batch, return_as_image=True, return_as_dict=True
        )  # val metrics are calculated in image space
        # reconstructed = outputs[-1]
        reconstructed = outputs["reconstructed_patches"]
        cls_token = outputs["encoder_tokens"][-1][:, 0]
        print(f"{cls_token.shape=}")

        self.val_cls_tokens.append(cls_token)
        
        pairs = []
        for task, pred in reconstructed.items():
            if self.multilabel:
                pair = (
                    (pred, batch[task])
                    if task != "seg"
                    else (pred.sigmoid() > 0.5, batch[task].int())
                )
            else:
                pair = (
                    (pred, batch[task])
                    if task != "seg"
                    else (pred.argmax(dim=1, keepdim=True), batch[task].int())
                )
            pairs.append((pred, batch[task]))

            if (self.trainer.current_epoch + 1) % (
                self.trainer.check_val_every_n_epoch
                * self.cfg.training.log_metrics_every_nth_val
            ) == 0:
                for name, metric in self.metrics[task].items():
                    if name == "mIoU":
                        metric_val = metric(
                            pair[0].argmax(dim=1, keepdim=True).long(), pair[1].long()
                        )
                    elif name == "ce":
                        metric_val = metric(pred, batch[task])
                    else:
                        metric_val = metric(*pair)
                    # print(f"metric: {name}: metric.device: {metric.device}, pair[0].device: {pair[0].device}, pair[1].device: {pair[1].device}")
                    # self.log(f"val/{name}/{task}", metric(*pair), on_epoch=True, sync_dist=True,batch_size=pred.shape[0])
                    self.log(
                        f"val/{name}/{task}",
                        metric_val,
                        on_epoch=True,
                        sync_dist=True,
                        batch_size=pred.shape[0],
                    )

        contrastive_loss = self._contrastive_loss(outputs)
        # log contrative loss: 
        self.log("loss/val-contrastive", contrastive_loss, on_epoch=True, sync_dist=True)

        total_loss, _ = self.loss(pairs)
        total_loss = total_loss + contrastive_loss
        
        self.log(
            "loss/val",
            total_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        if batch_idx == self.random_batch_idx:
            # outputs[0] is image with selected patches & zeros for masked
            selected_with_masked = outputs["selected_patches"]
            # selected_with_masked = outputs[0]
            return selected_with_masked, reconstructed

    def validation_epoch_end(self, outputs) -> None:
        # log here on one gpu only
        if self.trainer.is_global_zero:
            if (self.trainer.current_epoch + 1) % (
                self.trainer.check_val_every_n_epoch
                * self.cfg.training.log_images_every_nth_val
            ) == 0:
                inputs, outputs = outputs[0]
                cls_token = torch.cat(self.val_cls_tokens, dim=0)
                label_remapper = self.label_remapper if self.multilabel else None
                fig = ContrastiveMultiMAETrainer.visualize_reconstructions(
                    inputs,
                    outputs,
                    self.random_idx,
                    self.model.img_size,
                    self.model.patch_size,
                    label_remapper,
                    cls_tokens=cls_token
                )
                if self.logger:
                    self.logger.log_image(key="reconstructions", images=[fig])

    def test_step(self, batch: dict, batch_idx: int) -> dict:
        outputs = self.model(
            batch, return_as_image=True, return_as_dict=True
        )  # calculate val metrics in image space
        reconstructed = outputs["reconstructed_patches"]
        # reconstructed = outputs[-1]
        cls_token = outputs["encoder_tokens"][-1][:, 0]
        self.test_cls_tokens.append(cls_token)

        for task, pred in reconstructed.items():
            pair = (pred, batch[task]) if task != "seg" else (pred, batch[task].int())
            values = []
            for name, metric in self.metrics[task].items():
                value = metric(*pair)
                self.log(
                    f"test/{name}/{task}",
                    value,
                    on_epoch=True,
                    sync_dist=True,
                    batch_size=pred.shape[0],
                )
                values.append(value)
            if task != "seg":
                self.log(
                    f"test/{name}/avg",
                    torch.tensor(values).mean(),
                    on_epoch=True,
                    sync_dist=True,
                    batch_size=pred.shape[0],
                )

        if batch_idx == self.test_random_batch_idx:
            # outputs[0] is image with selected patches & zeros for masked
            # testing always on one gpu so we can visualize here
            selected_with_masked = outputs["selected_patches"]
            # selected_with_masked = outputs[0]
            label_remapper = self.label_remapper if self.multilabel else None
            cls_token = torch.cat(self.test_cls_tokens, dim=0)
            fig = ContrastiveMultiMAETrainer.visualize_reconstructions(
                selected_with_masked,
                reconstructed,
                self.test_random_idx,
                self.model.img_size,
                self.model.patch_size,
                label_remapper,
                cls_tokens=cls_token
            )
            if self.logger:
                self.logger.log_image(key="reconstructions", images=[fig])

    @staticmethod
    def visualize_reconstructions(
        inputs: dict,
        outputs: dict,
        idx: int,
        img_size: tuple,
        patch_size,
        label_remapper=None,
        cls_tokens = None, 
    ) -> plt.Figure:
        input_tasks = list(inputs.keys())
        output_tasks = list(outputs.keys())
        sequences = input_tasks.copy()
        sequences += [seq for seq in output_tasks if seq not in sequences]
        
        only_images = len(output_tasks) == 1 and "images" in output_tasks
        
        if only_images: 
            num_sequences = inputs['images'].shape[1]
        else:
            num_sequences = len(sequences)
        
        if cls_tokens is not None: 
            num_sequences += 1
        
        fig, axs = plt.subplots(num_sequences, 2, figsize=(15, num_sequences * 5))

        for i, seq in enumerate(sequences):
            cmap = "tab20b" if seq == "seg" else "viridis"
            ax = axs[i] if num_sequences > 1 else axs

            if seq in input_tasks:
                # print(f"{input_tasks=}")
                batch_size = inputs[seq].shape[0]
                input_img = (
                    inputs[seq][idx % batch_size, ..., inputs[seq].shape[-1] // 2]
                    .cpu()
                    .numpy()
                )
                input_img = input_img.squeeze()
                # print(f"inputs[{seq}].shape: {inputs[seq].shape}")
                if only_images: 
                    for j in range(input_img.shape[0]):
                        ax[j, 0].imshow(input_img[j], cmap=cmap)
                        ax[j, 0].set_title(f"input_{seq}")
                else: 
                    ax[0].imshow(input_img, cmap=cmap)
                    ax[0].set_title(f"input_{seq}")

            if seq in output_tasks:
                batch_size = outputs[seq].shape[0]
                if seq == "seg":
                    if label_remapper is not None:
                        outputs[seq] = outputs[seq].sigmoid() > 0.5
                        outputs[seq] = label_remapper(outputs[seq])
                    else:
                        outputs[seq] = outputs[seq].argmax(dim=1)  # old format
                # print(f"outputs[{seq}].shape: {outputs[seq].shape}")
                recon_img = (
                    outputs[seq][idx % batch_size, ..., outputs[seq].shape[-1] // 2]
                    .detach()
                    .cpu()
                    .numpy()
                )
                recon_img = recon_img.squeeze()
                if only_images:
                    for j in range(recon_img.shape[0]):
                        ax[j, 1].imshow(recon_img[j], cmap=cmap)
                        ax[j, 1].set_title(f"reconstructed_{seq}")
                        for x in ax[j]:
                            x.set_yticklabels([])
                            x.set_yticks([])
                            x.set_xticklabels([])
                            x.set_xticks([])
                else:
                    ax[1].imshow(recon_img, cmap=cmap)
                    ax[1].set_title(f"reconstructed_{seq}")
                    for x in ax:
                        x.set_yticklabels([])
                        x.set_yticks([])
                        x.set_xticklabels([])
                        x.set_xticks([])
        
        if cls_tokens is not None:
            # plot cls_tokens with tsne: 
            from sklearn.manifold import TSNE
            tsne = TSNE(n_components=2)
            cls_tokens = cls_tokens.detach().cpu().numpy()
            cls_tokens = tsne.fit_transform(cls_tokens)
            ax = axs[-1] if num_sequences > 1 else axs
            ax[1].scatter(cls_tokens[:, 0], cls_tokens[:, 1])
            ax[1].set_title("cls_tokens")
            ax[1].set_yticklabels([])
        return fig
