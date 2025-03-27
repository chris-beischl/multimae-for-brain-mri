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
    unshuffle_patches,
    unpatchify,
    patchify,
    shuffle_patches,
)
from loss.crossentropyloss import CrossEntropyLoss


# class MultiMAETrainer(BaseTrainer):
class MultiMAESegmentationTrainer(MultiMAEBaseTrainer):
    def __init__(self, cfg, multilabel: bool = False):
        super().__init__(cfg)

        self.multilabel = multilabel
        self._get_metrics()
        self.save_hyperparameters(cfg, ignore="model")
        self.label_remapper = MultiLabelsToBraTSClasses()

    def _get_metrics(self):

        self.metrics = torch.nn.ModuleDict(
            {
                "seg": torch.nn.ModuleDict(
                    {
                        "dsc": DiceScore(
                            num_classes=self.model.output_adapters.seg.out_channels,
                            average="macro",
                            # ignore_index=0
                            # input_format='index'
                        ),
                    }
                )
            }
        )

    def _training_loss(self, outputs: dict, batch: dict) -> tuple:
        selected_patches = outputs["selected_patches"]
        masked_patches = outputs["masked_patches"]
        perm_indices = outputs["perm_indices"]
        reconstructed_patches = outputs["reconstructed_patches"]

        preds_targets = []
        preds_seg = None
        targets_seg = None

        for task, reconstructed in reconstructed_patches.items():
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
                reconstructed = unpatchify(
                    reconstructed, self.model.img_size, self.model.patch_size
                )
                target = batch[task]
            else:
                reconstructed = rearrange(reconstructed, "b l c h w d -> (b l) c h w d")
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

        return total_loss

    def training_step(self, batch: dict, batch_idx: int) -> dict:
        outputs = self.model(
            batch, return_as_image=False, return_as_dict=True
        )  # patch space okay for training
        total_loss = self._training_loss(outputs, batch)

        self.log("loss/train", total_loss, on_step=False, on_epoch=True, sync_dist=True)

        return total_loss

    def on_validation_epoch_start(self) -> None:
        self.random_batch_idx = randint(0, len(self.trainer.val_dataloaders[0]) - 1)
        self.random_idx = randint(0, self.trainer.val_dataloaders[0].batch_size - 1)

    def on_test_epoch_start(self) -> None:
        self.test_random_batch_idx = randint(
            0, len(self.trainer.test_dataloaders[0]) - 1
        )
        self.test_random_idx = randint(
            0, self.trainer.test_dataloaders[0].batch_size - 1
        )
        # return self.on_validation_epoch_start()

    def validation_step(self, batch: dict, batch_idx: int) -> dict:
        outputs = self.model(
            batch, return_as_image=True, return_as_dict=True
        )  # val metrics are calculated in image space
        # reconstructed = outputs[-1]
        reconstructed = outputs["reconstructed_patches"]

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

        total_loss, _ = self.loss(pairs)
        self.log(
            "loss/val",
            total_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        if batch_idx == self.random_batch_idx:
            # outputs[0] is image with selected patches & zeros for masked
            selected_with_masked = outputs['selected_patches']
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
                label_remapper = self.label_remapper if self.multilabel else None
                fig = MultiMAESegmentationTrainer.visualize_reconstructions(
                    inputs,
                    outputs,
                    self.random_idx,
                    self.model.img_size,
                    self.model.patch_size,
                    label_remapper,
                )
                if self.logger:
                    self.logger.log_image(key="reconstructions", images=[fig])

    def test_step(self, batch: dict, batch_idx: int) -> dict:
        outputs = self.model(
            batch, return_as_image=True
        )  # calculate val metrics in image space
        reconstructed = outputs['reconstructed_patches']
        # reconstructed = outputs[-1]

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
            selected_with_masked = outputs['selected_patches']
            # selected_with_masked = outputs[0]
            label_remapper = self.label_remapper if self.multilabel else None
            fig = MultiMAESegmentationTrainer.visualize_reconstructions(
                selected_with_masked,
                reconstructed,
                self.test_random_idx,
                self.model.img_size,
                self.model.patch_size,
                label_remapper,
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
    ) -> plt.Figure:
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
                input_img = (
                    inputs[seq][idx % batch_size, 0, ..., inputs[seq].shape[-1] // 2]
                    .cpu()
                    .numpy()
                )
                # print(f"inputs[{seq}].shape: {inputs[seq].shape}")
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
                ax[1].imshow(recon_img, cmap=cmap)
                ax[1].set_title(f"reconstructed_{seq}")
                for x in ax:
                    x.set_yticklabels([])
                    x.set_yticks([])
                    x.set_xticklabels([])
                    x.set_xticks([])
        return fig
