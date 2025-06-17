import logging

logger = logging.getLogger(__name__)

from typing import Union, List, Tuple, Dict, Optional

import torch
import torch.nn as nn
from timm.layers import trunc_normal_
from timm.layers.helpers import to_3tuple
from timm.models.vision_transformer import Block
from einops import rearrange
from collections import OrderedDict
from functools import partial
from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig
from omegaconf.listconfig import ListConfig
import math
from models.multimae3d_utils import (
    calc_patchified_dim,
    patchify,
    unpatchify,
    shuffle_patches,
    unshuffle_patches,
    DRLoc,
    generate_dirichlet_masked,
    sample_random_key,
    build_position_embedding,
    get_batch_pos_embed,
    mask_data,
)
from util.setup_functions import resolve_listconfig_of_dicts
from models.multimae3d_adapters import (
    PatchedInputAdapter,
    SpatialOutputAdapter,
    SegmenterOutputAdapter,
    SETROutputAdapter,
    UNETROutputAdapter,
    ConvSpatialOutputAdapter,
    PatchConvSpatialOutputAdapter,
    LinearOutputAdapter,
)
from models import multimae3d_adapters
from util.setup_functions import get_training_type

# =============================================================================
# MultiMAE for 3D data
# =============================================================================


class MultiMAE3D(torch.nn.Module):
    def __init__(
        self,
        input_adapters: Dict[str, nn.Module],
        output_adapters: Dict[str, nn.Module],
        mask_ratio: Dict[str, float],  # TODO: change to Dirichlet distribution
        global_img_size: Union[int, Tuple[int, int, int]] = (240, 240, 160),
        img_size: Union[int, Tuple[int, int, int]] = (224, 224, 160),
        patch_size: Union[int, Tuple[int, int, int]] = (16, 16, 16),
        num_global_tokens: int = 1,
        embed_dim: int = 768,
        num_heads: int = 12,
        depth: int = 12,
        use_dirichlet: bool = False,
        use_seg_masking: bool = False,
        leave_one_out: bool = False,
        dirichlet_alpha: float = 1.0,
        mlp_ratio: float = 4.0,
        pos_embed_type: str = "perceptron",  # TODO: add other positional embedding types
        qkv_bias: bool = True,  # as MultiMAE
        drop_path_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        norm_layer: nn.Module = partial(nn.LayerNorm, eps=1e-6),  # as MultiMAE
        num_drloc_pairs: int = 0,
        token_aggregation: str = None,
        eval_masking: bool = True,
        # return_as_image: bool = False,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        # =====================================================================
        # assertions
        # Input and output adapters need to have fixed order to guarantee
        # correct tokenization and concatenation of tokens
        assert isinstance(
            input_adapters, OrderedDict
        ), "input_adapters must be an OrderedDict"
        assert isinstance(
            output_adapters, OrderedDict
        ), "output_adapters must be an OrderedDict"

        # =====================================================================
        # store additional parameters here:
        self.img_size = to_3tuple(img_size)
        self.patch_size = to_3tuple(patch_size)
        self.num_global_tokens = num_global_tokens
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.depth = depth
        self.use_seg_masking = use_seg_masking
        self.use_dirichlet = use_dirichlet
        self.dirichlet_alpha = dirichlet_alpha
        self.leave_one_out = leave_one_out
        self.mlp_ratio = mlp_ratio
        self.mask_ratio = mask_ratio
        self.pos_embed_type = pos_embed_type
        self.qkv_bias = qkv_bias
        self.num_drloc_pairs = num_drloc_pairs
        # self.return_as_image = return_as_image
        self.token_aggregation = token_aggregation
        self.eval_masking = eval_masking

        self.patchified_dim = calc_patchified_dim(self.img_size, self.patch_size)
        self.num_patches = (
            self.patchified_dim[0] * self.patchified_dim[1] * self.patchified_dim[2]
        )
        print(
            f"img_size: {img_size}, patch_size: {patch_size}, num_patches: {self.num_patches}"
        )

        # =====================================================================
        # init input and output adapters
        for _, input_adapter in input_adapters.items():
            input_adapter.init(embed_dim=embed_dim)
        self.input_adapters = nn.ModuleDict(input_adapters)

        in_channels = (
            self.input_adapters["images"].in_channels
            if "images" in self.input_adapters
            else None
        )
        for _, output_adapter in output_adapters.items():
            output_adapter.init(
                enc_embed_dim=embed_dim,
                enc_depth=self.depth,
                input_tasks=list(self.input_adapters.keys()),
                in_channels=in_channels,
                global_img_size=global_img_size,
            )
        self.output_adapters = nn.ModuleDict(output_adapters)

        # =====================================================================
        # init additional global tokens
        if num_global_tokens > 0:
            self.global_tokens = nn.Parameter(
                torch.randn(num_global_tokens, self.embed_dim)
            )

        # =====================================================================
        # init DRLoc if needed
        if num_drloc_pairs > 0:
            self.drloc = DRLoc(
                img_size=img_size,
                patch_size=patch_size,
                embed_dim=embed_dim,
                mlp_ratio=mlp_ratio,
                normalize_dist=True,
            )

        # =====================================================================
        # init positional_embeddings

        self.pos_embed, self.global_grid_size = build_position_embedding(
            num_patches=self.num_patches,
            embed_dim=embed_dim,
            pos_embed_type=pos_embed_type,
            patchified_dim=self.patchified_dim,
            patch_size=self.patch_size,
            global_img_size=global_img_size,
        )
        # self.global_grid_size = self.patchified_dim
        # if self.pos_embed_type == "perceptron":
        #     self.pos_embed = build_perceptron_position_embedding(
        #         num_patches=self.num_patches, embed_dim=self.embed_dim
        #     )
        # elif pos_embed_type == "sincos":
        #     self.pos_embed = build_3d_sincos_position_embedding(
        #         grid_size=self.patchified_dim, embed_dim=embed_dim
        #     )
        # elif pos_embed_type == "global_sincos":
        #     ## compute pos_embed based on a larger "global" grid
        #     ## any image smaller will be indexed according to position in the global grid
        #     ## should have same voxel spacing!! - otherwise interpolate
        #     self.global_grid_size = calc_patchified_dim(global_img_size, patch_size)
        #     self.pos_embed = build_3d_sincos_position_embedding_as_grid(
        #         grid_size=self.global_grid_size, embed_dim=embed_dim
        #     )
        # else:
        #     raise NotImplementedError(
        #         f"pos_embed_type {self.pos_embed_type} not implemented"
        #     )

        # =====================================================================
        # init encoder transformer blocks
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.encoder = (
            nn.Sequential(
                *[
                    Block(
                        dim=embed_dim,
                        num_heads=num_heads,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        attn_drop=attn_drop_rate,
                        drop_path=dpr[i],
                        act_layer=nn.GELU,  # as MultiMAE
                        norm_layer=norm_layer,  # as MultiMAE
                    )
                    for i in range(depth)
                ]
            )
            if depth > 0
            else None
        )

        # TODO: Weight initialization procedures
        self.initialize_weights()

    def initialize_weights(self):
        if self.num_global_tokens > 0:
            nn.init.normal_(self.global_tokens, std=0.02)

        # Copied from MultiMAE code (3d version), TODO: add source
        self.apply(self._init_weights)
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                if "qkv" in name:
                    # treat the weights of Q, K, V separately
                    val = math.sqrt(
                        6.0 / float(m.weight.shape[0] // 3 + m.weight.shape[1])
                    )
                    nn.init.uniform_(m.weight, -val, val)
                elif "kv" in name:
                    # treat the weights of K, V separately
                    val = math.sqrt(
                        6.0 / float(m.weight.shape[0] // 2 + m.weight.shape[1])
                    )
                    nn.init.uniform_(m.weight, -val, val)
            if isinstance(m, nn.Conv3d):
                if ".proj" in name:
                    # From MAE, initialize projection like nn.Linear (instead of nn.Conv2d)
                    w = m.weight.data
                    nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(
        self,
        x,
        mask_ratio: Union[float, Dict[str, float]] = None,
        permutations: Dict[str, torch.Tensor] = None,
        return_as_image: bool = False,
        use_dirichlet: bool = None,
        dirichlet_alpha: float = None,
        leave_one_out: bool = None,
        # return_as_dict: bool = True,
        return_as_dict: bool = False,
        only_encode: bool = False,
        token_aggregation: str = None,
        use_seg_masking: bool = None,
    ):
        # 1. Patchify input for each task
        # 2. Mask patches for each task (store perm and mask for each task)
        # 3. Tokenize each patch for each task using input adapters
        #   - input adapters should return a tensor of shape (B, N, D)
        #   - all input adapters get same positional embeddings (shared)
        # 4. Concatenate all tokens for each task
        # 5. Pass through transformer
        # 6. Pass through output adapters
        #
        # Possible return values:
        # all outputs, all patches, sel_indices, mask_indices, perm_indices

        # selected_patches, masked_patches, selected_pos_emb and masked_pos_emb are shuffled!
        selected_patches = {}
        masked_patches = {}
        reconstructed_patches = {}
        selected_pos_embed = {}
        masked_pos_embed = {}
        perm_indices = {}
        tokens = {}

        input_img_size = None
        input_patchified_dim = None
        # Tokenize input for each task

        if not (self.training) and not (self.eval_masking):
            use_dirichlet = False if use_dirichlet is None else use_dirichlet
            leave_one_out = False if leave_one_out is None else leave_one_out
            mask_ratio = 0.0 if mask_ratio is None else mask_ratio

        use_seg_masking = (
            self.use_seg_masking if use_seg_masking is None else use_seg_masking
        )
        use_dirichlet = self.use_dirichlet if use_dirichlet is None else use_dirichlet
        dirichlet_alpha = (
                self.dirichlet_alpha if dirichlet_alpha is None else dirichlet_alpha
            )
        leave_one_out = self.leave_one_out if leave_one_out is None else leave_one_out
        token_aggregation = (
            self.token_aggregation if token_aggregation is None else token_aggregation
        )
        if isinstance(self.mask_ratio, dict):
            mask_ratio = self.mask_ratio.copy() if mask_ratio is None else mask_ratio
        else:
            mask_ratio = self.mask_ratio if mask_ratio is None else mask_ratio

        if use_seg_masking:
            mask_mode = "seg"
        elif use_dirichlet:
            mask_mode = "dirichlet"
        else:
            mask_mode = "uniform"
        input_tasks = [task for task in self.input_adapters]
        selected_patches, masked_patches, perm_indices = mask_data(
            batch=x,
            tasks=input_tasks,
            mask_ratio=mask_ratio, 
            mode=mask_mode,
            patch_size=self.patch_size,
            leave_one_out=leave_one_out,
            dirichlet_alpha=dirichlet_alpha,
            permutations=permutations,
        )

        # if leave_one_out:
        #     loo_key = sample_random_key(self.input_adapters)
        #     selected_keys = [
        #         key for key in self.input_adapters.keys() if not key == loo_key
        #     ]
        #     # if isinstance(mask_ratio, float):
        #     #     mask_ratio = {k: mask_ratio for k in self.input_adapters.keys()}
        #     # mask_ratio[loo_key] = 1.0
        # else:
        #     selected_keys = list(self.input_adapters.keys())

        # # this could be prettier, but for now I leve it at that
        # if use_dirichlet:
        #     if isinstance(mask_ratio, dict):
        #         raise NotImplementedError
        #     dirichlet_alpha = (
        #         self.dirichlet_alpha if dirichlet_alpha is None else dirichlet_alpha
        #     )
        #     # dirichlet_mask_ratio = generate_dirichlet_masked(len(self.input_adapters), dirichlet_alpha, mask_ratio)
        #     dirichlet_mask_ratio = generate_dirichlet_masked(
        #         len(selected_keys), dirichlet_alpha, mask_ratio
        #     )
        #     mask_ratio = {
        #         k: dirichlet_mask_ratio[i] for i, k in enumerate(selected_keys)
        #     }

        # if leave_one_out:
        #     if isinstance(mask_ratio, float):
        #         mask_ratio = {k: mask_ratio for k in self.input_adapters.keys()}
        #     mask_ratio[loo_key] = 1.0

        for task in self.input_adapters:

            # # Patchify task
            # patches = patchify(x[task], self.patch_size)
            # # Shuffle patches for masking
            # if permutations is not None:
            #     patches_shuffled, perm_idx = shuffle_patches(
            #         patches, self.patch_size, permutations[task]
            #     )
            # else:
            #     patches_shuffled, perm_idx = shuffle_patches(patches, self.patch_size)

            # perm_indices[task] = perm_idx

            # # Compute number of selected (kept) patches
            # batch_size = patches.shape[0]
            # num_patches = patches.shape[1]

            # if mask_ratio is None:
            #     mr = self.mask_ratio.get(task, mask_ratio)
            #     num_selected_patches = int((1 - mr) * num_patches)
            # else:
            #     if isinstance(mask_ratio, float):
            #         num_selected_patches = int((1 - mask_ratio) * num_patches)
            #     elif isinstance(mask_ratio, dict) or isinstance(mask_ratio, DictConfig):
            #         num_selected_patches = int((1 - mask_ratio[task]) * num_patches)
            #     else:
            #         print(f"mask_ratio type: {type(mask_ratio)}")
            #         raise NotImplementedError

            # # Use the first num_selected_patches of the shuffled patches for selection
            # selected_shuffled_patches = patches_shuffled[:, :num_selected_patches]
            # selected_patches[task] = selected_shuffled_patches

            # # The remaining patches are masked
            # masked_shuffled_patches = patches_shuffled[:, num_selected_patches:]
            # masked_patches[task] = masked_shuffled_patches

            selected_shuffled_patches = selected_patches[task]
            num_selected_patches = selected_shuffled_patches.shape[1]
            # masked_shuffled_patches = masked_patches[task]
            perm_idx = perm_indices[task]
            batch_size = selected_shuffled_patches.shape[0]

            # Tokenize selected patches
            if self.input_adapters[task] is None:
                continue

            if task == "seg":
                selected_shuffled_patches = selected_shuffled_patches.float()
            # print(f"{selected_shuffled_patches.shape=}, {selected_shuffled_patches.dtype=}")
            tokens[task] = self.input_adapters[task](selected_shuffled_patches)

            # check if image has same shape as default. If not interpolte positional embeddings
            input_img_size = x[task].shape[2:]
            input_patchified_dim = calc_patchified_dim(input_img_size, self.patch_size)

            batch_pos_embed, patchified_dim = get_batch_pos_embed(
                batch=x,
                pos_embed=self.pos_embed,
                pos_embed_type=self.pos_embed_type,
                input_patchified_dim=input_patchified_dim,
                global_grid_size=self.global_grid_size,
                patch_size=self.patch_size,
                batch_size=batch_size,
            )

            batch_pos_embed = batch_pos_embed[
                torch.arange(batch_size)[:, None], perm_idx, ...
            ]
            selected_pos_embed[task] = batch_pos_embed[:, :num_selected_patches]
            # masked_batch_pos_embed = batch_pos_embed[:, num_selected_patches:]

            tokens[task] = tokens[task] + selected_pos_embed[task]

        # =====================================================================
        # Concatenate tokens for each task
        task_order = list(tokens.keys())
        task_ranges = OrderedDict()  # store the range of tokens for each task

        # Calculate the range of tokens for each task
        lower_bound = self.num_global_tokens
        for task in task_order:
            upper_bound = lower_bound + tokens[task].shape[1]
            task_ranges[task] = (lower_bound, upper_bound)
            lower_bound = upper_bound

        # Stack input tokens
        input_tokens = torch.cat([tokens[task] for task in task_order], dim=1)

        # Add [CLS] token(s)
        if self.num_global_tokens > 0:
            # Repeat global tokens for each batch element
            batch_global_tokens = self.global_tokens.repeat(input_tokens.shape[0], 1, 1)
            input_tokens = torch.cat([batch_global_tokens, input_tokens], dim=1)

        # =====================================================================
        # Pass through transformer
        encoder_tokens = []
        x_hat = input_tokens
        if self.encoder is None:
            encoder_tokens = [input_tokens]
        else:
            for encoder_block in self.encoder:
                x_hat = encoder_block(x_hat)
                encoder_tokens.append(x_hat)

        if only_encode:
            if token_aggregation is None:
                return encoder_tokens
            if token_aggregation == "cls":
                return [enc[:, : self.num_global_tokens, ...] for enc in encoder_tokens]
            if token_aggregation == "mean":
                return [enc.mean(dim=1) for enc in encoder_tokens]

        # =====================================================================
        # Pass through DRLoc if needed
        if self.num_drloc_pairs > 0:
            pred_distances, distances = self.drloc(
                encoder_tokens[-1], perm_indices, task_ranges, self.num_drloc_pairs
            )

        # =====================================================================
        # Pass through output adapters

        # if self.num_global_tokens > 0:
        #     encoder_global_tokens = encoder_tokens[-1][:, : self.num_global_tokens]

        # Output adapters
        # patchified_dim = (
        #     None
        #     if input_patchified_dim == self.patchified_dim
        #     else input_patchified_dim
        # )
        for task, output_adapter in self.output_adapters.items():
            # num_masked_tokens = masked_patches[task].shape[1]
            task_range = task_ranges[task] if task in task_ranges else None
            perm_index = perm_indices[task] if task in perm_indices else None
            if hasattr(output_adapter, 'unetr_use_input'):  
                if len(self.input_adapters) == 1: 
                    perm_index = perm_indices[list(self.input_adapters.keys())[0]] if perm_index is None else perm_index
                else: 
                    perm_index = perm_indices if perm_index is None else perm_index
                    task_range = task_ranges if task_range is None else task_range
            
            output_patches = output_adapter(
                encoder_tokens,
                task_range,
                perm_index,
                patchified_dim,
                batch=x,
            )
            # recon_patches = output_patches[:, :num_masked_tokens]
            # reconstructed_patches[task] = recon_patches
            num_selected_patches = (
                selected_patches[task].shape[1] if task in selected_patches else 0
            )
            num_masked_patches = output_patches.shape[1] - num_selected_patches
            if task in masked_patches:
                masked_patches[task] = masked_patches[task][
                    :, :num_masked_patches
                ]  # remove the patches ignored by the decoder

            if (
                return_as_image and output_adapter.visualizable
            ):  # only for testing, needs full size
                if perm_index is not None and isinstance(perm_index, torch.Tensor):
                    # print(f"has perm_idx")
                    output_patches = unshuffle_patches(output_patches, perm_index)
                # output_patches = unpatchify(output_patches, self.img_size, self.patch_size)
                output_patches = unpatchify(
                    output_patches, input_img_size, self.patch_size
                )

            reconstructed_patches[task] = output_patches

        # if return_as_image is true, unshuffle and unpatchify the selected
        # nput patches with zeros for masked patches
        if return_as_image:
            for task in selected_patches:
                # masked_patches can also be empty but has an entry in the dict
                if task in masked_patches:
                    patches = torch.cat(
                        [
                            selected_patches[task],
                            torch.zeros_like(masked_patches[task]),
                        ],
                        dim=1,
                    )
                    patches = unshuffle_patches(patches, perm_indices[task])
                    patches = unpatchify(patches, input_img_size, self.patch_size)
                    selected_patches[task] = (
                        patches  # overwrite selected patches with full size image of selected and masked (zeros)
                    )
                else:
                    # print(f"{task} NOT in masked_patches")
                    pass
                    # selected_patches[task] = torch.zeros_like(output_patches)

        if return_as_dict:
            return_dict = {
                "selected_patches": selected_patches,
                "masked_patches": masked_patches,
                "perm_indices": perm_indices,
                "tokens": tokens,
                "encoder_tokens": encoder_tokens,
                "pred_distances": pred_distances if self.num_drloc_pairs > 0 else None,
                "distances": distances if self.num_drloc_pairs > 0 else None,
                "task_ranges": task_ranges,
                "reconstructed_patches": reconstructed_patches,
            }
            return return_dict
        else:
            return (
                selected_patches,
                masked_patches,
                perm_indices,
                tokens,
                encoder_tokens,
                pred_distances if self.num_drloc_pairs > 0 else None,
                distances if self.num_drloc_pairs > 0 else None,
                task_ranges,
                reconstructed_patches,
            )


# =============================================================================
# Model creation function for MRI case
def create_multimae(
    cfg: OmegaConf,
    img_size: Union[int, Tuple[int, int, int]],
    patch_size: Union[int, Tuple[int, int, int]],
    embed_dim: int,
    mask_ratio: Union[float, Dict[str, float]],
    num_global_tokens: int = 1,
    pos_embed_type: str = "sincos",
    depth: int = 12,
    num_heads: int = 12,
    use_seg_masking: bool = False, 
    use_dirichlet: bool = False,
    dirichlet_alpha: float = 1.0,
    leave_one_out: bool = False,
    global_img_size: List[int] = [240, 240, 160], 
    # input_has_learnable_embed: bool = False,
    # decoder_depth: int = 3,
    # decoder_num_heads: int = 12,
    # decoder_embed_dim: int = 768,
    # decoder_num_learnable_tokens: bool = 0,
    # decoder_has_learnable_embed: bool = False,
    # decoder_reconstruct_rate: float = 0.6,
    # decoder_reconstruct_all_testing: bool = True,
    # use_x_attn_block: bool = True,
    num_drloc_pairs: int = 0,
    # num_seg_classes: int = 3,
    input_tasks: List[str] = None,
    output_tasks: List[str] = None,
    # return_as_image: bool = False,
    # seg_output_adapter_type: str = "spatial",
    **kwargs,
):

    encoder_pos_embed_type = cfg.model.model_params.get(
        "encoder_pos_embed_type", pos_embed_type
    )

    # prepare input adpaters
    print(f"\nInstantiate input adapters")
    input_adapters = instantiate_input_adapters(cfg, **cfg.model.model_params)
    print(f"\nInstantiate output adapters")
    output_adapters = instantiate_output_adapters(cfg, **cfg.model.model_params)
    # input_tasks = input_tasks if input_tasks is not None else cfg.datasets.sequences_to_use

    # if isinstance(mask_ratio, float):
    #     mask_ratio = {task: mask_ratio for task in input_tasks}

    print(f"\n{' Instantiate MultiMAE3D '}")
    return MultiMAE3D(
        input_adapters=input_adapters,
        output_adapters=output_adapters,
        img_size=img_size,
        patch_size=patch_size,
        embed_dim=embed_dim,
        mask_ratio=mask_ratio,
        depth=depth,
        num_heads=num_heads,
        num_global_tokens=num_global_tokens,
        pos_embed_type=encoder_pos_embed_type,
        num_drloc_pairs=num_drloc_pairs,
        use_seg_masking=use_seg_masking, 
        use_dirichlet=use_dirichlet,
        dirichlet_alpha=dirichlet_alpha,
        leave_one_out=leave_one_out,
        global_img_size=global_img_size, 
        # return_as_image=return_as_image
    )


def instantiate_input_adapters(
    cfg: OmegaConf,
    img_size: Union[int, Tuple[int, int, int]],
    patch_size: Union[int, Tuple[int, int, int]],
    in_channels: int = 1,
    input_tasks: List[str] = None,
    embed_dim: int = 768,
    input_has_learnable_embed: bool = False,
    **kwawrgs,
):
    input_tasks = (
        input_tasks if input_tasks is not None else cfg.datasets.sequences_to_use
    )
    training_type = get_training_type(cfg)

    input_adapters = []
    for task in input_tasks:
        task_in_channels = (
            cfg.model.model_params.num_seg_classes
            if (task == "seg")
            and (
                ("multilabel" in training_type)
                or cfg.model.model_params.get("multilabel", False)
            )
            else in_channels
        )
        adapter = PatchedInputAdapter(
            task_in_channels,
            img_size,
            patch_size,
            embed_dim=embed_dim,
            has_learnable_embed=input_has_learnable_embed,
        )
        input_adapters.append((task, adapter))
    return OrderedDict(input_adapters)


def instantiate_output_adapters(
    cfg: OmegaConf,
    img_size: Union[int, Tuple[int, int, int]],
    patch_size: Union[int, Tuple[int, int, int]],
    out_channels: int = 1,
    output_tasks: List[str] = None,
    decoder_embed_dim: int = 256,
    num_seg_classes: int = 3,
    pos_embed_type: str = "perceptron",
    decoder_pos_embed_type: str = None,
    decoder_depth: int = 3,
    decoeder_num_heads: int = 4,
    decoder_num_learnable_tokens: bool = 0,
    decoder_has_learnable_embed: bool = False,
    decoder_reconstruct_rate: float = 0.6,
    decoder_reconstruct_all_testing: bool = True,
    use_x_attn_block: bool = True,
    attn_type: str = None,
    seg_output_adapter_type: str = "spatial",
    output_adapter_type: str = "spatial",
    segmenter_patch_div: int = 1,
    classifier: Optional[str] = None,
    num_classes: Optional[str] = None,
    unetr_use_input: bool = False,
    setr_interpolation_mode: str = "nearest",
    setr_embed_dim: int = None,
    setr_version: int = 1,
    multimodal: bool = True,
    unetr_version: int = 1,
    **kwargs,
):

    training_type = get_training_type(cfg)
    adapter_opts = {
        "img_size": img_size,
        "patch_size": patch_size,
        "embed_dim": decoder_embed_dim,
        "num_heads": decoeder_num_heads,
        "depth": decoder_depth,
        "num_learnable_tokens": decoder_num_learnable_tokens,
        "has_learnable_embed": decoder_has_learnable_embed,
        # 'use_x_attn_block': use_x_attn_block,
        "attn_type": attn_type,
        "pos_embed_type": (
            decoder_pos_embed_type
            if decoder_pos_embed_type is not None
            else pos_embed_type
        ),
        "reconstruct_rate": decoder_reconstruct_rate,
        "reconstruct_all_testing": decoder_reconstruct_all_testing,
        "segmenter_patch_div": segmenter_patch_div,
        "unetr_use_input": unetr_use_input,
        "setr_interpolation_mode": setr_interpolation_mode,
        "setr_embed_dim": setr_embed_dim,
        "setr_version": setr_version,
        "multimodal": multimodal,
        "unetr_version": unetr_version,
        "num_classes": num_classes,
    }

    # for backwards compatibility
    ADAPTERS = {
        "spatial": SpatialOutputAdapter,
        "segmenter": SegmenterOutputAdapter,
        "setr": SETROutputAdapter,
        "unetr": UNETROutputAdapter,
        "conv_spatial": ConvSpatialOutputAdapter,
        "patch_conv_spatial": PatchConvSpatialOutputAdapter,
        "linear": LinearOutputAdapter,
    }

    output_tasks = (
        output_tasks if output_tasks is not None else cfg.datasets.sequences_to_use
    )
    output_adapters = []

    task_opts = {}
    if isinstance(output_tasks[0], str):
        output_tasks = [
            (
                task,
                ADAPTERS[
                    seg_output_adapter_type if task == "seg" else output_adapter_type
                ],
            )
            for task in output_tasks
        ]
    else:
        output_tasks = resolve_listconfig_of_dicts(output_tasks)
        for task, value in output_tasks.items():
            if isinstance(value, ListConfig):
                value = resolve_listconfig_of_dicts(value)
                task_adapter = value["type"]
                task_opts[task] = {k: v for k, v in value.items() if k != "type"}
            else:
                task_adapter = value
                task_opts = {}
            output_tasks[task] = task_adapter
        output_tasks = [
            (task, getattr(multimae3d_adapters, task_adapter))
            for task, task_adapter in output_tasks.items()
        ]

    for task, adapter in output_tasks:
        print(f"- Initialize {task} output adapter:")
        print(f"\t- type: {adapter}")
        print(f"\t- opts: {task_opts.get(task, {})}")
        task_out_channels = num_seg_classes if task == "seg" else out_channels
        task_in_channels = (
            num_seg_classes if "multilabel" in training_type and task == "seg" else 1
        )
        # adapter_type = seg_output_adapter_type if task == 'seg' else output_adapter_type
        # if adapter_type in ADAPTERS:
        #     adapter = ADAPTERS[adapter_type]
        # else:
        #     adapter = getattr(multimae3d_adapters, adapter_type)
        opts = task_opts.get(task, {})
        for key, value in adapter_opts.items():
            if key not in opts:
                opts[key] = value
        if "in_channels" not in opts:
            opts["in_channels"] = task_in_channels
        if "out_channels" not in opts:
            opts["out_channels"] = task_out_channels

        print(f"\t- expanded opts: {opts=}")

        adapter = adapter(**opts)
        output_adapters.append((task, adapter))

    if classifier == "linear":
        print(f"classifier")
        assert (
            num_classes is not None
        ), "classification adapter requires number of classes specified"
        adapter = LinearOutputAdapter(
            num_classes=num_classes,
        )
        output_adapters.append(("label", adapter))
    print(f"\nOutput Adapters: {[adapter[0] for adapter in output_adapters]}")

    return OrderedDict(output_adapters)
