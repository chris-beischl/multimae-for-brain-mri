import logging

logger = logging.getLogger(__name__)

from typing import Union, List, Tuple, Dict, Optional

import torch
import torch.nn as nn
from timm.layers import trunc_normal_
from timm.layers.helpers import to_3tuple
from timm.models.vision_transformer import Block
from einops import rearrange
from functools import partial
import math
# from pytorch_lightning.utilities.model_summary import LayerSummary
from models.multimae3d_utils import (
    calc_patchified_dim,
    patchify,
    unpatchify,
    shuffle_patches,
    unshuffle_patches,
    build_3d_sincos_position_embedding,
    build_perceptron_position_embedding,
    interpolate_pos_embed,
    CrossAttention,
    AttentionBlock,
    FullAttention,
    pop_range, 
)
import models.multimae3d_unetr as UNETR


# =============================================================================
# Input and output adapters
class PatchedInputAdapter(nn.Module):
    def __init__(
        self,
        in_channels: int,
        img_size: Union[int, Tuple[int, int, int]],
        patch_size: Union[int, Tuple[int, int, int]],
        embed_dim: Optional[int] = None,
        has_learnable_embed: bool = False,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.in_channels = in_channels
        self.img_size = to_3tuple(img_size)
        self.patch_size = to_3tuple(patch_size)
        self.embed_dim = embed_dim
        self.has_learnable_embed = has_learnable_embed

        self.patchified_dim = calc_patchified_dim(self.img_size, self.patch_size)
        self.num_patches = (
            self.patchified_dim[0] * self.patchified_dim[1] * self.patchified_dim[2]
        )

        if self.embed_dim is not None:
            self.init(embed_dim=embed_dim)

    def init(self, embed_dim: int, *args, **kwarks):
        # init is called by the MultiMAE model to initialize the enbedding sizes
        # This makes initialization of the model easier
        self.embed_dim = embed_dim

        if self.has_learnable_embed:
            self.learnable_embed = nn.Parameter(torch.randn(1, 1, embed_dim))

        # project patches to embedding dim
        # acts as a linear layer for each patch
        self.proj = torch.nn.Conv3d(
            self.in_channels,
            embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

    def forward(self, x):
        b = x.shape[0]
        x = rearrange(x, "b t c x y z -> (b t) c x y z")
        x = self.proj(x)
        x = rearrange(x, "(b t) c x y z -> b t c x y z", b=b)
        x = x.squeeze()
        if self.has_learnable_embed:
            x = x + self.learnable_embed
        return x


class SpatialOutputAdapter(nn.Module):
    def __init__(
        self,
        out_channels: int,
        img_size: Union[int, Tuple[int, int, int]] = (224, 224, 160),
        patch_size: Union[int, Tuple[int, int, int]] = (16, 16, 16),
        enc_embed_dim: Optional[int] = None,
        embed_dim: int = 768,
        num_heads: int = 8,  # as MultiMAE
        depth: int = 2,  # as MultiMAE
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,  # as MultiMAE
        drop_path_rate: float = 0.0,  # as MultiMAE
        attn_drop_rate: float = 0.0,  # as MultiMAE
        norm_layer: nn.Module = partial(nn.LayerNorm, eps=1e-6),
        use_x_attn_block: bool = False,
        attn_type: str = None, 
        num_learnable_tokens: int = 0,  # MultiMAE has learnable_pos_emb not learnable_tokens, but I first test if we can use same pos embedding for all modalities
        has_learnable_embed: bool = False,
        pos_embed_type: str = "perceptron",
        reconstruct_rate: float = 1.0,  # among the masked tokens, how many are reconstructed
        reconstruct_all_testing: bool = True,  # if True, all tokens are reconstructed during testing
        *args,
        **kwargs,
    ):
        # super().__init__(*args, **kwargs)
        super().__init__()

        # =====================================================================
        # store additional parameters here:
        self.out_channels = out_channels
        self.img_size = to_3tuple(img_size)
        self.patch_size = to_3tuple(patch_size)
        self.enc_embed_dim = enc_embed_dim
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.depth = depth
        self.mlp_ratio = mlp_ratio  # can be removed here
        self.qkv_bias = qkv_bias  # can be removed here
        self.drop_path_rate = drop_path_rate  # can be removed here
        self.attn_drop_rate = attn_drop_rate  # can be removed here
        self.norm_layer = norm_layer  # can be removed here
        self.pos_embed_type = pos_embed_type
        self.reconstruct_rate = reconstruct_rate
        self.reconstruct_all_testing = reconstruct_all_testing
        # if attn_type is specified, overwrite use_x_attn_block
        # this way we retain backwards compatibility while allowing for new features. 
        # At the moment, attn_type can be "default", "cross" or "full"
        self.use_x_attn_block = use_x_attn_block if attn_type is None else not(attn_type == "default")
        self.attn_type = attn_type 
        self.num_learnable_tokens = num_learnable_tokens
        self.has_learnable_embed = has_learnable_embed
        self.patchified_dim = calc_patchified_dim(self.img_size, self.patch_size)
        self.num_patches = (
            self.patchified_dim[0] * self.patchified_dim[1] * self.patchified_dim[2]
        )

        # =====================================================================
        # like cls_token
        if self.num_learnable_tokens > 0:
            self.learnable_tokens = nn.Parameter(
                torch.randn(1, self.num_learnable_tokens, embed_dim)
            )

        # embedding that is added to each token for this task
        self.init_pos_embed()
        if self.has_learnable_embed:
            self.learnable_embed = nn.Parameter(torch.randn(1, 1, embed_dim))

        self.mask_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        torch.nn.init.normal_(self.mask_token, std=0.02)  # as MAE

        # =====================================================================
        # initialize main part of model here
        self.init_transformer()

        # number of values in each patch
        self.dim_patch = (
            self.patch_size[0]
            * self.patch_size[1]
            * self.patch_size[2]
            * self.out_channels
        )
        self.out_proj = nn.Linear(embed_dim, self.dim_patch)

        if self.enc_embed_dim is not None:
            self.init(enc_embed_dim=enc_embed_dim)

    def init_pos_embed(self):
        # positional embedding
        if self.pos_embed_type == "perceptron":
            self.pos_embed = build_perceptron_position_embedding(
                num_patches=self.patchified_dim[0]
                * self.patchified_dim[1]
                * self.patchified_dim[2],
                embed_dim=self.embed_dim,
            )
        elif self.pos_embed_type == "sincos":
            self.pos_embed = build_3d_sincos_position_embedding(
                grid_size=self.patchified_dim, embed_dim=self.embed_dim
            )
        else:
            raise NotImplementedError(
                f"pos_embed_type {self.pos_embed_type} not implemented"
            )

    def init_transformer(self):
        if self.use_x_attn_block:
            logging.info("Using CrossAttentionBlock")
            # my contribution, use CrossAttention for every Attention step
            # in decoder
            if self.depth > 0:
                dpr = [
                    x.item() for x in torch.linspace(0, self.drop_path_rate, self.depth)
                ]
                self.blocks = nn.ModuleList(
                    [
                        AttentionBlock(
                            dim=self.embed_dim,
                            num_heads=self.num_heads,
                            mlp_ratio=self.mlp_ratio,
                            qkv_bias=self.qkv_bias,
                            attn_drop=self.attn_drop_rate,
                            drop_path=dpr[i],
                            act_layer=nn.GELU,  # as MultiMAE
                            norm_layer=self.norm_layer,  # as MultiMAE
                            attn_type=self.attn_type, 
                        )
                        for i in range(self.depth)
                    ]
                )
            else:
                self.blocks = nn.Identity()
        else:
            logging.info("Using normal MultiMAE decoder architecture")
            # MultiMAE version, uses CrossAttention followed by normal transformer blocks
            self.xattn = CrossAttention(
                dim=self.embed_dim,
                num_heads=self.num_heads,
                qkv_bias=self.qkv_bias,
                attn_drop=self.attn_drop_rate,
                # proj_drop=drop_rate ?
            )
            self.context_norm = self.norm_layer(self.embed_dim)
            self.query_norm = self.norm_layer(self.embed_dim)
            self.out_norm = self.norm_layer(self.embed_dim)
            # self.block_norm = norm_layer(embed_dim)

            mlp_hidden_dim = int(self.embed_dim * self.mlp_ratio)
            self.mlp = nn.Sequential(
                nn.Linear(self.embed_dim, mlp_hidden_dim),
                nn.GELU(),
                nn.Linear(mlp_hidden_dim, self.embed_dim),
            )

            if self.depth > 0:
                dpr = [
                    x.item() for x in torch.linspace(0, self.drop_path_rate, self.depth)
                ]
                self.blocks = nn.Sequential(
                    *[
                        Block(
                            dim=self.embed_dim,
                            num_heads=self.num_heads,
                            mlp_ratio=self.mlp_ratio,
                            qkv_bias=self.qkv_bias,
                            attn_drop=self.attn_drop_rate,
                            drop_path=dpr[i],
                            act_layer=nn.GELU,  # as MultiMAE
                            norm_layer=self.norm_layer,  # as MultiMAE
                        )
                        for i in range(self.depth)
                    ]
                )
            else:
                self.blocks = nn.Identity()

    def init(self, enc_embed_dim: int, *args, **kwarks):
        self.enc_embed_dim = enc_embed_dim
        self.proj_context = nn.Linear(enc_embed_dim, self.embed_dim)

    def _process_tokens(
        self,
        encoder_tokens,
        task_range: Optional[Tuple[int, int]],
        perm_idx: Optional[torch.Tensor],
        patchified_dim: Tuple[int, int, int] = None,
        return_all_layers: bool = False, 
    ):
        # task range contains the range in encoder tokens which belong to this task
        # if task_range is not None:
        #     num_selected_tokens = task_range[1] - task_range[0]
        # else:
        #     # if task is not in the encoder tokens, all query tokens will be masked
        #     num_selected_tokens = 0

        # if SpatialOutputAdapter receives a list of encoder tokens (for each 
        # encoder block one), it uses the last layer
        if isinstance(encoder_tokens, list): 
            encoder_tokens = encoder_tokens[-1]
        
        num_selected_tokens = (
            task_range[1] - task_range[0] if task_range is not None else 0
        )

        num_patches = (
            self.num_patches
            if patchified_dim is None
            else patchified_dim[0] * patchified_dim[1] * patchified_dim[2]
        )
        num_masked_tokens = num_patches - num_selected_tokens  # put select ratio here
        if not self.training and self.reconstruct_all_testing:
            reconstruct_rate = 1.0
        else:
            reconstruct_rate = self.reconstruct_rate

        num_masked_tokens = int(num_masked_tokens * reconstruct_rate)

        batch_size = encoder_tokens.shape[0]

        # project encoder tokens to embedding dim of this task
        context_tokens = self.proj_context(encoder_tokens)

        # repeat mask token for each masked token from the input.
        # If this task is not part of the encoder tokens, all tokens will be masked
        masked_tokens = self.mask_token.repeat(batch_size, num_masked_tokens, 1)

        # apply same positional embedding to all batches in this task
        pos_embed = (
            self.pos_embed
            if patchified_dim is None
            else interpolate_pos_embed(
                self.pos_embed, self.patchified_dim, patchified_dim
            )
        )
        batch_pos_embed = pos_embed.repeat(batch_size, 1, 1)

        # shuffle positional embeddings in the same way as patches
        # only necessary (and possible) if there are selected tokens
        # if num_selected_tokens > 0:
        #     batch_pos_embed = batch_pos_embed[
        #         torch.arange(batch_size)[:, None], perm_idx, ...
        #     ]
        if perm_idx is not None: 
            batch_pos_embed = batch_pos_embed[
                torch.arange(batch_size)[:, None], perm_idx, ...
            ]

        batch_pos_embed = batch_pos_embed[
            :, : num_selected_tokens + num_masked_tokens, ...
        ]
        # the query only uses context tokens specific for this task
        # if task is not in the encoder tokens, all query tokens will be masked
        if task_range is not None:
            if self.attn_type == "full": 
                queries, context_tokens = pop_range(context_tokens, task_range)
            else:
                queries = context_tokens[:, task_range[0] : task_range[1]]
            queries = torch.cat([queries, masked_tokens], dim=1)
        else:
            queries = masked_tokens
        # add positional embedding to queries
        queries = queries + batch_pos_embed

        # add learnable tokens for this task
        if self.num_learnable_tokens > 0:
            learnable_tokens = self.learnable_tokens.repeat(batch_size, 1, 1)
            queries = torch.cat([learnable_tokens, queries], dim=1)

        # add learnable embedding to queries
        if self.has_learnable_embed:
            queries = queries + self.learnable_embed

        all_tokens = []
        if self.depth > 0: 
            if self.use_x_attn_block:
                # uses cross attention blocks instead of single cross attention
                # followed by normal transformer blocks
                x = queries
                for block in self.blocks:
                    x = block(x, context_tokens)
                    if return_all_layers: 
                        all_tokens.append(x)
            else:
                x = self.xattn(self.query_norm(queries), self.context_norm(context_tokens))
                x = x + self.mlp(self.out_norm(x))
                
                for block in self.blocks: 
                    x = block(x)
                    if return_all_layers: 
                        all_tokens.append(x)    
                # x = self.blocks(x)
            return all_tokens if return_all_layers else x
        else: 
            return [queries] if return_all_layers else queries

    def forward(
        self,
        encoder_tokens,
        task_range: Optional[Tuple[int, int]],
        perm_idx: Optional[torch.Tensor],
        patchified_dim: Tuple[int, int, int] = None,
        *args, 
        **kwargs
    ):
        x = self._process_tokens(encoder_tokens, task_range, perm_idx, patchified_dim)

        # remove learnable tokens
        if self.num_learnable_tokens > 0:
            learnable_tokens = x[:, : self.num_learnable_tokens, ...]
            x = x[:, self.num_learnable_tokens :, ...]

        # project token to number of values in one patch
        x = self.out_proj(x)

        # rearrange projected tokens to patch shape
        x = rearrange(
            x,
            "b t (c x y z) -> b t c x y z",
            x=self.patch_size[0],
            y=self.patch_size[1],
            z=self.patch_size[2],
        )

        return x


class SegmenterOutputAdapter(nn.Module):
    def __init__(
        self,
        out_channels: int,
        img_size: Union[int, Tuple[int, int, int]] = (224, 224, 160),
        patch_size: Union[int, Tuple[int, int, int]] = (16, 16, 16),
        enc_embed_dim: Optional[int] = None,
        embed_dim: int = 768,
        num_heads: int = 12,
        depth: int = 2,  # as MultiMAE
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,  # as MultiMAE
        drop_path_rate: float = 0.0,  # as MultiMAE
        attn_drop_rate: float = 0.0,  # as MultiMAE
        norm_layer: nn.Module = partial(nn.LayerNorm, eps=1e-6),
        # use_x_attn_block: bool = False,
        attn_type: str = None, 
        num_learnable_tokens: int = 0,  # MultiMAE has learnable_pos_emb not learnable_tokens, but I first test if we can use same pos embedding for all modalities
        has_learnable_embed: bool = False,
        pos_embed_type: str = "perceptron",
        reconstruct_rate: float = 1.0,  # among the masked tokens, how many are reconstructed
        reconstruct_all_testing: bool = True,  # if True, all tokens are reconstructed during testing
        segmenter_patch_div: int = 1,
        *args,
        **kwargs,
    ):
        super().__init__()

        # =====================================================================
        # store additional parameters here:
        # self.num_classes = num_classes
        self.out_channels = out_channels
        self.img_size = to_3tuple(img_size)
        self.patch_size = to_3tuple(patch_size)
        self.enc_embed_dim = enc_embed_dim
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.depth = depth
        self.reconstruct_rate = reconstruct_rate
        self.reconstruct_all_testing = reconstruct_all_testing
        # self.use_x_attn_block = use_x_attn_block
        self.attn_type = attn_type
        self.num_learnable_tokens = num_learnable_tokens
        self.has_learnable_embed = has_learnable_embed
        self.patchified_dim = calc_patchified_dim(self.img_size, self.patch_size)
        self.num_patches = (
            self.patchified_dim[0] * self.patchified_dim[1] * self.patchified_dim[2]
        )
        self.segmenter_patch_div = segmenter_patch_div
        self.scale = embed_dim**-0.5

        # =====================================================================
        # self.cls_tokens = nn.Parameter(torch.randn(1, num_classes, embed_dim))
        # trunc_normal_(self.cls_tokens, std=0.02)

        self.patch_proj = nn.Parameter(
            self.scale
            * torch.randn(self.embed_dim, self.embed_dim * segmenter_patch_div**3)
        )
        self.classes_proj = nn.Parameter(
            self.scale * torch.randn(self.embed_dim, self.embed_dim)
        )

        self.mask_norm = norm_layer(out_channels)

        self.spatial_output_adapter = SpatialOutputAdapter(
            out_channels=out_channels,
            img_size=img_size,
            patch_size=patch_size,
            enc_embed_dim=enc_embed_dim,
            embed_dim=embed_dim,
            num_heads=num_heads,
            depth=depth,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop_path_rate=drop_path_rate,
            attn_drop_rate=attn_drop_rate,
            norm_layer=norm_layer,
            # use_x_attn_block=use_x_attn_block,
            attn_type=attn_type, 
            num_learnable_tokens=out_channels,
            has_learnable_embed=has_learnable_embed,
            pos_embed_type=pos_embed_type,
            reconstruct_rate=reconstruct_rate,
            reconstruct_all_testing=reconstruct_all_testing,
        )

    def init(self, enc_embed_dim: int, *args, **kwarks):
        self.enc_embed_dim = enc_embed_dim
        self.spatial_output_adapter.init(enc_embed_dim=enc_embed_dim)

    def forward(
        self,
        encoder_tokens,
        task_range: Optional[Tuple[int, int]],
        perm_idx: Optional[torch.Tensor],
        patchified_dim: Tuple[int, int, int] = None,
        *args, 
        **kwargs
    ):

        x = self.spatial_output_adapter._process_tokens(
            encoder_tokens, task_range, perm_idx, patchified_dim
        )

        if not self.training and self.reconstruct_all_testing:
            reconstruct_rate = 1.0
        else:
            reconstruct_rate = self.reconstruct_rate

        num_patches = (
            self.num_patches
            if patchified_dim is None
            else patchified_dim[0] * patchified_dim[1] * patchified_dim[2]
        )

        batch_size = x.shape[0]

        # split cls token from other tokens
        cls_seg_feat = x[:, : self.out_channels, ...]
        patches = x[:, self.out_channels :, ...]

        patches = patches @ self.patch_proj
        cls_seg_feat = cls_seg_feat @ self.classes_proj

        # subdivide patches into 2**3 subpatches
        patches = rearrange(
            patches,
            "b t (s c) -> b (t s) c",
            c=self.embed_dim,
            s=self.segmenter_patch_div**3,
        )

        # normalize patches cls segmentation features
        patches = patches / patches.norm(dim=-1, keepdim=True)
        cls_seg_feat = cls_seg_feat / cls_seg_feat.norm(dim=-1, keepdim=True)

        # compute segmentation masks
        masks = patches @ cls_seg_feat.transpose(1, 2)
        masks = self.mask_norm(masks)

        # to improve compute, only reconstruct a reduced amount of tokens
        # does not yet support sub_patches
        if reconstruct_rate < 1.0:
            if self.segmenter_patch_div > 1:
                raise NotImplementedError
            zero_mask = torch.zeros(batch_size, 1, self.num_classes)
            zero_mask[:, :, 0] = 1
            num_pred_tokens = masks.shape[1]
            num_missing_tokens = num_patches - num_pred_tokens
            zero_masks = zero_mask.repeat(1, num_missing_tokens, 1)
            masks = torch.cat([masks, zero_masks], dim=1)

        new_img_size = [d * self.segmenter_patch_div for d in self.patchified_dim]
        masks = rearrange(
            masks,
            "b (t x y z) c -> b t c x y z",
            x=self.segmenter_patch_div,
            y=self.segmenter_patch_div,
            z=self.segmenter_patch_div,
        )

        if perm_idx is not None:
            masks = unshuffle_patches(
                masks, perm_idx, patch_size=self.segmenter_patch_div
            )

        masks = unpatchify(
            masks, img_size=new_img_size, patch_size=self.segmenter_patch_div
        )

        masks = torch.functional.F.interpolate(
            masks, size=self.img_size, mode="trilinear"
        )
        masks = patchify(masks, patch_size=self.patch_size)
        if perm_idx is not None:
            masks, _ = shuffle_patches(
                masks, patch_size=self.patch_size, permutations=perm_idx
            )

        return masks


# SETROutputAdapter:
class SETROutputAdapter(nn.Module):
    def __init__(
        self,
        out_channels: int,
        img_size: Union[int, Tuple[int, int, int]] = (224, 224, 160),
        patch_size: Union[int, Tuple[int, int, int]] = (16, 16, 16),
        enc_embed_dim: Optional[int] = None,
        embed_dim: int = 768,
        setr_embed_dim: int = 256,
        num_heads: int = 8,  # as MultiMAE
        depth: int = 2,  # as MultiMAE
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,  # as MultiMAE
        drop_path_rate: float = 0.0,  # as MultiMAE
        attn_drop_rate: float = 0.0,  # as MultiMAE
        norm_layer: nn.Module = partial(nn.LayerNorm, eps=1e-6),
        # use_x_attn_block: bool = False,
        attn_type: str = None, 
        num_learnable_tokens: int = 0,  # MultiMAE has learnable_pos_emb not learnable_tokens, but I first test if we can use same pos embedding for all modalities
        has_learnable_embed: bool = False,
        pos_embed_type: str = "perceptron",
        reconstruct_rate: float = 1.0,  # among the masked tokens, how many are reconstructed
        reconstruct_all_testing: bool = True,  # if True, all tokens are reconstructed during testing
        setr_interpolation_mode: str = "nearest",
        *args,
        **kwargs,
    ):
        super().__init__()

        # =====================================================================
        # store additional parameters here:
        self.out_channels = out_channels
        self.img_size = to_3tuple(img_size)
        self.patch_size = to_3tuple(patch_size)
        self.enc_embed_dim = enc_embed_dim
        self.setr_embed_dim = setr_embed_dim
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.depth = depth
        self.reconstruct_rate = reconstruct_rate
        self.reconstruct_all_testing = reconstruct_all_testing
        # self.use_x_attn_block = use_x_attn_block
        self.attn_type = attn_type 
        self.num_learnable_tokens = num_learnable_tokens
        self.has_learnable_embed = has_learnable_embed
        self.patchified_dim = calc_patchified_dim(self.img_size, self.patch_size)
        self.num_patches = (
            self.patchified_dim[0] * self.patchified_dim[1] * self.patchified_dim[2]
        )
        self.setr_interpolation_mode = setr_interpolation_mode

        self.spatial_output_adapter = SpatialOutputAdapter(
            out_channels=out_channels,
            img_size=img_size,
            patch_size=patch_size,
            enc_embed_dim=enc_embed_dim,
            embed_dim=embed_dim,
            num_heads=num_heads,
            depth=depth,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop_path_rate=drop_path_rate,
            attn_drop_rate=attn_drop_rate,
            norm_layer=norm_layer,
            # use_x_attn_block=use_x_attn_block,
            attn_type=attn_type,
            num_learnable_tokens=num_learnable_tokens,
            has_learnable_embed=has_learnable_embed,
            pos_embed_type=pos_embed_type,
            reconstruct_rate=reconstruct_rate,
            reconstruct_all_testing=reconstruct_all_testing,
        )

        self._init_decoder()

    def _init_decoder(self):
        input_module = torch.nn.Sequential(
            torch.nn.Conv3d(
                in_channels=self.embed_dim,
                out_channels=self.setr_embed_dim,
                kernel_size=3,
                padding=1,
            ),
            torch.nn.LayerNorm(self.patchified_dim),
            # torch.nn.LayerNorm([self.setr_embed_dim, *self.patchified_dim]),
            torch.nn.ReLU(),
        )

        if isinstance(self.patch_size, tuple) or isinstance(self.patch_size, list):
            if all([s == self.patch_size[0] for s in self.patch_size]):
                n_upsamples = int(math.log2(self.patch_size[0]))
            else:
                raise NotImplementedError
        elif isinstance(self.patch_size, int):
            n_upsamples = int(math.log2(self.patch_size))
        else:
            raise NotImplementedError

        # intermediate modules
        intermediate_modules = [
            torch.nn.Sequential(
                torch.nn.Conv3d(
                    in_channels=self.setr_embed_dim,
                    out_channels=self.setr_embed_dim,
                    kernel_size=3,
                    padding=1,
                ),
                torch.nn.LayerNorm(
                    # [self.setr_embed_dim, *[p * 2 ** (i + 1) for p in self.patchified_dim]]
                    [p * 2 ** (i + 1) for p in self.patchified_dim]
                ),
                torch.nn.ReLU(),
            )
            for i in range(n_upsamples - 2)
        ]

        output_module = torch.nn.Sequential(
            torch.nn.Conv3d(
                in_channels=self.setr_embed_dim,
                out_channels=self.setr_embed_dim,
                kernel_size=3,
                padding=1,
            ),
            torch.nn.LayerNorm(
                [
                    # self.setr_embed_dim,
                    *[p * 2 ** (n_upsamples - 1) for p in self.patchified_dim],
                ]
            ),
            torch.nn.ReLU(),
            torch.nn.Conv3d(
                in_channels=self.setr_embed_dim,
                out_channels=self.out_channels,
                kernel_size=3,
                padding=1,
            ),
        )

        self.setr_decoder = torch.nn.ModuleList(
            [input_module, *intermediate_modules, output_module]
        )

        # for module in self.setr_decoder: 
        #     layer_summary = LayerSummary(module)
        #     print(f"{layer_summary.num_parameters=}")


    def init(self, enc_embed_dim: int, *args, **kwarks):
        self.enc_embed_dim = enc_embed_dim
        self.spatial_output_adapter.init(enc_embed_dim)

    def forward(
        self,
        encoder_tokens,
        task_range: Optional[Tuple[int, int]],
        perm_idx: Optional[torch.Tensor],
        patchified_dim: Tuple[int, int, int] = None,
        *args, 
        **kwargs
    ):
        x = self.spatial_output_adapter._process_tokens(
            encoder_tokens, task_range, perm_idx, patchified_dim
        )

        x = x.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        if perm_idx is not None:
            x = unshuffle_patches(x, perm_idx, patch_size=1)
        x = unpatchify(x, self.patchified_dim, patch_size=1)

        for module in self.setr_decoder:
            x = module(x)
            x = torch.functional.F.interpolate(x, scale_factor=2, mode=self.setr_interpolation_mode)

        x = patchify(x, self.patch_size)
        if perm_idx is not None: 
            x, _ = shuffle_patches(x, patch_size=self.patch_size, permutations=perm_idx)

        return x


class ConvSpatialOutputAdapter(nn.Module):
    def __init__(
        self,
        out_channels: int,
        img_size: Union[int, Tuple[int, int, int]] = (224, 224, 160),
        patch_size: Union[int, Tuple[int, int, int]] = (16, 16, 16),
        enc_embed_dim: Optional[int] = None,
        embed_dim: int = 768,
        conv_channels: int = 16,
        num_heads: int = 8,  # as MultiMAE
        depth: int = 2,  # as MultiMAE
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,  # as MultiMAE
        drop_path_rate: float = 0.0,  # as MultiMAE
        attn_drop_rate: float = 0.0,  # as MultiMAE
        norm_layer: nn.Module = partial(nn.LayerNorm, eps=1e-6),
        # use_x_attn_block: bool = False,
        attn_type: str = None, 
        num_learnable_tokens: int = 0,  # MultiMAE has learnable_pos_emb not learnable_tokens, but I first test if we can use same pos embedding for all modalities
        has_learnable_embed: bool = False,
        pos_embed_type: str = "perceptron",
        reconstruct_rate: float = 1.0,  # among the masked tokens, how many are reconstructed
        reconstruct_all_testing: bool = True,  # if True, all tokens are reconstructed during testing
        *args,
        **kwargs,
    ):
        super().__init__()

        if reconstruct_rate < 1.0:
            raise NotImplementedError

        # =====================================================================
        # store additional parameters here:
        self.out_channels = out_channels
        self.img_size = to_3tuple(img_size)
        self.patch_size = to_3tuple(patch_size)
        self.enc_embed_dim = enc_embed_dim
        self.embed_dim = embed_dim
        self.conv_channels = conv_channels
        self.num_heads = num_heads
        self.depth = depth
        self.reconstruct_rate = reconstruct_rate
        self.reconstruct_all_testing = reconstruct_all_testing
        # self.use_x_attn_block = use_x_attn_block
        self.attn_type = attn_type
        self.num_learnable_tokens = num_learnable_tokens
        self.has_learnable_embed = has_learnable_embed
        self.patchified_dim = calc_patchified_dim(self.img_size, self.patch_size)
        self.num_patches = (
            self.patchified_dim[0] * self.patchified_dim[1] * self.patchified_dim[2]
        )

        self.spatial_output_adapter = SpatialOutputAdapter(
            out_channels=out_channels,
            img_size=img_size,
            patch_size=patch_size,
            enc_embed_dim=enc_embed_dim,
            embed_dim=embed_dim,
            num_heads=num_heads,
            depth=depth,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop_path_rate=drop_path_rate,
            attn_drop_rate=attn_drop_rate,
            norm_layer=norm_layer,
            # use_x_attn_block=use_x_attn_block,
            attn_type=attn_type,
            num_learnable_tokens=num_learnable_tokens,
            has_learnable_embed=has_learnable_embed,
            pos_embed_type=pos_embed_type,
            reconstruct_rate=reconstruct_rate,
            reconstruct_all_testing=reconstruct_all_testing,
        )

        self.out_conv = torch.nn.Sequential(
            torch.nn.Conv3d(
                in_channels=out_channels,
                out_channels=conv_channels,
                kernel_size=3,
                padding=1,
            ),
            torch.nn.LayerNorm([conv_channels, *self.img_size]),
            torch.nn.ReLU(),
            torch.nn.Conv3d(
                in_channels=conv_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
            ),
        )

    def init(self, enc_embed_dim: int, *args, **kwarks):
        self.enc_embed_dim = enc_embed_dim
        self.spatial_output_adapter.init(enc_embed_dim)

    def forward(
        self,
        encoder_tokens,
        task_range: Optional[Tuple[int, int]],
        perm_idx: Optional[torch.Tensor],
        patchified_dim: Tuple[int, int, int] = None,
        *args, 
        **kwargs
    ):
        x = self.spatial_output_adapter.forward(
            encoder_tokens, task_range, perm_idx, patchified_dim
        )
        x = unshuffle_patches(x, perm_idx, self.patch_size)
        x = unpatchify(x, self.img_size, self.patch_size)
        x = self.out_conv(x)
        x = patchify(x, patch_size=self.patch_size)
        x, _ = shuffle_patches(x, patch_size=self.patch_size, permutations=perm_idx)

        return x
    

class PatchConvSpatialOutputAdapter(nn.Module):
    def __init__(
        self,
        out_channels: int,
        img_size: Union[int, Tuple[int, int, int]] = (224, 224, 160),
        patch_size: Union[int, Tuple[int, int, int]] = (16, 16, 16),
        enc_embed_dim: Optional[int] = None,
        embed_dim: int = 768,
        conv_channels: int = 16,
        num_heads: int = 8,  # as MultiMAE
        depth: int = 2,  # as MultiMAE
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,  # as MultiMAE
        drop_path_rate: float = 0.0,  # as MultiMAE
        attn_drop_rate: float = 0.0,  # as MultiMAE
        norm_layer: nn.Module = partial(nn.LayerNorm, eps=1e-6),
        # use_x_attn_block: bool = False,
        attn_type: str = None,
        num_learnable_tokens: int = 0,  # MultiMAE has learnable_pos_emb not learnable_tokens, but I first test if we can use same pos embedding for all modalities
        has_learnable_embed: bool = False,
        pos_embed_type: str = "perceptron",
        reconstruct_rate: float = 1.0,  # among the masked tokens, how many are reconstructed
        reconstruct_all_testing: bool = True,  # if True, all tokens are reconstructed during testing
        *args,
        **kwargs,
    ):
        super().__init__()

        if reconstruct_rate < 1.0:
            raise NotImplementedError

        # =====================================================================
        # store additional parameters here:
        self.out_channels = out_channels
        self.img_size = to_3tuple(img_size)
        self.patch_size = to_3tuple(patch_size)
        self.enc_embed_dim = enc_embed_dim
        self.embed_dim = embed_dim
        self.conv_channels = conv_channels
        self.num_heads = num_heads
        self.depth = depth
        self.reconstruct_rate = reconstruct_rate
        self.reconstruct_all_testing = reconstruct_all_testing
        # self.use_x_attn_block = use_x_attn_block
        self.attn_type = attn_type
        self.num_learnable_tokens = num_learnable_tokens
        self.has_learnable_embed = has_learnable_embed
        self.patchified_dim = calc_patchified_dim(self.img_size, self.patch_size)
        self.num_patches = (
            self.patchified_dim[0] * self.patchified_dim[1] * self.patchified_dim[2]
        )

        self.spatial_output_adapter = SpatialOutputAdapter(
            out_channels=out_channels,
            img_size=img_size,
            patch_size=patch_size,
            enc_embed_dim=enc_embed_dim,
            embed_dim=embed_dim,
            num_heads=num_heads,
            depth=depth,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop_path_rate=drop_path_rate,
            attn_drop_rate=attn_drop_rate,
            norm_layer=norm_layer,
            # use_x_attn_block=use_x_attn_block,
            attn_type=attn_type,
            num_learnable_tokens=num_learnable_tokens,
            has_learnable_embed=has_learnable_embed,
            pos_embed_type=pos_embed_type,
            reconstruct_rate=reconstruct_rate,
            reconstruct_all_testing=reconstruct_all_testing,
        )

        self.out_conv = torch.nn.Sequential(
            torch.nn.ConvTranspose3d(
                in_channels=embed_dim,
                out_channels=conv_channels,
                kernel_size=self.patch_size,
                padding=0,
            ),
            # torch.nn.LayerNorm([conv_channels, *self.img_size]),
            torch.nn.LayerNorm(self.patch_size),
            torch.nn.ReLU(),
            torch.nn.Conv3d(
                in_channels=conv_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
            ),
        )

    def init(self, enc_embed_dim: int, *args, **kwarks):
        self.enc_embed_dim = enc_embed_dim
        self.spatial_output_adapter.init(enc_embed_dim)

    def forward(
        self,
        encoder_tokens,
        task_range: Optional[Tuple[int, int]],
        perm_idx: Optional[torch.Tensor],
        patchified_dim: Tuple[int, int, int] = None,
        *args, 
        **kwargs
    ):
        print(f"PatchConvSpatialAdapter start forward")
        x = self.spatial_output_adapter._process_tokens(
            encoder_tokens, task_range, perm_idx, patchified_dim
        )
        
        print(f"PatchConvSpatialAdapter after _process_tokens")
        # ConvTranspose3d can only take tensors with 4 or 5 dimensions, not 6
        # therefore we treat each combination of batch and token as its own 
        # batch. 
        batch_size = x.shape[0]
        
        x = rearrange(x, "b t c -> (b t) c")
        print(f"PatchConvSpatialAdapter after rearrange to '(b t) c'")
        x = x.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        print(f"PatchConvSpatialAdapter after unsqueeze")
        x = self.out_conv(x)
        print(f"PatchConvSpatialAdapter after out_conv")
        x = rearrange(x, "(b t) c x y z-> b t c x y z", b=batch_size)
        print(f"PatchConvSpatialAdapter after rarrange back")

        return x


# TODO: find a UNETR-inspired implementation that does not require the input 
#       image and does not necessarily need 12 layers
# class UNETROutputAdapter(nn.Module): 
#     def __init__(
#         self,
#         out_channels: int,
#         img_size: Union[int, Tuple[int, int, int]] = (224, 224, 160),
#         patch_size: Union[int, Tuple[int, int, int]] = (16, 16, 16),
#         enc_embed_dim: Optional[int] = None,
#         enc_depth: Optional[int] = None,
#         embed_dim: int = 768,
#         num_heads: int = 8,  # as MultiMAE
#         depth: int = 2,  # as MultiMAE
#         mlp_ratio: float = 4.0,
#         qkv_bias: bool = True,  # as MultiMAE
#         drop_path_rate: float = 0.0,  # as MultiMAE
#         attn_drop_rate: float = 0.0,  # as MultiMAE
#         norm_layer: nn.Module = partial(nn.LayerNorm, eps=1e-6),
#         use_x_attn_block: bool = False,
#         num_learnable_tokens: int = 0,  # MultiMAE has learnable_pos_emb not learnable_tokens, but I first test if we can use same pos embedding for all modalities
#         has_learnable_embed: bool = False,
#         pos_embed_type: str = "perceptron",
#         reconstruct_rate: float = 1.0,  # among the masked tokens, how many are reconstructed
#         reconstruct_all_testing: bool = True,  # if True, all tokens are reconstructed during testing
#         unetr_use_input: bool = False, 
#         *args,
#         **kwargs,
#     ):
#         super().__init__()

#         if reconstruct_rate < 1.0:
#             raise NotImplementedError

#         # =====================================================================
#         # store additional parameters here:
#         self.out_channels = out_channels
#         self.img_size = to_3tuple(img_size)
#         self.patch_size = to_3tuple(patch_size)
#         self.enc_embed_dim = enc_embed_dim
#         self.enc_depth = enc_depth
#         self.embed_dim = embed_dim
#         self.num_heads = num_heads
#         self.depth = depth
#         self.mlp_ratio = mlp_ratio
#         self.qkv_bias = qkv_bias
#         self.drop_path_rate = drop_path_rate
#         self.attn_drop_rate = attn_drop_rate
#         self.norm_layer = norm_layer
#         self.use_x_attn_block = use_x_attn_block
#         self.has_learnable_embed = has_learnable_embed
#         self.num_learnable_tokens = num_learnable_tokens
#         self.pos_embed_type = pos_embed_type
#         self.reconstruct_rate = reconstruct_rate
#         self.reconstruct_all_testing = reconstruct_all_testing
#         self.unetr_use_input = unetr_use_input
#         self.patchified_dim = calc_patchified_dim(self.img_size, self.patch_size)
#         self.num_patches = (
#             self.patchified_dim[0] * self.patchified_dim[1] * self.patchified_dim[2]
#         )

#         # self.spatial_output_adapter = SpatialOutputAdapter(
#         #     out_channels=out_channels,
#         #     img_size=img_size,
#         #     patch_size=patch_size,
#         #     enc_embed_dim=enc_embed_dim,
#         #     embed_dim=embed_dim,
#         #     num_heads=num_heads,
#         #     depth=depth,
#         #     mlp_ratio=mlp_ratio,
#         #     qkv_bias=qkv_bias,
#         #     drop_path_rate=drop_path_rate,
#         #     attn_drop_rate=attn_drop_rate,
#         #     norm_layer=norm_layer,
#         #     use_x_attn_block=use_x_attn_block,
#         #     num_learnable_tokens=num_learnable_tokens,
#         #     has_learnable_embed=has_learnable_embed,
#         #     pos_embed_type=pos_embed_type,
#         #     reconstruct_rate=reconstruct_rate,
#         #     reconstruct_all_testing=reconstruct_all_testing,
#         # )
        
#         if (enc_embed_dim is not None) and (enc_depth is not None): 
#             self.init(enc_embed_dim, enc_depth)
    
#     def init(self, enc_embed_dim: int, enc_depth: int, input_tasks, *args, **kwarks):
#         # assert that the encoder depth is a multiple of the decoder depth:
#         assert enc_depth % self.depth == 0, "Encoder Depth must be a multiple of decoder depth"
        
#         # TODO: generalize! 
#         assert self.depth == 4, "For UNETROutputAdapter, Depth must be 4!"
#         self.enc_embed_dim = enc_embed_dim
#         self.enc_depth = enc_depth
#         self.input_tasks = input_tasks
        
#         blocks_per_decoder_adapter = int(enc_depth / self.depth)
#         indices = list(range(blocks_per_decoder_adapter-1, enc_depth, blocks_per_decoder_adapter))
#         print(f"initializing UNETR - {indices=}")
        
#         self.transformer_blocks : List[SpatialOutputAdapter] = nn.ModuleList(
#             [
#                 SpatialOutputAdapter(
#                     out_channels=self.out_channels,
#                     img_size=self.img_size,
#                     patch_size=self.patch_size,
#                     enc_embed_dim=enc_embed_dim,
#                     embed_dim=self.embed_dim,
#                     num_heads=self.num_heads,
#                     depth=1,
#                     mlp_ratio=self.mlp_ratio,
#                     qkv_bias=self.qkv_bias,
#                     drop_path_rate=self.drop_path_rate,
#                     attn_drop_rate=self.attn_drop_rate,
#                     norm_layer=self.norm_layer,
#                     use_x_attn_block=self.use_x_attn_block,
#                     num_learnable_tokens=self.num_learnable_tokens,
#                     has_learnable_embed=self.has_learnable_embed,
#                     pos_embed_type=self.pos_embed_type,
#                     reconstruct_rate=self.reconstruct_rate,
#                     reconstruct_all_testing=self.reconstruct_all_testing,
#                 )
#                 for _ in range(self.depth)
#             ]
#         )
        
#         self.in_channels = len(self.input_tasks)
        
#         if self.unetr_use_input: 
#             self.decoder0 = \
#                 nn.Sequential(
#                     UNETR.Conv3DBlock(self.in_channels, 32, 3),
#                     UNETR.Conv3DBlock(32, 64, 3)
#                 )
        
#         # U-Net Decoder
#         self.decoder3 = \
#             nn.Sequential(
#                 UNETR.Deconv3DBlock(self.embed_dim, 512),
#                 UNETR.Deconv3DBlock(512, 256),
#                 UNETR.Deconv3DBlock(256, 128)
#             )

#         self.decoder6 = \
#             nn.Sequential(
#                 UNETR.Deconv3DBlock(self.embed_dim, 512),
#                 UNETR.Deconv3DBlock(512, 256),
#             )

#         self.decoder9 = \
#             UNETR.Deconv3DBlock(self.embed_dim, 512)

#         self.decoder12_upsampler = \
#             UNETR.SingleDeconv3DBlock(self.embed_dim, 512)

#         self.decoder9_upsampler = \
#             nn.Sequential(
#                 UNETR.Conv3DBlock(1024, 512),
#                 UNETR.Conv3DBlock(512, 512),
#                 UNETR.Conv3DBlock(512, 512),
#                 UNETR.SingleDeconv3DBlock(512, 256)
#             )

#         self.decoder6_upsampler = \
#             nn.Sequential(
#                 UNETR.Conv3DBlock(512, 256),
#                 UNETR.Conv3DBlock(256, 256),
#                 UNETR.SingleDeconv3DBlock(256, 128)
#             )

#         self.decoder3_upsampler = \
#             nn.Sequential(
#                 UNETR.Conv3DBlock(256, 128),
#                 UNETR.Conv3DBlock(128, 128),
#                 UNETR.SingleDeconv3DBlock(128, 64)
#             )

#         self.decoder0_header = \
#             nn.Sequential(
#                 # changed input from 128 to 64 since it doesn't combine with input patches!
#                 UNETR.Conv3DBlock(128, 64) if self.unetr_use_input else UNETR.Conv3DBlock(64, 64),
#                 UNETR.Conv3DBlock(64, 64),
#                 UNETR.SingleConv3DBlock(64, self.out_channels, 1)
#             )
        
#     def forward(
#         self,
#         encoder_tokens,
#         task_range: Optional[Tuple[int, int]],
#         perm_idx: Optional[torch.Tensor],
#         patchified_dim: Tuple[int, int, int] = None,
#         input_images = None, 
#         *args, 
#         **kwargs
#     ):
#         assert isinstance(encoder_tokens, list), f"encoder_tokens must be list, found {type(encoder_tokens)}"
#         blocks_per_decoder_adapter = int(self.enc_depth / self.depth)
#         indices = list(range(blocks_per_decoder_adapter-1, self.enc_depth, blocks_per_decoder_adapter))

#         z = []
#         for i in range(self.depth): 
#             x = self.transformer_blocks[i]._process_tokens(encoder_tokens[indices[i]], task_range, perm_idx, patchified_dim=self.patchified_dim) 
#             x = x.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
#             if perm_idx is not None:
#                 x = unshuffle_patches(x, perm_idx, patch_size=1)
#             x = unpatchify(x, self.patchified_dim, patch_size=1)
#             z.append(x)
            
#         z4 = self.decoder12_upsampler(z[3])
#         z3 = self.decoder9(z[2])
#         z3 = self.decoder9_upsampler(torch.cat([z3, z4], dim=1))
#         z2 = self.decoder6(z[1])
#         z2 = self.decoder6_upsampler(torch.cat([z2, z3], dim=1))
#         z1 = self.decoder3(z[0])
#         z1 = self.decoder3_upsampler(torch.cat([z1, z2], dim=1))
#         if self.unetr_use_input: 
#             z0 = self.decoder0(torch.cat([input_images[task] for task in self.input_tasks], dim=1))
#             x = self.decoder0_header(torch.cat([z0, z1], dim=1))
#         else: 
#             x = self.decoder0_header(z1)
#         x = patchify(x, patch_size=self.patch_size)
        
#         if perm_idx is not None: 
#             x, _ = shuffle_patches(x, patch_size=self.patch_size, permutations=perm_idx)
#         return x
 
class UNETROutputAdapter(nn.Module): 
    def __init__(
        self,
        out_channels: int,
        img_size: Union[int, Tuple[int, int, int]] = (224, 224, 160),
        patch_size: Union[int, Tuple[int, int, int]] = (16, 16, 16),
        enc_embed_dim: Optional[int] = None,
        enc_depth: Optional[int] = None,
        embed_dim: int = 768,
        num_heads: int = 8,  # as MultiMAE
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,  # as MultiMAE
        drop_path_rate: float = 0.0,  # as MultiMAE
        attn_drop_rate: float = 0.0,  # as MultiMAE
        norm_layer: nn.Module = partial(nn.LayerNorm, eps=1e-6),
        # use_x_attn_block: bool = False,
        attn_type: str = None,
        num_learnable_tokens: int = 0,  # MultiMAE has learnable_pos_emb not learnable_tokens, but I first test if we can use same pos embedding for all modalities
        has_learnable_embed: bool = False,
        pos_embed_type: str = "perceptron",
        reconstruct_rate: float = 1.0,  # among the masked tokens, how many are reconstructed
        reconstruct_all_testing: bool = True,  # if True, all tokens are reconstructed during testing
        unetr_use_input: bool = False, 
        multimodal: bool = True, 
        unetr_version: int = 1, 
        *args,
        **kwargs,
    ):
        super().__init__()

        if reconstruct_rate < 1.0:
            raise NotImplementedError

        # =====================================================================
        # store additional parameters here:
        self.out_channels = out_channels
        self.img_size = to_3tuple(img_size)
        self.patch_size = to_3tuple(patch_size)
        self.enc_embed_dim = enc_embed_dim
        self.enc_depth = enc_depth
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.qkv_bias = qkv_bias
        self.drop_path_rate = drop_path_rate
        self.attn_drop_rate = attn_drop_rate
        self.norm_layer = norm_layer
        # self.use_x_attn_block = use_x_attn_block
        self.attn_type = attn_type
        self.has_learnable_embed = has_learnable_embed
        self.num_learnable_tokens = num_learnable_tokens
        self.pos_embed_type = pos_embed_type
        self.reconstruct_rate = reconstruct_rate
        self.reconstruct_all_testing = reconstruct_all_testing
        self.unetr_use_input = unetr_use_input
        self.patchified_dim = calc_patchified_dim(self.img_size, self.patch_size)
        self.num_patches = (
            self.patchified_dim[0] * self.patchified_dim[1] * self.patchified_dim[2]
        )
        self.version = unetr_version
        self.multimodal = multimodal

        assert all([p == self.patch_size[0] for p in list(self.patch_size)]), "Currently only square patches are supported"
        self.depth = int(math.log2(self.patch_size[0]))
        print(f"setting depth to {self.depth}")
        print(f"unetr version: {unetr_version}")
        
        if (enc_embed_dim is not None) and (enc_depth is not None): 
            self.init(enc_embed_dim, enc_depth)
    
    def init(self, enc_embed_dim: int, enc_depth: int, input_tasks, in_channels: int = None, *args, **kwarks):
        # assert that the encoder depth is a multiple of the decoder depth:
        assert enc_depth % self.depth == 0, "Encoder Depth must be a multiple of decoder depth"
        
        # TODO: generalize! 
        # assert self.depth == 4, "For UNETROutputAdapter, Depth must be 4!"
        self.enc_embed_dim = enc_embed_dim
        self.enc_depth = enc_depth
        self.input_tasks = input_tasks
        
        blocks_per_decoder_adapter = int(enc_depth / self.depth)
        indices = list(range(blocks_per_decoder_adapter-1, enc_depth, blocks_per_decoder_adapter))
        print(f"initializing UNETR - {indices=}")
        
        if self.multimodal: 
            self.transformer_blocks : List[SpatialOutputAdapter] = nn.ModuleList(
                [
                    SpatialOutputAdapter(
                        out_channels=self.out_channels,
                        img_size=self.img_size,
                        patch_size=self.patch_size,
                        enc_embed_dim=enc_embed_dim,
                        embed_dim=self.embed_dim,
                        num_heads=self.num_heads,
                        depth=1,
                        mlp_ratio=self.mlp_ratio,
                        qkv_bias=self.qkv_bias,
                        drop_path_rate=self.drop_path_rate,
                        attn_drop_rate=self.attn_drop_rate,
                        norm_layer=self.norm_layer,
                        # use_x_attn_block=self.use_x_attn_block,
                        attn_type=self.attn_type,
                        num_learnable_tokens=self.num_learnable_tokens,
                        has_learnable_embed=self.has_learnable_embed,
                        pos_embed_type=self.pos_embed_type,
                        reconstruct_rate=self.reconstruct_rate,
                        reconstruct_all_testing=self.reconstruct_all_testing,
                    )
                    for _ in range(self.depth)
                ]
            )
        else: 
            # Normal ViT / MAE does not require a CrossAttention 
            # / FullAttention Block to combine multiple modalities
            self.proj_context = nn.Linear(enc_embed_dim, self.embed_dim)
            self.transformer_blocks = None
        
        self.in_channels = len([task for task in self.input_tasks if task != 'seg']) if in_channels is None else in_channels
        base_dim = 64 
        decoder_dim = base_dim * 2 ** (self.depth - 1)
        print(f"{decoder_dim=}")
        
        if self.version == 1: 
            self.decoders = nn.ModuleList(
                [
                        nn.Sequential(
                            UNETR.Conv3DBlock(self.in_channels, base_dim // 2, 3),
                            UNETR.Conv3DBlock(base_dim // 2, base_dim, 3)
                        ) if self.unetr_use_input else nn.Identity()
                ]
            )
        if self.version == 2: 
            self.decoders = nn.ModuleList(
                [
                        nn.Sequential(
                            UNETR.Conv3DBlock(self.in_channels, base_dim // 2, 3),
                            UNETR.Conv3DBlock(base_dim // 2, base_dim, 3)
                        )
                ]
            ) 
        self.decoder_upsamplers = nn.ModuleList()
        
        for i in range(1, self.depth): 
            decoder = nn.Sequential(
                UNETR.Deconv3DBlock(self.embed_dim, decoder_dim),
                *[
                    UNETR.Deconv3DBlock(decoder_dim // 2 ** j, decoder_dim // 2 ** (j + 1)) 
                    for j in range(self.depth - 1 - i)
                ]
            )
            
            target_dim = int(base_dim * 2 ** (i - 1))
            
            print(f"{target_dim=}")
            upsampler = nn.Sequential(
                UNETR.Conv3DBlock(target_dim * 4, target_dim * 2), 
                UNETR.Conv3DBlock(target_dim * 2, target_dim * 2),
                UNETR.SingleDeconv3DBlock(target_dim * 2, target_dim),
            )
            
            self.decoders.append(decoder)
            self.decoder_upsamplers.append(upsampler)
        
        self.decoder_upsamplers.append(UNETR.SingleDeconv3DBlock(self.embed_dim, decoder_dim)) 
        
        # both need to be initialized to be switchable when pretraining with 
        # no input and finetuning with input 
        
        if self.version == 1: 
            self.decoder_header = \
                nn.Sequential(
                    # changed input from 128 to 64 since it doesn't combine with input patches!
                    UNETR.Conv3DBlock(128, 64) if self.unetr_use_input else UNETR.Conv3DBlock(64, 64),
                    UNETR.Conv3DBlock(64, 64),
                    UNETR.SingleConv3DBlock(64, self.out_channels, 1)
                )
        if self.version == 2: 
            self.decoder_header_with_input = UNETR.Conv3DBlock(128, 64)
            self.decoder_header_no_input = UNETR.Conv3DBlock(64, 64)
            
            self.decoder_header = \
                nn.Sequential(
                    # changed input from 128 to 64 since it doesn't combine with input patches!
                    # UNETR.Conv3DBlock(128, 64) if self.unetr_use_input else UNETR.Conv3DBlock(64, 64),
                    UNETR.Conv3DBlock(64, 64),
                    UNETR.SingleConv3DBlock(64, self.out_channels, 1)
                )
        
    def forward(
        self,
        encoder_tokens,
        task_range: Optional[Tuple[int, int]],
        perm_idx: Optional[torch.Tensor],
        patchified_dim: Tuple[int, int, int] = None,
        input_images = None, 
        *args, 
        **kwargs
    ):
        assert isinstance(encoder_tokens, list), f"encoder_tokens must be list, found {type(encoder_tokens)}"
        blocks_per_decoder_adapter = int(self.enc_depth / self.depth)
        indices = list(range(blocks_per_decoder_adapter-1, self.enc_depth, blocks_per_decoder_adapter))

        z = []
        for i in range(self.depth): 
            if self.multimodal: 
                x = self.transformer_blocks[i]._process_tokens(encoder_tokens[indices[i]], task_range, perm_idx, patchified_dim=self.patchified_dim) 
            else: 
                # the first n tokens of encoder_tokens are cls / global tokens. Since we assume that all 
                x = encoder_tokens[indices[i]][:, -self.num_patches:, ...] 
                x = self.proj_context(x)
                # print(f"{x.shape}")
                # print(encoder_tokens[indices[i]].shape)
            x = x.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            if perm_idx is not None:
                x = unshuffle_patches(x, perm_idx, patch_size=1)
            x = unpatchify(x, self.patchified_dim, patch_size=1)
            # print(f"{x.shape}")
            z.append(x)
        
        zb = self.decoder_upsamplers[-1](z[-1])
        # print(f"{zb.shape=}") 
        for i in range(1, self.depth): 
            za = self.decoders[self.depth - i](z[-i-1])
            zb = self.decoder_upsamplers[self.depth-i-1](torch.cat([za, zb], dim=1))
            # print(f"{za.shape=}")
            # print(f"{zb.shape=}")
        if self.unetr_use_input: 
            # print(input_images.keys())
            if 'images' in input_images: 
                # if modalities are already stacked, there is a 'images' object in input_images
                # and it does not need to be restacked.
                input_images = input_images['images']
            else: 
                # otherwise stack modalities in correct order 
                input_images = torch.cat([input_images[task] for task in self.input_tasks if task != 'seg'], dim=1) 
            # print(input_images.shape)
            za = self.decoders[0](input_images)
            if self.version == 1: 
                x = self.decoder_header(torch.cat([za, zb], dim=1))
            if self.version == 2: 
                x = self.decoder_header_with_input(torch.cat([za, zb], dim=1))
                x = self.decoder_header(x)
            # print(f"{za.shape=}")
            # print(f"{x.shape=}") 
        else:
            if self.version == 1:
                x = self.decoder_header(zb)
            if self.version == 2:
                x = self.decoder_header_no_input(zb)
                x = self.decoder_header(x)
            # print(f"{x.shape=}")  
        
        x = patchify(x, patch_size=self.patch_size)
        
        if perm_idx is not None: 
            x, _ = shuffle_patches(x, patch_size=self.patch_size, permutations=perm_idx)
        return x
    
class LinearOutputAdapter(nn.Module): 
    def __init__(
        self,
        num_classes: int, 
        enc_embed_dim: Optional[int] = None,
        norm_layer: nn.Module = partial(nn.LayerNorm, eps=1e-6),
        init_scale: float = 1.0, 
        *args,
        **kwargs,
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.enc_embed_dim = enc_embed_dim
        self.norm_layer = norm_layer
        self.init_scale = init_scale  # copied from MultiMAE code
        
        if enc_embed_dim is not None: 
            self.init(enc_embed_dim=enc_embed_dim)
            
    def init(self, enc_embed_dim: int, *args, **kwargs): 
        self.enc_embed_dim = enc_embed_dim
        
        self.norm = self.norm_layer(enc_embed_dim)
        self.head = nn.Linear(enc_embed_dim, self.num_classes) if self.num_classes > 0 else nn.Identity()
        
        self.apply(self._init_weights)
        self.head.weight.data.mul_(self.init_scale)
        self.head.bias.data.mul_(self.init_scale)
        
    def _init_weights(self, m): 
        if isinstance(m, nn.Linear): 
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None: 
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm): 
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
            
    def forward(self, encoder_tokens: torch.Tensor, *args, **kwargs): 
        if isinstance(encoder_tokens, list): 
            encoder_tokens = encoder_tokens[-1]
        
        # CLS tokens at the beginning
        x = encoder_tokens[:, 0]
        x = self.head(self.norm(x))
        return x