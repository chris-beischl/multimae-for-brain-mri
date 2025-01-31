import logging

logger = logging.getLogger(__name__)

from typing import Union, List, Tuple, Dict, Optional

import torch
import torch.nn as nn
from timm.layers import trunc_normal_
from timm.layers.helpers import to_3tuple
from timm.models.vision_transformer import Block, Mlp, LayerScale, DropPath
from einops import rearrange
from collections import OrderedDict
from functools import partial
from omegaconf import OmegaConf
import math

# =============================================================================
# MultiMAE for 3D data
# =============================================================================

# =============================================================================
# Helper functions


def calc_patchified_dim(
    img_size: Union[int, Tuple[int, int, int]],
    patch_size: Union[int, Tuple[int, int, int]],
) -> Tuple[int, int, int]:
    img_size = to_3tuple(img_size)
    patch_size = to_3tuple(patch_size)
    return tuple([img_size[i] // patch_size[i] for i in range(3)])


def patchify(image: torch.Tensor, patch_size: Union[int, Tuple[int, int, int]]):
    patch_size = to_3tuple(patch_size)
    img_size = image.shape[-3:]
    patchified_dim = calc_patchified_dim(img_size, patch_size)
    patches = rearrange(
        image,
        "b c (nx x) (ny y) (nz z) -> b (nx ny nz) c x y z",
        x=patch_size[0],
        y=patch_size[1],
        z=patch_size[2],
        nx=patchified_dim[0],
        ny=patchified_dim[1],
        nz=patchified_dim[2],
    )
    return patches


def unpatchify(
    patches: torch.Tensor,
    img_size: Union[int, Tuple[int, int, int]],
    patch_size: Union[int, Tuple[int, int, int]],
):
    patch_size = to_3tuple(patch_size)
    img_size = to_3tuple(img_size)
    patchified_dim = calc_patchified_dim(img_size, patch_size)
    image = rearrange(
        patches,
        "b (nx ny nz) c x y z -> b c (nx x) (ny y) (nz z)",
        x=patch_size[0],
        y=patch_size[1],
        z=patch_size[2],
        nx=patchified_dim[0],
        ny=patchified_dim[1],
        nz=patchified_dim[2],
    )
    return image


def shuffle_patches(
    patches: torch.Tensor,
    patch_size: Union[Tuple[int], int],
    permutations: torch.Tensor = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    batch_size = patches.shape[0]
    # patch_size = to_3tuple(patch_size)
    num_patches = patches.shape[1]
    if permutations is not None:
        perm_idx = permutations
    else:
        rand = torch.rand(batch_size, num_patches)
        perm_idx = torch.argsort(rand, dim=1)
    patches = patches[torch.arange(batch_size)[:, None], perm_idx, ...]
    return patches, perm_idx


def unshuffle_patches(
    patches: torch.Tensor, perm_idx, patch_size: Union[Tuple[int], int]=None
) -> torch.Tensor:
    batch_size = patches.shape[0]
    # patch_size = to_3tuple(patch_size)
    unshuffled_idx = torch.argsort(perm_idx, dim=1)
    patches = patches[torch.arange(batch_size)[:, None], unshuffled_idx, ...]
    return patches


# Function taken from Johannes Brandt Code
def build_3d_sincos_position_embedding(
    grid_size, embed_dim, temperature=10000.0
):
    grid_size = to_3tuple(grid_size)
    h, w, d = grid_size
    grid_h = torch.arange(h, dtype=torch.float32)
    grid_w = torch.arange(w, dtype=torch.float32)
    grid_d = torch.arange(d, dtype=torch.float32)

    grid_h, grid_w, grid_d = torch.meshgrid(grid_h, grid_w, grid_d)
    assert (
        embed_dim % 6 == 0
    ), "Embed dimension must be divisible by 6 for 3D sin-cos position embedding"
    pos_dim = embed_dim // 6
    omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
    omega = 1.0 / (temperature**omega)
    out_h = torch.einsum("m,d->md", [grid_h.flatten(), omega])
    out_w = torch.einsum("m,d->md", [grid_w.flatten(), omega])
    out_d = torch.einsum("m,d->md", [grid_d.flatten(), omega])
    pos_emb = torch.cat(
        [
            torch.sin(out_h),
            torch.cos(out_h),
            torch.sin(out_w),
            torch.cos(out_w),
            torch.sin(out_d),
            torch.cos(out_d),
        ],
        dim=1,
    )[None, :, :]

    # assert num_tokens == 1 or num_tokens == 0, "Number of tokens must be of 0 or 1"
    # if num_tokens == 1:
    #     pe_token = torch.zeros([1, 1, embed_dim], dtype=torch.float32)
    #     pos_embed = nn.Parameter(torch.cat([pe_token, pos_emb], dim=1))
    # else:
    #     pos_embed = nn.Parameter(pos_emb)
    pos_embed = nn.Parameter(pos_emb)
    pos_embed.requires_grad = False
    return pos_embed

def build_perceptron_position_embedding(num_patches, embed_dim):
    # TODO: Add source: MAEv3 code, slightly altered
    pos_embed = torch.rand([1, num_patches, embed_dim])
    # nn.init.normal_(pos_emb, std=0.5)
    nn.init.normal_(pos_embed, std=0.02)
    return nn.Parameter(pos_embed)

def interpolate_pos_embed(
    pos_embed: torch.Tensor,
    old_grid_size: Union[int, Tuple[int, int, int]],
    new_grid_size: Union[int, Tuple[int, int, int]],
):
    if old_grid_size == new_grid_size:
        return pos_embed
    
    old_grid_size = to_3tuple(old_grid_size)
    new_grid_size = to_3tuple(new_grid_size)
    pos_embed = rearrange(pos_embed, "c (nx ny nz) z -> c nx ny nz z", nx=old_grid_size[0], ny=old_grid_size[1], nz=old_grid_size[2])
    pos_embed = pos_embed.permute(0, 4, 1, 2, 3)
    pos_embed = torch.nn.functional.interpolate(
        pos_embed,
        size=new_grid_size,
        mode="trilinear",
        align_corners=False,
    )
    pos_embed = pos_embed.permute(0, 2, 3, 4, 1)
    pos_embed = rearrange(pos_embed, "c nx ny nz z -> c (nx ny nz) z")
    return pos_embed

# =============================================================================
# DRLoc for multiple tasks

class DRLoc(nn.Module):
    def __init__(
        self,
        img_size: Union[int, Tuple[int, int, int]],
        patch_size: Union[int, Tuple[int, int, int]],
        embed_dim: int,
        mlp_ratio: float,
        normalize_dist: bool = False,
    ):
        super().__init__()
        logger.info(f"Init DRLoc")
        self.img_size = to_3tuple(img_size)
        self.patch_size = to_3tuple(patch_size)
        num_patches = calc_patchified_dim(img_size, patch_size)
        self.num_patches = num_patches

        position = [
            torch.arange(num_patches[0])[None, :, None, None].repeat(
                1, 1, num_patches[1], num_patches[2]
            )
            / num_patches[0],
            torch.arange(num_patches[1])[None, None, :, None].repeat(
                1, num_patches[0], 1, num_patches[2]
            )
            / num_patches[1],
            torch.arange(num_patches[2])[None, None, None, :].repeat(
                1, num_patches[0], num_patches[1], 1
            )
            / num_patches[2],
        ]
        position = torch.cat(position, dim=0)[None, ...]
        position = position.float()
        position = patchify(position, (1, 1, 1))
        self.position = nn.Parameter(position, requires_grad=False)

        self.mlp = Mlp(
            in_features=2 * embed_dim,
            hidden_features=int(embed_dim * mlp_ratio),
            out_features=3,
        )

    def forward(self, encoder_tokens: torch.Tensor, perm_indices, task_ranges, N: int):
        positions = []
        for task, task_range in task_ranges.items():
            # print(f"{task}: {task_range}")
            num_tokens = task_range[1] - task_range[0]
            perm_idx = perm_indices[task][:, :num_tokens]
            position, _ = shuffle_patches(self.position, self.patch_size, perm_idx)
            positions.append(position)
        positions = torch.cat(positions, dim=1).squeeze()
        batch_size = positions.shape[0]
        num_tokens = positions.shape[1]

        indices = torch.cat(
            [torch.randperm(num_tokens)[None, :] for _ in range(batch_size)]
        )
        # print(indices)

        # print(encoder_tokens.shape)

        positions = positions[torch.arange(batch_size)[:, None], indices, ...]
        encoder_tokens = encoder_tokens[torch.arange(batch_size)[:, None], indices, ...]
        embed_dim = encoder_tokens.shape[2]

        # N must be an even number, so we can split it in half
        # the input describes the number of pairs for which we compute the discrete relative location
        # but internally it discribes the total number of tokens we use for the computation (i.e. 2 * num_pairs)
        N = min(2 * (num_tokens // 2), 2 * N)
        # print(f"{positions.shape=}, {encoder_tokens.shape=}")
        positions = positions[:, :N, ...]
        encoder_tokens = encoder_tokens[:, :N, ...]

        # print(f"{positions.shape=}, {encoder_tokens.shape=}")
        positions = rearrange(positions, "b (x y) c -> b x y c", y=N // 2)
        distances = (positions[:, 0, :, :] - positions[:, 1, :, :]).norm(dim=-1, p=1)

        encoder_tokens = rearrange(encoder_tokens, "b (x y) c -> b x (y c)", x=N // 2)
        # print(f"{positions.shape=}, {encoder_tokens.shape=}")
        mlp_encoder_tokens = self.mlp(encoder_tokens)
        pred_distances = mlp_encoder_tokens.norm(p=1, dim=-1)

        return pred_distances, distances
        # print(f"{distances.shape=}, {pred_distances.shape=}")


# =============================================================================
# CrossAttention and CrossAttentionBlock
# CrossAttention is taken from MultiMAE code, which is based on timm
# CrossAttentionBlock is based on Block from timm and adjusted for
# CrossAttention. It is not the same as the CrossAttentionBlock from timm
#


class CrossAttention(nn.Module):
    # Copied from MultiMAE code
    # TODO: Add source of original code
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        attn_drop=0.0,
        proj_drop=0.0,
        norm_layer=None,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, context):
        B, N, C = x.shape
        _, M, _ = context.shape

        q = (
            self.q(x)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )
        kv = (
            self.kv(context)
            .reshape(B, M, 2, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, -1)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# Copied Block from timm and lightly adjusted
class CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        # qk_norm: bool = False,
        proj_drop: float = 0.0,
        attn_drop: float = 0.0,
        init_values: Optional[float] = None,
        drop_path: float = 0.0,
        act_layer: nn.Module = nn.GELU,
        norm_layer: nn.Module = nn.LayerNorm,
        mlp_layer: nn.Module = Mlp,
    ) -> None:
        super().__init__()
        print("Init CrossAttentionBlock")
        # self.norm1 = norm_layer(dim)
        self.query_norm = norm_layer(dim)
        self.context_norm = norm_layer(dim)
        # logger.info(f"{self.query_norm=}, {self.context_norm=}")

        self.xattn = CrossAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            # qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )
        self.ls_xattn = (
            LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        )
        self.drop_xattn = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        # self.norm2 = norm_layer(dim)
        self.mlp_norm = norm_layer(dim)
        self.mlp = mlp_layer(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=proj_drop,
        )
        self.ls_mlp = (
            LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        )
        self.drop_mlp = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x = query + self.drop_xattn(
            self.ls_xattn(
                self.xattn(self.query_norm(query), self.context_norm(context))
            )
        )
        x = x + self.drop_mlp(self.ls_mlp(self.mlp(self.mlp_norm(x))))
        return x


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

    def init(self, embed_dim: int):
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


class SpacialOutputAdapter(nn.Module):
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
        num_learnable_tokens: int = 0,  # MultiMAE has learnable_pos_emb not learnable_tokens, but I first test if we can use same pos embedding for all modalities
        has_learnable_embed: bool = False,
        pos_embed_type: str = "perceptron",
        reconstruct_rate: float = 1.0,  # among the masked tokens, how many are reconstructed
        reconstruct_all_testing: bool = True,  # if True, all tokens are reconstructed during testing
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        # =====================================================================
        # store additional parameters here:
        self.out_channels = out_channels
        self.img_size = to_3tuple(img_size)
        self.patch_size = to_3tuple(patch_size)
        self.enc_embed_dim = enc_embed_dim
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.depth = depth
        # self.mlp_ratio = mlp_ratio  # can be removed here
        # self.qkv_bias = qkv_bias  # can be removed here
        # self.drop_path_rate = drop_path_rate  # can be removed here
        # self.attn_drop_rate = attn_drop_rate  # can be removed here
        # self.norm_layer = norm_layer  # can be removed here
        self.reconstruct_rate = reconstruct_rate
        self.reconstruct_all_testing = reconstruct_all_testing
        self.use_x_attn_block = use_x_attn_block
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
        if self.has_learnable_embed:
            self.learnable_embed = nn.Parameter(torch.randn(1, 1, embed_dim))

        # positional embedding
        if pos_embed_type == "perceptron":
            self.pos_embed = build_perceptron_position_embedding(
                num_patches=self.patchified_dim[0]
                * self.patchified_dim[1]
                * self.patchified_dim[2],
                embed_dim=embed_dim,
            )
        elif pos_embed_type == "sincos":
            self.pos_embed = build_3d_sincos_position_embedding(
                grid_size=self.patchified_dim, embed_dim=embed_dim
            )
        else:
            raise NotImplementedError(
                f"pos_embed_type {pos_embed_type} not implemented"
            )

        # mask token for patches that need to be reconstructed
        self.mask_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        torch.nn.init.normal_(self.mask_token, std=0.02)  # as MAE

        # =====================================================================
        # initialize main part of model here
        if use_x_attn_block:
            logging.info("Using CrossAttentionBlock")
            # my contribution, use CrossAttention for every Attention step
            # in decoder
            if depth > 0:
                dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
                self.blocks = nn.ModuleList(
                    [
                        CrossAttentionBlock(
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
            else:
                self.blocks = nn.Identity()
        else:
            logging.info("Using normal MultiMAE decoder architecture")
            # MultiMAE version, uses CrossAttention followed by normal transformer blocks
            self.xattn = CrossAttention(
                dim=embed_dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop_rate,
                # proj_drop=drop_rate ?
            )
            self.context_norm = norm_layer(embed_dim)
            self.query_norm = norm_layer(embed_dim)
            self.out_norm = norm_layer(embed_dim)
            # self.block_norm = norm_layer(embed_dim)

            mlp_hidden_dim = int(embed_dim * mlp_ratio)
            self.mlp = nn.Sequential(
                nn.Linear(embed_dim, mlp_hidden_dim),
                nn.GELU(),
                nn.Linear(mlp_hidden_dim, embed_dim),
            )

            if depth > 0:
                dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
                self.blocks = nn.Sequential(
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
            else:
                self.blocks = nn.Identity()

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

    def init(self, enc_embed_dim: int):
        self.enc_embed_dim = enc_embed_dim
        self.proj_context = nn.Linear(enc_embed_dim, self.embed_dim)

    def forward(
        self,
        encoder_tokens,
        task_range: Optional[Tuple[int, int]],
        perm_idx: Optional[torch.Tensor],
        patchified_dim: Tuple[int, int, int] = None,
    ):
        # task range contains the range in encoder tokens which belong to this task
        # if task_range is not None:
        #     num_selected_tokens = task_range[1] - task_range[0]
        # else:
        #     # if task is not in the encoder tokens, all query tokens will be masked
        #     num_selected_tokens = 0
        num_selected_tokens = task_range[1] - task_range[0] if task_range is not None else 0
            
        num_patches = self.num_patches if patchified_dim is None else patchified_dim[0] * patchified_dim[1] * patchified_dim[2]
        num_masked_tokens = num_patches - num_selected_tokens # put select ratio here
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
        pos_embed = self.pos_embed if patchified_dim is None else interpolate_pos_embed(self.pos_embed, self.patchified_dim, patchified_dim)
        batch_pos_embed = pos_embed.repeat(batch_size, 1, 1)

        # shuffle positional embeddings in the same way as patches
        # only necessary (and possible) if there are selected tokens
        # if num_selected_tokens > 0:
        #     batch_pos_embed = batch_pos_embed[
        #         torch.arange(batch_size)[:, None], perm_idx, ...
        #     ]
        batch_pos_embed = batch_pos_embed[
            torch.arange(batch_size)[:, None], perm_idx, ...
        ]

        batch_pos_embed = batch_pos_embed[:, :num_selected_tokens+num_masked_tokens, ...]
        # the query only uses context tokens specific for this task
        # if task is not in the encoder tokens, all query tokens will be masked
        if task_range is not None:
            queries = context_tokens[:, task_range[0] : task_range[1]]
            queries = torch.cat([queries, masked_tokens], dim=1)
        else:
            queries = masked_tokens
        # add positional embedding to queries
        queries = queries + batch_pos_embed

        # add learnable tokens for this task
        if self.num_learnable_tokens > 0:
            queries = torch.cat([self.learnable_tokens, queries], dim=1)

        # add learnable embedding to queries
        if self.has_learnable_embed:
            queries = queries + self.learnable_embed

        if self.use_x_attn_block:
            # uses cross attention blocks instead of single cross attention
            # followed by normal transformer blocks
            x = queries
            for block in self.blocks:
                x = block(x, context_tokens)
        else:
            x = self.xattn(self.query_norm(queries), self.context_norm(context_tokens))
            x = x + self.mlp(self.out_norm(x))

            x = self.blocks(x)

        # project token to number of values in one patch
        x = self.out_proj(x)
        # print(f"x after out_proj mean: {x.mean()}, std: {x.std()}")

        # rearrange projected tokens to patch shape
        x = rearrange(
            x,
            "b t (c x y z) -> b t c x y z",
            x=self.patch_size[0],
            y=self.patch_size[1],
            z=self.patch_size[2],
        )

        # remove learnable tokens
        if self.num_learnable_tokens > 0:
            x = x[:, self.num_learnable_tokens :, ...]

        if self.out_channels > 1:
            x = x.softmax(dim=2)

        return x


class SegmenterOutputAdapter(nn.Module):
    def __init__(
        self,
        num_classes: int,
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
        use_x_attn_block: bool = False,
        num_learnable_tokens: int = 0,  # MultiMAE has learnable_pos_emb not learnable_tokens, but I first test if we can use same pos embedding for all modalities
        has_learnable_embed: bool = False,
        pos_embed_type: str = "perceptron",
        reconstruct_rate: float = 1.0,  # among the masked tokens, how many are reconstructed
        reconstruct_all_testing: bool = True,  # if True, all tokens are reconstructed during testing
        apply_softmax: bool = False, 
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        # =====================================================================
        # store additional parameters here:
        self.num_classes = num_classes
        self.out_channels = num_classes
        self.img_size = to_3tuple(img_size)
        self.patch_size = to_3tuple(patch_size)
        self.enc_embed_dim = enc_embed_dim
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.depth = depth
        self.reconstruct_rate = reconstruct_rate
        self.reconstruct_all_testing = reconstruct_all_testing
        self.use_x_attn_block = use_x_attn_block
        self.num_learnable_tokens = num_learnable_tokens
        self.has_learnable_embed = has_learnable_embed
        self.patchified_dim = calc_patchified_dim(self.img_size, self.patch_size)
        self.num_patches = (
            self.patchified_dim[0] * self.patchified_dim[1] * self.patchified_dim[2]
        )
        self.apply_softmax = apply_softmax
        self.scale = embed_dim ** -0.5
        
        # =====================================================================
        self.cls_tokens = nn.Parameter(torch.randn(1, num_classes, embed_dim))
        trunc_normal_(self.cls_tokens, std=.02)

        # number of values in each patch
        self.dim_patch = (
            self.patch_size[0]
            * self.patch_size[1]
            * self.patch_size[2]
            * self.num_classes
        )
        
        self.out_proj = nn.Linear(num_classes, self.dim_patch)
        self.patch_proj = nn.Parameter(self.scale * torch.randn(self.embed_dim, self.embed_dim))
        self.classes_proj = nn.Parameter(self.scale * torch.randn(self.embed_dim, self.embed_dim))
        
        self.mask_norm = norm_layer(num_classes)
        
        # positional embedding
        if pos_embed_type == "perceptron":
            self.pos_embed = build_perceptron_position_embedding(
                num_patches=self.patchified_dim[0]
                * self.patchified_dim[1]
                * self.patchified_dim[2],
                embed_dim=embed_dim,
            )
        elif pos_embed_type == "sincos":
            self.pos_embed = build_3d_sincos_position_embedding(
                grid_size=self.patchified_dim, embed_dim=embed_dim
            )
        else:
            raise NotImplementedError(
                f"pos_embed_type {pos_embed_type} not implemented"
            )
            
        # mask token for patches that need to be reconstructed
        self.mask_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        torch.nn.init.normal_(self.mask_token, std=0.02)  # as MAE

        # =====================================================================
        # initialize main part of model here
        if use_x_attn_block:
            logging.info("Using CrossAttentionBlock")
            # my contribution, use CrossAttention for every Attention step
            # in decoder
            if depth > 0:
                dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
                self.blocks = nn.ModuleList(
                    [
                        CrossAttentionBlock(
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
            else:
                self.blocks = nn.Identity()
        else:
            logging.info("Using normal MultiMAE decoder architecture")
            # MultiMAE version, uses CrossAttention followed by normal transformer blocks
            self.xattn = CrossAttention(
                dim=embed_dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop_rate,
                # proj_drop=drop_rate ?
            )
            self.context_norm = norm_layer(embed_dim)
            self.query_norm = norm_layer(embed_dim)
            self.out_norm = norm_layer(embed_dim)
            # self.block_norm = norm_layer(embed_dim)

            mlp_hidden_dim = int(embed_dim * mlp_ratio)
            self.mlp = nn.Sequential(
                nn.Linear(embed_dim, mlp_hidden_dim),
                nn.GELU(),
                nn.Linear(mlp_hidden_dim, embed_dim),
            )

            if depth > 0:
                dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
                self.blocks = nn.Sequential(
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
            else:
                self.blocks = nn.Identity()


        if self.enc_embed_dim is not None:
            self.init(enc_embed_dim=enc_embed_dim) 

    def init(self, enc_embed_dim: int):
        self.enc_embed_dim = enc_embed_dim
        self.proj_context = nn.Linear(enc_embed_dim, self.embed_dim)

    def forward(
        self,
        encoder_tokens,
        task_range: Optional[Tuple[int, int]],
        perm_idx: Optional[torch.Tensor],
        patchified_dim: Tuple[int, int, int] = None,
    ):
        
        # task range contains the range in encoder tokens which belong to this task
        if task_range is not None:
            num_selected_tokens = task_range[1] - task_range[0]
        else:
            # if task is not in the encoder tokens, all query tokens will be masked
            num_selected_tokens = 0
        
        num_patches = self.num_patches if patchified_dim is None else patchified_dim[0] * patchified_dim[1] * patchified_dim[2]
        num_masked_tokens = num_patches - num_selected_tokens # put select ratio here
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
        pos_embed = self.pos_embed if patchified_dim is None else interpolate_pos_embed(self.pos_embed, self.patchified_dim, patchified_dim)
        batch_pos_embed = pos_embed.repeat(batch_size, 1, 1)
        
        # copy cls_tokens for each sample in batch
        cls_tokens = self.cls_tokens.repeat(batch_size, 1, 1)

        # shuffle positional embeddings in the same way as patches
        # only necessary (and possible) if there are selected tokens
        if num_selected_tokens > 0:
            batch_pos_embed = batch_pos_embed[
                torch.arange(batch_size)[:, None], perm_idx, ...
            ]

        batch_pos_embed = batch_pos_embed[:, :num_selected_tokens+num_masked_tokens, ...]
        # the query only uses context tokens specific for this task
        # if task is not in the encoder tokens, all query tokens will be masked
        if task_range is not None:
            queries = context_tokens[:, task_range[0] : task_range[1]]
            queries = torch.cat([queries, masked_tokens], dim=1)
        else:
            queries = masked_tokens
        # add positional embedding to queries
        queries = queries + batch_pos_embed

        # add cls_tokens to queries
        queries = torch.cat([cls_tokens, queries], dim=1)

        # # add learnable tokens for this task
        # if self.num_learnable_tokens > 0:
        #     queries = torch.cat([self.learnable_tokens, queries], dim=1)

        # add learnable embedding to queries
        if self.has_learnable_embed:
            queries = queries + self.learnable_embed

        if self.use_x_attn_block:
            # uses cross attention blocks instead of single cross attention
            # followed by normal transformer blocks
            x = queries
            for block in self.blocks:
                x = block(x, context_tokens)
        else:
            x = self.xattn(self.query_norm(queries), self.context_norm(context_tokens))
            x = x + self.mlp(self.out_norm(x))

            x = self.blocks(x)

        # split cls token from other tokens
        cls_seg_feat = x[:, :self.num_classes, ...]
        patches = x[:, self.num_classes:, ...]            

        patches = patches @ self.patch_proj
        cls_seg_feat = cls_seg_feat @ self.classes_proj
        
        patches = patches.norm(dim=-1, keepdim=True)
        cls_seg_feat = cls_seg_feat.norm(dim=-1, keepdim=True)

        masks = patches @ cls_seg_feat.transpose(1, 2)
        masks = self.mask_norm(masks)
        
        if reconstruct_rate < 1.0: 
            zero_mask = torch.zeros(batch_size, 1, self.num_classes)
            zero_mask[:, :, 0] = 1
            num_pred_tokens = masks.shape[1]
            num_missing_tokens = num_patches - num_pred_tokens
            zero_masks = zero_mask.repeat(1, num_missing_tokens, 1)
            masks = torch.cat([masks, zero_masks], dim=1)
            
        masks = masks.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        # masks = masks.repeat(1, 1, 1, 16, 16, 16)
        if perm_idx is not None:
            masks = unshuffle_patches(masks, perm_idx, patch_size=1)
        
        masks = unpatchify(masks, img_size=self.patchified_dim, patch_size=1)
        
        masks = torch.functional.F.interpolate(masks, size=self.img_size, mode='trilinear')
        masks = patchify(masks, patch_size=self.patch_size)
        if perm_idx is not None: 
            masks, _ = shuffle_patches(masks, patch_size=self.patch_size, permutations=perm_idx)

        # if self.apply_softmax: 
        #     masks = masks.softmax(dim=2)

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
        use_x_attn_block: bool = False,
        num_learnable_tokens: int = 0,  # MultiMAE has learnable_pos_emb not learnable_tokens, but I first test if we can use same pos embedding for all modalities
        has_learnable_embed: bool = False,
        pos_embed_type: str = "perceptron",
        reconstruct_rate: float = 1.0,  # among the masked tokens, how many are reconstructed
        reconstruct_all_testing: bool = True,  # if True, all tokens are reconstructed during testing
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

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
        # self.mlp_ratio = mlp_ratio  # can be removed here
        # self.qkv_bias = qkv_bias  # can be removed here
        # self.drop_path_rate = drop_path_rate  # can be removed here
        # self.attn_drop_rate = attn_drop_rate  # can be removed here
        # self.norm_layer = norm_layer  # can be removed here
        self.reconstruct_rate = reconstruct_rate
        self.reconstruct_all_testing = reconstruct_all_testing
        self.use_x_attn_block = use_x_attn_block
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
        if self.has_learnable_embed:
            self.learnable_embed = nn.Parameter(torch.randn(1, 1, embed_dim))

        # positional embedding
        if pos_embed_type == "perceptron":
            self.pos_embed = build_perceptron_position_embedding(
                num_patches=self.patchified_dim[0]
                * self.patchified_dim[1]
                * self.patchified_dim[2],
                embed_dim=embed_dim,
            )
        elif pos_embed_type == "sincos":
            self.pos_embed = build_3d_sincos_position_embedding(
                grid_size=self.patchified_dim, embed_dim=embed_dim
            )
        else:
            raise NotImplementedError(
                f"pos_embed_type {pos_embed_type} not implemented"
            )

        # mask token for patches that need to be reconstructed
        self.mask_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        torch.nn.init.normal_(self.mask_token, std=0.02)  # as MAE

        # =====================================================================
        # initialize main part of model here
        if use_x_attn_block:
            logging.info("Using CrossAttentionBlock")
            # my contribution, use CrossAttention for every Attention step
            # in decoder
            if depth > 0:
                dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
                self.blocks = nn.ModuleList(
                    [
                        CrossAttentionBlock(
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
            else:
                self.blocks = nn.Identity()
        else:
            logging.info("Using normal MultiMAE decoder architecture")
            # MultiMAE version, uses CrossAttention followed by normal transformer blocks
            self.xattn = CrossAttention(
                dim=embed_dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop_rate,
                # proj_drop=drop_rate ?
            )
            self.context_norm = norm_layer(embed_dim)
            self.query_norm = norm_layer(embed_dim)
            self.out_norm = norm_layer(embed_dim)
            # self.block_norm = norm_layer(embed_dim)

            mlp_hidden_dim = int(embed_dim * mlp_ratio)
            self.mlp = nn.Sequential(
                nn.Linear(embed_dim, mlp_hidden_dim),
                nn.GELU(),
                nn.Linear(mlp_hidden_dim, embed_dim),
            )

            if depth > 0:
                dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
                self.blocks = nn.Sequential(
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
            else:
                self.blocks = nn.Identity()

        # number of values in each patch
        self.dim_patch = (
            self.patch_size[0]
            * self.patch_size[1]
            * self.patch_size[2]
            * self.out_channels
        )
        self.out_proj = nn.Linear(embed_dim, self.dim_patch)


        input_module = torch.nn.Sequential(
            torch.nn.Conv3d(in_channels=embed_dim, out_channels=setr_embed_dim, kernel_size=3, padding=1), 
            # torch.nn.LayerNorm([256, *self.patchified_dim]), 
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
                torch.nn.Conv3d(in_channels=setr_embed_dim, out_channels=setr_embed_dim, kernel_size=3, padding=1), 
                # torch.nn.LayerNorm([256, *[p * 2 ** (i + 1) for p in self.patchified_dim]]), 
                torch.nn.ReLU(),
            )
            for i in range(n_upsamples - 2)
        ]

        output_module = torch.nn.Sequential(
            torch.nn.Conv3d(in_channels=setr_embed_dim, out_channels=out_channels, kernel_size=3, padding=1), 
            # torch.nn.LayerNorm([out_channels, *[p * 2 ** (n_upsamples - 1) for p in self.patchified_dim]]), 
            torch.nn.ReLU(),
        )

        self.setr_decoder = torch.nn.ModuleList([input_module, *intermediate_modules, output_module])

        if self.enc_embed_dim is not None:
            self.init(enc_embed_dim=enc_embed_dim)

    def init(self, enc_embed_dim: int):
        self.enc_embed_dim = enc_embed_dim
        self.proj_context = nn.Linear(enc_embed_dim, self.embed_dim)

    def forward(
        self,
        encoder_tokens,
        task_range: Optional[Tuple[int, int]],
        perm_idx: Optional[torch.Tensor],
        patchified_dim: Tuple[int, int, int] = None,
    ):
        # task range contains the range in encoder tokens which belong to this task
        # if task_range is not None:
        #     num_selected_tokens = task_range[1] - task_range[0]
        # else:
        #     # if task is not in the encoder tokens, all query tokens will be masked
        #     num_selected_tokens = 0
        num_selected_tokens = task_range[1] - task_range[0] if task_range is not None else 0
            
        num_patches = self.num_patches if patchified_dim is None else patchified_dim[0] * patchified_dim[1] * patchified_dim[2]
        num_masked_tokens = num_patches - num_selected_tokens # put select ratio here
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
        pos_embed = self.pos_embed if patchified_dim is None else interpolate_pos_embed(self.pos_embed, self.patchified_dim, patchified_dim)
        batch_pos_embed = pos_embed.repeat(batch_size, 1, 1)
        # print(f"{batch_pos_embed.shape=}")

        # shuffle positional embeddings in the same way as patches
        # only necessary (and possible) if there are selected tokens
        if perm_idx is not None:
            batch_pos_embed = batch_pos_embed[
                torch.arange(batch_size)[:, None], perm_idx, ...
            ]
        # batch_pos_embed = batch_pos_embed[
        #     torch.arange(batch_size)[:, None], perm_idx, ...
        # ]
        # print(f"{batch_pos_embed.shape=}")
        
        # print(f"{num_selected_tokens=}")
        # print(f"{num_masked_tokens=}")
        # print(f"{(num_selected_tokens+num_masked_tokens)=}")
        # print(f"{batch_pos_embed.shape=}")
        batch_pos_embed = batch_pos_embed[:, :(num_selected_tokens+num_masked_tokens), ...]
        # print(f"{batch_pos_embed.shape=}")
        # the query only uses context tokens specific for this task
        # if task is not in the encoder tokens, all query tokens will be masked
        if task_range is not None:
            queries = context_tokens[:, task_range[0] : task_range[1]]
            queries = torch.cat([queries, masked_tokens], dim=1)
        else:
            queries = masked_tokens
            # print(f"{masked_tokens.shape=}")
        # add positional embedding to queries
        queries = queries + batch_pos_embed
        # print(f"{queries.shape=}")

        # add learnable tokens for this task
        if self.num_learnable_tokens > 0:
            queries = torch.cat([self.learnable_tokens, queries], dim=1)
        # print(f"{queries.shape=}")

        # add learnable embedding to queries
        if self.has_learnable_embed:
            queries = queries + self.learnable_embed

        # print(f"{queries.shape=}")

        if self.use_x_attn_block:
            # uses cross attention blocks instead of single cross attention
            # followed by normal transformer blocks
            x = queries
            for block in self.blocks:
                x = block(x, context_tokens)
        else:
            x = self.xattn(self.query_norm(queries), self.context_norm(context_tokens))
            x = x + self.mlp(self.out_norm(x))

            x = self.blocks(x)

        x = x.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        if perm_idx is not None: 
            x = unshuffle_patches(x, perm_idx, patch_size=1)
        x = unpatchify(x, self.patchified_dim, patch_size=1)
        
        for module in self.setr_decoder: 
            x = module(x)
            x = torch.functional.F.interpolate(x, scale_factor=2)

        x = patchify(x, self.patch_size)
        x, _ = shuffle_patches(x, patch_size=self.patch_size, permutations=perm_idx)
        
        # if self.out_channels > 1:
        #     x = x.softmax(dim=2)

        return x



# =============================================================================
# MultiMAE model for 3D data


class MultiMAE3D(torch.nn.Module):
    def __init__(
        self,
        input_adapters: Dict[str, nn.Module],
        output_adapters: Dict[str, nn.Module],
        mask_ratio: Dict[str, float],  # TODO: change to Dirichlet distribution
        img_size: Union[int, Tuple[int, int, int]] = (224, 224, 160),
        patch_size: Union[int, Tuple[int, int, int]] = (16, 16, 16),
        num_global_tokens: int = 1,
        embed_dim: int = 768,
        num_heads: int = 12,
        depth: int = 12,
        mlp_ratio: float = 4.0,
        pos_embed_type: str = "perceptron",  # TODO: add other positional embedding types
        qkv_bias: bool = True,  # as MultiMAE
        drop_path_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        norm_layer: nn.Module = partial(nn.LayerNorm, eps=1e-6),  # as MultiMAE
        num_drloc_pairs: int = 0,
        # return_as_image: bool = False,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        # =====================================================================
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
        self.mlp_ratio = mlp_ratio
        self.mask_ratio = mask_ratio
        self.pos_embed_type = pos_embed_type
        self.qkv_bias = qkv_bias
        self.num_drloc_pairs = num_drloc_pairs
        # self.return_as_image = return_as_image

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

        for _, output_adapter in output_adapters.items():
            output_adapter.init(enc_embed_dim=embed_dim)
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
        if self.pos_embed_type == "perceptron":
            self.pos_embed = build_perceptron_position_embedding(
                num_patches=self.num_patches, embed_dim=self.embed_dim
            )
        elif pos_embed_type == "sincos":
            self.pos_embed = build_3d_sincos_position_embedding(
                grid_size=self.patchified_dim, embed_dim=embed_dim
            )
        else:
            raise NotImplementedError(
                f"pos_embed_type {self.pos_embed_type} not implemented"
            )

        # =====================================================================
        # init encoder transformer blocks
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.encoder = nn.Sequential(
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
        # return_as_dict: bool = True,
        return_as_dict: bool = False,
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
        for task in self.input_adapters:
    
            # Patchify task
            patches = patchify(x[task], self.patch_size)
            # Shuffle patches for masking
            if permutations is not None:
                patches_shuffled, perm_idx = shuffle_patches(
                    patches, self.patch_size, permutations[task]
                )
            else:
                patches_shuffled, perm_idx = shuffle_patches(patches, self.patch_size)

            perm_indices[task] = perm_idx

            # Compute number of selected (kept) patches
            batch_size = patches.shape[0]
            num_patches = patches.shape[1]
            if mask_ratio is None:
                mr = self.mask_ratio.get(task, mask_ratio)
                num_selected_patches = int((1 - mr) * num_patches)
            else:
                if isinstance(mask_ratio, float):
                    num_selected_patches = int((1 - mask_ratio) * num_patches)
                elif isinstance(mask_ratio, dict): 
                    num_selected_patches = int((1 - mask_ratio[task]) * num_patches)
                else: 
                    raise NotImplementedError

            # Use the first num_selected_patches of the shuffled patches for selection
            selected_shuffled_patches = patches_shuffled[:, :num_selected_patches]
            # selected_perm_idx = perm_idx[:, :num_selected_patches]
            selected_patches[task] = selected_shuffled_patches

            # The remaining patches are masked
            masked_shuffled_patches = patches_shuffled[:, num_selected_patches:]
            # masked_perm_idx = perm_idx[:, num_selected_patches:]
            masked_patches[task] = masked_shuffled_patches

            # Tokenize selected patches
            if self.input_adapters[task] is None:
                continue
            tokens[task] = self.input_adapters[task](selected_shuffled_patches)

            # check if image has same shape as default. If not interpolte positional embeddings
            input_img_size = x[task].shape[2:]
            input_patchified_dim = calc_patchified_dim(input_img_size, self.patch_size)
            if input_patchified_dim != self.patchified_dim:
                pos_embed = interpolate_pos_embed(self.pos_embed, self.patchified_dim, input_patchified_dim)
            else: 
                pos_embed = self.pos_embed
            # repeat pos_emb for each batch element
            batch_pos_embed = pos_embed.repeat(tokens[task].shape[0], 1, 1)
            # print(f"batch_pos_emb: {batch_pos_emb.shape}")

            # Shuffle positional embeddings in the same way as patches and only
            # select the first num_selected_patches
            batch_pos_embed = batch_pos_embed[
                torch.arange(batch_size)[:, None], perm_idx, ...
            ]
            selected_pos_embed[task] = batch_pos_embed[:, :num_selected_patches]
            masked_batch_pos_embed = batch_pos_embed[:, num_selected_patches:]
            # selected_pos_embed[task] = selected_batch_pos_embed
            # masked_pos_emb[task] = masked_batch_pos_emb
            # print(f"selected_batch_pos_emb: {selected_batch_pos_emb.shape}")
            # print(f"masked_batch_pos_emb: {masked_batch_pos_emb.shape}")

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

        input_tokens = torch.cat([tokens[task] for task in task_order], dim=1)

        if self.num_global_tokens > 0:
            # Repeat global tokens for each batch element
            batch_global_tokens = self.global_tokens.repeat(input_tokens.shape[0], 1, 1)
            input_tokens = torch.cat([batch_global_tokens, input_tokens], dim=1)

        # =====================================================================
        # Pass through transformer
        encoder_tokens = self.encoder(input_tokens)

        # =====================================================================
        # Pass through DRLoc if needed
        if self.num_drloc_pairs > 0:
            pred_distances, distances = self.drloc(
                encoder_tokens, perm_indices, task_ranges, self.num_drloc_pairs
            )

        # =====================================================================
        # Pass through output adapters

        # if self.num_global_tokens > 0:
        #     encoder_global_tokens = encoder_tokens[:, : self.num_global_tokens]

        # Output adapters
        patchified_dim = None if input_patchified_dim == self.patchified_dim else input_patchified_dim
        for task, output_adapter in self.output_adapters.items():
            # num_masked_tokens = masked_patches[task].shape[1]
            task_range = task_ranges[task] if task in task_ranges else None
            perm_index = perm_indices[task] if task in perm_indices else None
            output_patches = output_adapter(
                encoder_tokens, task_range, perm_index, patchified_dim
            )
            # recon_patches = output_patches[:, :num_masked_tokens]
            # reconstructed_patches[task] = recon_patches
            num_selected_patches = selected_patches[task].shape[1] if task in selected_patches else 0
            num_masked_patches = output_patches.shape[1] - num_selected_patches
            if task in masked_patches:
                masked_patches[task] = masked_patches[task][:, :num_masked_patches]  # remove the patches ignored by the decoder
            
            if return_as_image: # only for testing, needs full size
                if perm_index is not None:
                    # print(f"has perm_idx")
                    output_patches = unshuffle_patches(output_patches, perm_index) 
                # output_patches = unpatchify(output_patches, self.img_size, self.patch_size)
                output_patches = unpatchify(output_patches, input_img_size, self.patch_size)
                
            reconstructed_patches[task] = output_patches
        
        if return_as_image:
            for task in selected_patches: 
                if task in masked_patches:
                    # print(f"{task} in masked_patches")
                    patches = torch.cat([selected_patches[task], torch.zeros_like(masked_patches[task])], dim=1)
                    patches = unshuffle_patches(patches, perm_indices[task])
                    # patches = unpatchify(patches, self.img_size, self.patch_size)
                    patches = unpatchify(patches, input_img_size, self.patch_size)
                    selected_patches[task] = patches # overwrite selected patches with full size image of selected and masked (zeros)
                else: 
                    # print(f"{task} NOT in masked_patches")
                    pass
                    # selected_patches[task] = torch.zeros_like(output_patches)


        if return_as_dict:
            return_dict = {
                'selected_patches': selected_patches,
                'masked_patches': masked_patches,
                'perm_indices': perm_indices,
                'tokens': tokens,
                'encoder_tokens': encoder_tokens,
                'pred_distances': pred_distances if self.num_drloc_pairs > 0 else None,
                'distances': distances if self.num_drloc_pairs > 0 else None,
                'task_ranges': task_ranges,
                'reconstructed_patches': reconstructed_patches,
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
    pos_embed_type: str = "perceptron",
    depth: int = 12,
    num_heads: int = 12,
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
    # modalities = cfg.datasets.sequences_to_use # ["t1", "t1c", "t2", "fla"]
    # input_tasks = input_tasks or cfg.datasets.sequences_to_use

    # prepare input adpaters
    input_adapters = instantiate_input_adapters(cfg, **cfg.model.model_params)
    # input_adapters = OrderedDict(
    #     [
    #         (
    #             task,
    #             PatchedInputAdapter(
    #                 1,
    #                 img_size,
    #                 patch_size,
    #                 embed_dim=embed_dim,
    #                 has_learnable_embed=input_has_learnable_embed,
    #             ),
    #         )
    #         for task in input_tasks
    #     ]
    # )

    # output_tasks = output_tasks or cfg.datasets.sequences_to_use 
    output_adapters = instantiate_output_adapters(cfg, **cfg.model.model_params)
    # # prepare output adapters
    # output_adapters = OrderedDict(
    #     [
    #         (
    #             task,
    #             SpacialOutputAdapter(
    #                 1 if task != "seg" else num_seg_classes,
    #                 img_size,
    #                 patch_size,
    #                 embed_dim=decoder_embed_dim,
    #                 num_heads=decoder_num_heads,
    #                 depth=decoder_depth,
    #                 num_learnable_tokens=decoder_num_learnable_tokens,
    #                 has_learnable_embed=decoder_has_learnable_embed,
    #                 use_x_attn_block=use_x_attn_block,
    #                 pos_embed_type=pos_embed_type,
    #                 reconstruct_rate=decoder_reconstruct_rate,
    #                 reconstruct_all_testing=decoder_reconstruct_all_testing,
    #             ),
    #         )
    #         for task in output_tasks
    #     ]
    # )

    if isinstance(mask_ratio, float):
        mask_ratio = {task: mask_ratio for task in input_tasks}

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
        pos_embed_type=pos_embed_type,
        num_drloc_pairs=num_drloc_pairs,
        # return_as_image=return_as_image
    )

def instantiate_input_adapters(
    cfg: OmegaConf, 
    img_size: Union[int, Tuple[int, int, int]],
    patch_size: Union[int, Tuple[int, int, int]],
    input_tasks: List[str] = None, 
    embed_dim: int = 768,
    input_has_learnable_embed: bool = False,
    **kwawrgs,
): 

    input_tasks = input_tasks or cfg.datasets.sequences_to_use
    input_adapters = []
    for task in input_tasks:
        adapter = PatchedInputAdapter(
            1,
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
    output_tasks: List[str] = None,
    decoder_embed_dim: int = 256,
    num_seg_classes: int = 3,
    pos_embed_type: str = "perceptron",
    decoder_depth: int = 3,
    decoeder_num_heads: int = 4,
    decoder_num_learnable_tokens: bool = 0,
    decoder_has_learnable_embed: bool = False,
    decoder_reconstruct_rate: float = 0.6,
    decoder_reconstruct_all_testing: bool = True,
    use_x_attn_block: bool = True,
    seg_output_adapter_type: str = "spatial", 
    **kwargs,
):    
    output_tasks = output_tasks or cfg.datasets.sequences_to_use
    output_adapters = [] 
    for task in output_tasks: 
        if task == "seg" and seg_output_adapter_type != "spatial":
            if seg_output_adapter_type == "segmenter":
                adapter = SegmenterOutputAdapter(
                    num_classes=num_seg_classes,
                    img_size=img_size,
                    patch_size=patch_size,
                    embed_dim=decoder_embed_dim,
                    num_heads=decoeder_num_heads,
                    depth=decoder_depth,
                    has_learnable_embed=decoder_has_learnable_embed,
                    use_x_attn_block=use_x_attn_block,
                    pos_embed_type=pos_embed_type,
                    reconstruct_rate=decoder_reconstruct_rate,
                    reconstruct_all_testing=decoder_reconstruct_all_testing, 
                )
            elif seg_output_adapter_type == "setr": 
                adapter = SETROutputAdapter(
                    out_channels=num_seg_classes, 
                    img_size=img_size,
                    patch_size=patch_size,
                    embed_dim=decoder_embed_dim, 
                    num_heads=decoeder_num_heads,
                    depth=decoder_depth,
                    has_learnable_embed=decoder_has_learnable_embed,
                    use_x_attn_block=use_x_attn_block,
                    pos_embed_type=pos_embed_type,
                    reconstruct_rate=decoder_reconstruct_rate,
                    reconstruct_all_testing=decoder_reconstruct_all_testing,   
                ) 
            else: 
                raise NotImplementedError(f"seg_output_adapter_type {seg_output_adapter_type} not implemented")
        else:
            adapter = SpacialOutputAdapter(
                1 if task != "seg" else num_seg_classes,
                img_size,
                patch_size,
                embed_dim=decoder_embed_dim,
                num_heads=decoeder_num_heads,
                depth=decoder_depth,
                num_learnable_tokens=decoder_num_learnable_tokens,
                has_learnable_embed=decoder_has_learnable_embed,
                use_x_attn_block=use_x_attn_block,
                pos_embed_type=pos_embed_type,
                reconstruct_rate=decoder_reconstruct_rate,
                reconstruct_all_testing=decoder_reconstruct_all_testing,
            )
        output_adapters.append((task, adapter))

    return OrderedDict(output_adapters)