import math
from pathlib import Path
from random import randint
from functools import partial
from collections import namedtuple
from multiprocessing import cpu_count

import gecatsim as xc
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torchvision import transforms as T, utils
from einops import rearrange, reduce, repeat
from tqdm.auto import tqdm
from ema_pytorch import EMA
from accelerate import Accelerator

from denoising_diffusion_pytorch.attend import Attend
from denoising_diffusion_pytorch.version import __version__

import os

# ============================================================
# constants
# ============================================================
ModelPrediction = namedtuple('ModelPrediction', ['pred_noise', 'pred_x_start'])

# ============================================================
# helper functions
# ============================================================

def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d


def cast_tuple(t, length=1):
    if isinstance(t, tuple):
        return t
    return ((t,) * length)


def divisible_by(numer, denom):
    return (numer % denom) == 0


def identity(t, *args, **kwargs):
    return t


def cycle(dl):
    while True:
        for data in dl:
            yield data


def has_int_squareroot(num):
    return (math.sqrt(num) ** 2) == num


def num_to_groups(num, divisor):
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr


def normalize_to_neg_one_to_one(img):
    return img * 2 - 1


def unnormalize_to_zero_to_one(t):
    return (t + 1) * 0.5

# ============================================================
# 3D helper modules
# ============================================================

def Upsample3D(dim, dim_out=None):
    return nn.Sequential(
        nn.Upsample(scale_factor=(2, 2, 2), mode='nearest'),
        nn.Conv3d(dim, default(dim_out, dim), 3, padding=1)
    )


def Downsample3D(dim, dim_out=None):
    return nn.Sequential(
        rearrange_layer_3d_downsample(),
        nn.Conv3d(dim * 8, default(dim_out, dim), 1)
    )


class rearrange_layer_3d_downsample(nn.Module):
    def forward(self, x):
        # x: [b, c, d, h, w] -> [b, c*8, d/2, h/2, w/2]
        return rearrange(
            x,
            'b c (d p1) (h p2) (w p3) -> b (c p1 p2 p3) d h w',
            p1=2, p2=2, p3=2
        )


class RMSNorm3D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, dim, 1, 1, 1))

    def forward(self, x):
        return F.normalize(x, dim=1) * self.g * (x.shape[1] ** 0.5)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim, theta=10000):
        super().__init__()
        self.dim = dim
        self.theta = theta

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(self.theta) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class RandomOrLearnedSinusoidalPosEmb(nn.Module):
    def __init__(self, dim, is_random=False):
        super().__init__()
        assert divisible_by(dim, 2)
        half_dim = dim // 2
        self.weights = nn.Parameter(torch.randn(half_dim), requires_grad=not is_random)

    def forward(self, x):
        x = rearrange(x, 'b -> b 1')
        freqs = x * rearrange(self.weights, 'd -> 1 d') * 2 * math.pi
        fouriered = torch.cat((freqs.sin(), freqs.cos()), dim=-1)
        fouriered = torch.cat((x, fouriered), dim=-1)
        return fouriered

# ============================================================
# blocks
# ============================================================

class Block3D(nn.Module):
    def __init__(self, dim, dim_out, groups=8):
        super().__init__()
        self.proj = nn.Conv3d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        x = self.norm(x)

        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift

        x = self.act(x)
        return x


class ResnetBlock3D(nn.Module):
    def __init__(self, dim, dim_out, *, time_emb_dim=None, groups=8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, dim_out * 2)
        ) if exists(time_emb_dim) else None

        self.block1 = Block3D(dim, dim_out, groups=groups)
        self.block2 = Block3D(dim_out, dim_out, groups=groups)
        self.res_conv = nn.Conv3d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb=None):
        scale_shift = None
        if exists(self.mlp) and exists(time_emb):
            time_emb = self.mlp(time_emb)
            time_emb = rearrange(time_emb, 'b c -> b c 1 1 1')
            scale_shift = time_emb.chunk(2, dim=1)

        h = self.block1(x, scale_shift=scale_shift)
        h = self.block2(h)
        return h + self.res_conv(x)


class LinearAttention3D(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32, num_mem_kv=4):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads

        self.norm = RMSNorm3D(dim)
        self.mem_kv = nn.Parameter(torch.randn(2, heads, dim_head, num_mem_kv))
        self.to_qkv = nn.Conv3d(dim, hidden_dim * 3, 1, bias=False)

        self.to_out = nn.Sequential(
            nn.Conv3d(hidden_dim, dim, 1),
            RMSNorm3D(dim)
        )

    def forward(self, x):
        b, c, d, h, w = x.shape
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(
            lambda t: rearrange(t, 'b (head c) d h w -> b head c (d h w)', head=self.heads),
            qkv
        )

        mk, mv = map(lambda t: repeat(t, 'head c n -> b head c n', b=b), self.mem_kv)
        k, v = map(partial(torch.cat, dim=-1), ((mk, k), (mv, v)))

        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)
        q = q * self.scale

        context = torch.einsum('b h d n, b h e n -> b h d e', k, v)
        out = torch.einsum('b h d e, b h d n -> b h e n', context, q)
        out = rearrange(out, 'b head c (d h w) -> b (head c) d h w', head=self.heads, d=d, h=h, w=w)
        return self.to_out(out)


class Attention3D(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32, num_mem_kv=4, flash=False):
        super().__init__()
        self.heads = heads
        hidden_dim = dim_head * heads

        self.norm = RMSNorm3D(dim)
        self.attend = Attend(flash=flash)

        self.mem_kv = nn.Parameter(torch.randn(2, heads, num_mem_kv, dim_head))
        self.to_qkv = nn.Conv3d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Conv3d(hidden_dim, dim, 1)

    def forward(self, x):
        b, c, d, h, w = x.shape
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(
            lambda t: rearrange(t, 'b (head c) d h w -> b head (d h w) c', head=self.heads),
            qkv
        )

        mk, mv = map(lambda t: repeat(t, 'head n d -> b head n d', b=b), self.mem_kv)
        k, v = map(partial(torch.cat, dim=-2), ((mk, k), (mv, v)))

        out = self.attend(q, k, v)
        out = rearrange(out, 'b head (d h w) c -> b (head c) d h w', head=self.heads, d=d, h=h, w=w)
        return self.to_out(out)

# ============================================================
# 3D UNet
# ============================================================

class Unet3D(nn.Module):
    def __init__(
        self,
        dim,
        init_dim=None,
        out_dim=None,
        dim_mults=(1, 2, 4, 8),
        channels=1,
        cond_channels=3,
        self_condition=False,
        resnet_block_groups=8,
        learned_variance=False,
        learned_sinusoidal_cond=False,
        random_fourier_features=False,
        attn_dim_head=32,
        attn_heads=4,
        full_attn=(False, False, False, True),
        flash_attn=False
    ):
        super().__init__()

        self.channels = channels
        self.cond_channels = cond_channels
        self.self_condition = self_condition

        init_dim = default(init_dim, dim)
        self.init_conv = nn.Conv3d(cond_channels, init_dim, 7, padding=3)

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))
        block_klass = partial(ResnetBlock3D, groups=resnet_block_groups)

        self.random_or_learned_sinusoidal_cond = learned_sinusoidal_cond or random_fourier_features

        num_stages = len(dim_mults)
        full_attn = cast_tuple(full_attn, num_stages)
        attn_heads = cast_tuple(attn_heads, num_stages)
        attn_dim_head = cast_tuple(attn_dim_head, num_stages)

        assert len(full_attn) == len(dim_mults)
        FullAttention = partial(Attention3D, flash=flash_attn)

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)

        for ind, ((dim_in, dim_out), layer_full_attn, layer_attn_heads, layer_attn_dim_head) in enumerate(
            zip(in_out, full_attn, attn_heads, attn_dim_head)
        ):
            is_last = ind >= (num_resolutions - 1)
            attn_klass = FullAttention if layer_full_attn else LinearAttention3D

            self.downs.append(nn.ModuleList([
                block_klass(dim_in, dim_in),
                block_klass(dim_in, dim_in),
                attn_klass(dim_in, dim_head=layer_attn_dim_head, heads=layer_attn_heads),
                Downsample3D(dim_in, dim_out) if not is_last else nn.Conv3d(dim_in, dim_out, 3, padding=1)
            ]))

        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim)
        self.mid_attn = FullAttention(mid_dim, heads=attn_heads[-1], dim_head=attn_dim_head[-1])
        self.mid_block2 = block_klass(mid_dim, mid_dim)

        for ind, ((dim_in, dim_out), layer_full_attn, layer_attn_heads, layer_attn_dim_head) in enumerate(
            zip(*map(reversed, (in_out, full_attn, attn_heads, attn_dim_head)))
        ):
            is_last = ind == (len(in_out) - 1)
            attn_klass = FullAttention if layer_full_attn else LinearAttention3D

            self.ups.append(nn.ModuleList([
                block_klass(dim_out + dim_in, dim_out),
                block_klass(dim_out + dim_in, dim_out),
                attn_klass(dim_out, dim_head=layer_attn_dim_head, heads=layer_attn_heads),
                Upsample3D(dim_out, dim_in) if not is_last else nn.Conv3d(dim_out, dim_in, 3, padding=1)
            ]))

        default_out_dim = channels * (1 if not learned_variance else 2)
        self.out_dim = default(out_dim, default_out_dim)

        self.final_res_block = block_klass(dim * 2, dim)
        self.final_conv = nn.Conv3d(dim, self.out_dim, 1)

    @property
    def downsample_factor(self):
        return 2 ** (len(self.downs) - 1)

    def forward(self, x, x_self_cond=None):
        assert all([
            divisible_by(d, self.downsample_factor) for d in x.shape[-3:]
        ]), f'your input dimensions {x.shape[-3:]} need to be divisible by {self.downsample_factor}'

        x = self.init_conv(x)
        r = x.clone()
        h = []

        for block1, block2, attn, downsample in self.downs:
            x = block1(x)
            h.append(x)
            x = block2(x)
            x = attn(x) + x
            h.append(x)
            x = downsample(x)

        x = self.mid_block1(x)
        x = self.mid_attn(x) + x
        x = self.mid_block2(x)

        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x)

            x = torch.cat((x, h.pop()), dim=1)
            x = block2(x)
            x = attn(x) + x
            x = upsample(x)

        x = torch.cat((x, r), dim=1)
        x = self.final_res_block(x)
        return self.final_conv(x)

# ============================================================
# GaussianDiffusion (3D supervised denoising wrapper)
# ============================================================

class GaussianDiffusion3D(nn.Module):
    def __init__(self, model, *, image_size, auto_normalize=True):
        super().__init__()
        assert not (type(self) == GaussianDiffusion3D and model.channels != model.out_dim)
        assert not model.random_or_learned_sinusoidal_cond

        self.model = model
        self.channels = self.model.channels
        self.self_condition = self.model.self_condition
        self.image_size = image_size  # tuple/list: (D, H, W)

        self.normalize = normalize_to_neg_one_to_one if auto_normalize else identity
        self.unnormalize = unnormalize_to_zero_to_one if auto_normalize else identity

    def p_losses(self, x_start, cond):
        model_out = self.model(cond)
        target = x_start
        loss = F.mse_loss(model_out, target, reduction='none')
        loss = reduce(loss, 'b ... -> b', 'mean')
        return loss.mean()

    def forward(self, img, cond, residual=False, residual_rescale=5, *args, **kwargs):
        b, c, d, h, w = img.shape
        img_d, img_h, img_w = self.image_size
        assert (d, h, w) == (img_d, img_h, img_w), f'input must be {(img_d, img_h, img_w)}, but got {(d, h, w)}'

        img = self.normalize(img)
        cond = self.normalize(cond)

        if residual:
            return self.p_losses(
                residual_rescale * (img - cond[:, 0:self.channels, :, :, :]),
                cond
            )
        return self.p_losses(img, cond)

    @torch.inference_mode()
    def sample(self, cond):
        cond = self.normalize(cond)
        return self.unnormalize(self.model(cond))

# ============================================================
# Dataset
# 假设每个 raw 文件里是一整个 3D volume，shape = [C, D, H, W]
# 默认前 channels 个通道为 target，后 cond_channels 个通道为 condition
# ============================================================

class HL3DDataset(Dataset):
    def __init__(
        self,
        folder,
        image_size,
        original_volume_size,
        channels=2,
        exts=('raw',),
        position_encoding=False,
        random_flip=True,
        random_rotate_90=False,
        preload=False,
        dtype='float'
    ):
        super().__init__()
        self.folder = folder
        self.image_size = image_size              # (crop_d, crop_h, crop_w)
        self.original_volume_size = original_volume_size  # (D, H, W)
        self.channels = channels
        self.position_encoding = position_encoding
        self.random_flip = random_flip
        self.random_rotate_90 = random_rotate_90
        self.preload = preload
        self.dtype = dtype

        self.paths = [p for ext in exts for p in sorted(Path(folder).glob(f'**/*.{ext}'))]
        if len(self.paths) == 0:
            raise ValueError(f'No files found in {folder} with extensions {exts}')

        self.cached = None
        if preload:
            self.cached = [self._read_raw(p) for p in self.paths]

    def _read_raw(self, path):
        d, h, w = self.original_volume_size
        arr = xc.rawread(str(path), [self.channels, d, h, w], self.dtype)
        arr = torch.tensor(arr, dtype=torch.float32)
        return arr

    def _read_raw(self, path):
        file_size = os.path.getsize(path)
        h, w = 512, 512
        d = file_size // (4 * self.channels * h * w)
        arr = xc.rawread(str(path), [self.channels, d, h, w], self.dtype)
        return torch.tensor(arr, dtype=torch.float32)
    def _maybe_add_position_encoding(self, img):
        if not self.position_encoding:
            return img

        d, h, w = img.shape[-3:]
        zz = torch.linspace(0, 1, d)
        yy = torch.linspace(0, 1, h)
        xx = torch.linspace(0, 1, w)
        z, y, x = torch.meshgrid(zz, yy, xx, indexing='ij')
        pos = torch.stack([z, y, x], dim=0)
        return torch.cat((img, pos), dim=0)

    def _random_crop_3d(self, img):
        _, d, h, w = img.shape
        crop_d, crop_h, crop_w = self.image_size
        if crop_d > d or crop_h > h or crop_w > w:
            raise ValueError(f'Crop size {self.image_size} is larger than input volume {(d, h, w)}')

        sd = randint(0, d - crop_d) if d > crop_d else 0
        sh = randint(0, h - crop_h) if h > crop_h else 0
        sw = randint(0, w - crop_w) if w > crop_w else 0
        return img[:, sd:sd+crop_d, sh:sh+crop_h, sw:sw+crop_w]

# import torch.nn.functional as F

    def _pad_if_needed_3d(self, img):
        # img: [C, D, H, W]
        c, d, h, w = img.shape
        target_d, target_h, target_w = self.image_size

        pad_d = max(0, target_d - d)
        pad_h = max(0, target_h - h)
        pad_w = max(0, target_w - w)

        if pad_d == 0 and pad_h == 0 and pad_w == 0:
            return img

        # F.pad for 4D tensor [C,D,H,W]:
        # pad order is (W_left, W_right, H_left, H_right, D_left, D_right)
        img = F.pad(
            img,
            (
                0, pad_w,
                0, pad_h,
                0, pad_d
            ),
            mode='constant',
            value=0
        )
        return img
    def _augment(self, img):
        if self.random_flip:
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[1])  # flip D
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[2])  # flip H
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[3])  # flip W

        if self.random_rotate_90:
            k = randint(0, 3)
            img = torch.rot90(img, k=k, dims=[2, 3])  # rotate in H-W plane

        return img

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        img = self.cached[index] if self.preload else self._read_raw(self.paths[index])
        img = self._pad_if_needed_3d(img)
        # img = self._random_crop_3d(img)
        img = self._maybe_add_position_encoding(img)
        img = self._random_crop_3d(img)
        img = self._augment(img)
        return img


class HL3DTestDataset(Dataset):
    def __init__(
        self,
        folder,
        original_volume_size,
        channels=2,
        exts=('raw',),
        position_encoding=False,
        dtype='float'
    ):
        super().__init__()
        self.folder = folder
        self.original_volume_size = original_volume_size
        self.channels = channels
        self.position_encoding = position_encoding
        self.dtype = dtype
        self.paths = [p for ext in exts for p in sorted(Path(folder).glob(f'**/*.{ext}'))]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        d, h, w = self.original_volume_size
        path = self.paths[index]
        img = xc.rawread(str(path), [self.channels, d, h, w], self.dtype)
        img = torch.tensor(img, dtype=torch.float32)

        if self.position_encoding:
            zz = torch.linspace(0, 1, d)
            yy = torch.linspace(0, 1, h)
            xx = torch.linspace(0, 1, w)
            z, y, x = torch.meshgrid(zz, yy, xx, indexing='ij')
            pos = torch.stack([z, y, x], dim=0)
            img = torch.cat((img, pos), dim=0)

        return img

# ============================================================
# Trainer 3D
# ============================================================

class Trainer3D(object):
    def __init__(
        self,
        diffusion_model,
        folder,
        *,
        train_batch_size=2,
        gradient_accumulate_every=4,
        train_lr=1e-4,
        train_num_steps=100000,
        ema_update_every=10,
        ema_decay=0.995,
        adam_betas=(0.9, 0.99),
        save_and_sample_every=1000,
        num_samples=4,
        results_folder='./results_3d',
        amp=False,
        mixed_precision_type='fp16',
        split_batches=True,
        max_grad_norm=1.,
        save_best_and_latest_only=False,
        original_volume_size=(64, 512, 512),
        residual=False,
        residual_rescale=5,
        position_encoding=False,
        dataset_channels=2,
        random_rotate_90=False,
        preload=False,
        num_workers=None
    ):
        super().__init__()
        self.folder = folder

        self.accelerator = Accelerator(
            split_batches=split_batches,
            mixed_precision=mixed_precision_type if amp else 'no'
        )

        self.model = diffusion_model
        self.channels = diffusion_model.channels
        self.cond_channels = diffusion_model.model.cond_channels

        assert has_int_squareroot(num_samples), 'number of samples must have an integer square root'
        self.num_samples = num_samples
        self.save_and_sample_every = save_and_sample_every
        self.batch_size = train_batch_size
        self.gradient_accumulate_every = gradient_accumulate_every
        self.train_num_steps = train_num_steps
        self.image_size = diffusion_model.image_size
        self.loss_record = torch.zeros(self.train_num_steps)
        self.max_grad_norm = max_grad_norm
        self.original_volume_size = original_volume_size
        self.dataset_channels = dataset_channels
        self.random_rotate_90 = random_rotate_90
        self.preload = preload
        self.num_workers = cpu_count()//8 if num_workers is None else num_workers

        self.opt = Adam(diffusion_model.parameters(), lr=train_lr, betas=adam_betas)

        if self.accelerator.is_main_process:
            self.ema = EMA(diffusion_model, beta=ema_decay, update_every=ema_update_every)
            self.ema.to(self.device)

        self.results_folder = Path(results_folder)
        self.results_folder.mkdir(exist_ok=True)

        self.step = 0
        self.model, self.opt = self.accelerator.prepare(self.model, self.opt)

        self.calculate_fid = False
        if save_best_and_latest_only:
            self.best_fid = 1e10
        self.save_best_and_latest_only = save_best_and_latest_only
        self.residual = residual
        self.residual_rescale = residual_rescale
        self.position_encoding = position_encoding

    @property
    def device(self):
        return self.accelerator.device

    def save(self, milestone):
        if not self.accelerator.is_local_main_process:
            return

        data = {
            'step': self.step,
            'model': self.accelerator.get_state_dict(self.model),
            'opt': self.opt.state_dict(),
            'ema': self.ema.state_dict(),
            'scaler': self.accelerator.scaler.state_dict() if exists(self.accelerator.scaler) else None,
            'version': __version__,
            'loss record': self.loss_record,
        }
        torch.save(data, str(self.results_folder / f'model-{milestone}.pt'))

    def load(self, milestone):
        accelerator = self.accelerator
        device = accelerator.device

        data = torch.load(str(self.results_folder / f'model-{milestone}.pt'), map_location=device)
        model = self.accelerator.unwrap_model(self.model)
        model.load_state_dict(data['model'])
        self.loss_record = data['loss record']
        self.step = data['step']
        self.opt.load_state_dict(data['opt'])

        if 'version' in data:
            print(f"loading from version {data['version']}")

        if exists(self.accelerator.scaler) and exists(data['scaler']):
            self.accelerator.scaler.load_state_dict(data['scaler'])

    def save_volume_slices_for_debug(self, volume, save_path_prefix, slice_axis=2):
        """
        volume: [B, C, D, H, W]
        只保存中间层，便于快速检查。
        """
        if volume.ndim != 5:
            return

        vol = volume[0:1, 0:1]
        if slice_axis == 0:
            idx = vol.shape[2] // 2
            img2d = vol[:, :, idx, :, :]
        elif slice_axis == 1:
            idx = vol.shape[3] // 2
            img2d = vol[:, :, :, idx, :]
        else:
            idx = vol.shape[4] // 2
            img2d = vol[:, :, :, :, idx]

        utils.save_image(img2d, save_path_prefix)

    def train(self):
        self.ds = HL3DDataset(
            folder=self.folder,
            image_size=self.image_size,
            original_volume_size=self.original_volume_size,
            channels=self.dataset_channels,
            position_encoding=self.position_encoding,
            random_flip=True,
            random_rotate_90=self.random_rotate_90,
            preload=self.preload,
        )

        dl = DataLoader(
            self.ds,
            batch_size=self.batch_size,
            shuffle=True,
            pin_memory=True,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )

        dl = self.accelerator.prepare(dl)
        self.dl = cycle(dl)

        accelerator = self.accelerator
        device = accelerator.device

        with tqdm(initial=self.step, total=self.train_num_steps, disable=not accelerator.is_main_process) as pbar:
            while self.step < self.train_num_steps:
                total_loss = 0.

                for _ in range(self.gradient_accumulate_every):
                    img = next(self.dl).to(device)  # [B, total_C, D, H, W]
                    data = img[:, 0:self.channels, :, :, :].detach()
                    cond = img[:, self.channels:self.channels + self.cond_channels, :, :, :].detach()

                    with self.accelerator.autocast():
                        loss = self.model(data, cond, self.residual, self.residual_rescale)
                        loss = loss / self.gradient_accumulate_every
                        total_loss += loss.item()

                    self.accelerator.backward(loss)

                self.loss_record[self.step] = total_loss
                pbar.set_description(f'loss: {total_loss:.4f}')

                accelerator.wait_for_everyone()
                accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                self.opt.step()
                self.opt.zero_grad()
                accelerator.wait_for_everyone()

                self.step += 1

                if accelerator.is_main_process:
                    self.ema.update()

                    if self.step != 0 and divisible_by(self.step, self.save_and_sample_every):
                        milestone = self.step // self.save_and_sample_every
                        self.ema.ema_model.eval()

                        if cond.shape[0] >= self.num_samples:
                            with torch.inference_mode():
                                sample_volumes = self.ema.ema_model.sample(cond[0:self.num_samples, :, :, :, :])

                            if self.residual:
                                pred = ((sample_volumes - 0.5) / self.residual_rescale) + cond[0:self.num_samples, 0:self.channels, :, :, :]
                            else:
                                pred = sample_volumes

                            self.save_volume_slices_for_debug(pred, str(self.results_folder / f'sample-{milestone}.png'))
                            self.save_volume_slices_for_debug(data[0:self.num_samples], str(self.results_folder / f'HR-{milestone}.png'))
                            self.save_volume_slices_for_debug(cond[0:self.num_samples, 0:1], str(self.results_folder / f'LR-{milestone}.png'))

                        self.save(milestone)

                pbar.update(1)

        accelerator.print('training complete')

