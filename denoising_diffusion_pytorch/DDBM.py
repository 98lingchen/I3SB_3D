import math
import copy
from pathlib import Path
from random import random
from random import randint
import scipy.stats as st

from functools import partial
from collections import namedtuple
from multiprocessing import cpu_count
import gecatsim as xc

import torch
from torch import nn, einsum
from torch.cuda.amp import autocast
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from torch.optim import Adam

from torchvision import transforms as T, utils

from einops import rearrange, reduce, repeat
from einops.layers.torch import Rearrange

from PIL import Image
from tqdm.auto import tqdm
from ema_pytorch import EMA

from accelerate import Accelerator

from denoising_diffusion_pytorch.attend import Attend
from denoising_diffusion_pytorch.fid_evaluation import FIDEvaluation

from denoising_diffusion_pytorch.version import __version__
import numpy as np

def append_zero(x):
    return torch.cat([x, x.new_zeros([1])])

def get_sigmas_karras(n, sigma_min, sigma_max, rho=7.0, device="cpu"):
    """Constructs the noise schedule of Karras et al. (2022)."""
    ramp = torch.linspace(0, 1, n)
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
    return append_zero(sigmas).to(device)

# constants
def append_dims(x, target_dims):
    """Appends dimensions to the end of a tensor until it has target_dims dimensions."""
    dims_to_append = target_dims - x.ndim
    if dims_to_append < 0:
        raise ValueError(
            f"input has {x.ndim} dims but target_dims is {target_dims}, which is less"
        )
    return x[(...,) + (None,) * dims_to_append]

def mean_flat(tensor):
    """
    Take the mean over all non-batch dimensions.
    """
    return tensor.mean(dim=list(range(1, len(tensor.shape))))

ModelPrediction =  namedtuple('ModelPrediction', ['pred_noise', 'pred_x_start'])

# helpers functions

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d

def cast_tuple(t, length = 1):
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

def convert_image_to_fn(img_type, image):
    if image.mode != img_type:
        return image.convert(img_type)
    return image

# normalization functions



# small helper modules

def Upsample(dim, dim_out = None):
    return nn.Sequential(
        nn.Upsample(scale_factor = 2, mode = 'nearest'),
        nn.Conv2d(dim, default(dim_out, dim), 3, padding = 1)
    )

def Downsample(dim, dim_out = None):
    return nn.Sequential(
        Rearrange('b c (h p1) (w p2) -> b (c p1 p2) h w', p1 = 2, p2 = 2),
        nn.Conv2d(dim * 4, default(dim_out, dim), 1)
    )

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, x):
        return F.normalize(x, dim = 1) * self.g * (x.shape[1] ** 0.5)

# sinusoidal positional embeds

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim, theta = 10000):
        super().__init__()
        self.dim = dim
        self.theta = theta

    def forward(self, x):
        """
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(self.theta) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb
        """
        device = x.device
        half = self.dim // 2
        freqs = torch.exp(
        -math.log(self.theta) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=device)
        args = x[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

class RandomOrLearnedSinusoidalPosEmb(nn.Module):
    """ following @crowsonkb 's lead with random (learned optional) sinusoidal pos emb """
    """ https://github.com/crowsonkb/v-diffusion-jax/blob/master/diffusion/models/danbooru_128.py#L8 """

    def __init__(self, dim, is_random = False):
        super().__init__()
        assert divisible_by(dim, 2)
        half_dim = dim // 2
        self.weights = nn.Parameter(torch.randn(half_dim), requires_grad = not is_random)

    def forward(self, x):
        x = rearrange(x, 'b -> b 1')
        freqs = x * rearrange(self.weights, 'd -> 1 d') * 2 * math.pi
        fouriered = torch.cat((freqs.sin(), freqs.cos()), dim = -1)
        fouriered = torch.cat((x, fouriered), dim = -1)
        return fouriered

# building block modules

class Block(nn.Module):
    def __init__(self, dim, dim_out, groups = 8):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim_out, 3, padding = 1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift = None):
        x = self.proj(x)
        x = self.norm(x)

        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift

        x = self.act(x)
        return x

class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, *, time_emb_dim = None, groups = 8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, dim_out * 2)
        ) if exists(time_emb_dim) else None

        self.block1 = Block(dim, dim_out, groups = groups)
        self.block2 = Block(dim_out, dim_out, groups = groups)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb = None):

        scale_shift = None
        if exists(self.mlp) and exists(time_emb):
            time_emb = self.mlp(time_emb)
            time_emb = rearrange(time_emb, 'b c -> b c 1 1')
            scale_shift = time_emb.chunk(2, dim = 1)

        h = self.block1(x, scale_shift = scale_shift)

        h = self.block2(h)

        return h + self.res_conv(x)

class LinearAttention(nn.Module):
    def __init__(
        self,
        dim,
        heads = 4,
        dim_head = 32,
        num_mem_kv = 4
    ):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads

        self.norm = RMSNorm(dim)

        self.mem_kv = nn.Parameter(torch.randn(2, heads, dim_head, num_mem_kv))
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias = False)

        self.to_out = nn.Sequential(
            nn.Conv2d(hidden_dim, dim, 1),
            RMSNorm(dim)
        )

    def forward(self, x):
        b, c, h, w = x.shape

        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim = 1)
        q, k, v = map(lambda t: rearrange(t, 'b (h c) x y -> b h c (x y)', h = self.heads), qkv)

        mk, mv = map(lambda t: repeat(t, 'h c n -> b h c n', b = b), self.mem_kv)
        k, v = map(partial(torch.cat, dim = -1), ((mk, k), (mv, v)))

        q = q.softmax(dim = -2)
        k = k.softmax(dim = -1)

        q = q * self.scale

        context = torch.einsum('b h d n, b h e n -> b h d e', k, v)

        out = torch.einsum('b h d e, b h d n -> b h e n', context, q)
        out = rearrange(out, 'b h c (x y) -> b (h c) x y', h = self.heads, x = h, y = w)
        return self.to_out(out)

class Attention(nn.Module):
    def __init__(
        self,
        dim,
        heads = 4,
        dim_head = 32,
        num_mem_kv = 4,
        flash = False
    ):
        super().__init__()
        self.heads = heads
        hidden_dim = dim_head * heads

        self.norm = RMSNorm(dim)
        self.attend = Attend(flash = flash)

        self.mem_kv = nn.Parameter(torch.randn(2, heads, num_mem_kv, dim_head))
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias = False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape

        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim = 1)
        q, k, v = map(lambda t: rearrange(t, 'b (h c) x y -> b h (x y) c', h = self.heads), qkv)

        mk, mv = map(lambda t: repeat(t, 'h n d -> b h n d', b = b), self.mem_kv)
        k, v = map(partial(torch.cat, dim = -2), ((mk, k), (mv, v)))

        out = self.attend(q, k, v)

        out = rearrange(out, 'b h (x y) d -> b (h d) x y', x = h, y = w)
        return self.to_out(out)

# model
class Distinguish_Unet(nn.Module):
    def __init__(
        self,
        dim,
        cond_dim,
        init_dim = None,
        out_dim = None,
        dim_mults = (1, 2, 4, 8),
        channels = 3,
        cond_channels = 1,
        self_condition = False,
        resnet_block_groups = 8,
        learned_variance = False,
        learned_sinusoidal_cond = False,
        random_fourier_features = False,
        learned_sinusoidal_dim = 16,
        sinusoidal_pos_emb_theta = 10000,
        attn_dim_head = 32,
        attn_heads = 4,
        full_attn = (False, False, False, True),
        flash_attn = False
    ):
        super().__init__()

        # determine dimensions

        self.channels = channels
        self.cond_channels = cond_channels
        self.self_condition = self_condition
        input_channels = channels * (2 if self_condition else 1)

        init_dim = default(init_dim, dim)
        self.init_conv = nn.Conv2d(input_channels, init_dim-cond_dim, 7, padding = 3)
        self.init_cond_conv = nn.Conv2d(cond_channels, cond_dim, 7, padding=3)

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        block_klass = partial(ResnetBlock, groups = resnet_block_groups)

        # time embeddings

        time_dim = dim * 4

        self.random_or_learned_sinusoidal_cond = learned_sinusoidal_cond or random_fourier_features

        if self.random_or_learned_sinusoidal_cond:
            sinu_pos_emb = RandomOrLearnedSinusoidalPosEmb(learned_sinusoidal_dim, random_fourier_features)
            fourier_dim = learned_sinusoidal_dim + 1
        else:
            sinu_pos_emb = SinusoidalPosEmb(dim, theta = sinusoidal_pos_emb_theta)
            fourier_dim = dim

        self.time_mlp = nn.Sequential(
            sinu_pos_emb,
            nn.Linear(fourier_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )

        # attention

        num_stages = len(dim_mults)
        full_attn  = cast_tuple(full_attn, num_stages)
        attn_heads = cast_tuple(attn_heads, num_stages)
        attn_dim_head = cast_tuple(attn_dim_head, num_stages)

        assert len(full_attn) == len(dim_mults)

        FullAttention = partial(Attention, flash = flash_attn)

        # layers

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)

        for ind, ((dim_in, dim_out), layer_full_attn, layer_attn_heads, layer_attn_dim_head) in enumerate(zip(in_out, full_attn, attn_heads, attn_dim_head)):
            is_last = ind >= (num_resolutions - 1)

            attn_klass = FullAttention if layer_full_attn else LinearAttention

            self.downs.append(nn.ModuleList([
                block_klass(dim_in, dim_in, time_emb_dim = time_dim),
                block_klass(dim_in, dim_in, time_emb_dim = time_dim),
                attn_klass(dim_in, dim_head = layer_attn_dim_head, heads = layer_attn_heads),
                Downsample(dim_in, dim_out) if not is_last else nn.Conv2d(dim_in, dim_out, 3, padding = 1)
            ]))

        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim = time_dim)
        self.mid_attn = FullAttention(mid_dim, heads = attn_heads[-1], dim_head = attn_dim_head[-1])
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim = time_dim)

        for ind, ((dim_in, dim_out), layer_full_attn, layer_attn_heads, layer_attn_dim_head) in enumerate(zip(*map(reversed, (in_out, full_attn, attn_heads, attn_dim_head)))):
            is_last = ind == (len(in_out) - 1)

            attn_klass = FullAttention if layer_full_attn else LinearAttention

            self.ups.append(nn.ModuleList([
                block_klass(dim_out + dim_in, dim_out, time_emb_dim = time_dim),
                block_klass(dim_out + dim_in, dim_out, time_emb_dim = time_dim),
                attn_klass(dim_out, dim_head = layer_attn_dim_head, heads = layer_attn_heads),
                Upsample(dim_out, dim_in) if not is_last else  nn.Conv2d(dim_out, dim_in, 3, padding = 1)
            ]))

        default_out_dim = channels * (1 if not learned_variance else 2)
        self.out_dim = default(out_dim, default_out_dim)

        self.final_res_block = block_klass(dim * 2, dim, time_emb_dim = time_dim)
        self.final_conv = nn.Conv2d(dim, self.out_dim, 1)

    @property
    def downsample_factor(self):
        return 2 ** (len(self.downs) - 1)

    def forward(self, x, cond, time, x_self_cond = None):
        
        assert all([divisible_by(d, self.downsample_factor) for d in x.shape[-2:]]), f'your input dimensions {x.shape[-2:]} need to be divisible by {self.downsample_factor}, given the unet'

        if self.self_condition:
            x_self_cond = default(x_self_cond, lambda: torch.zeros_like(x))
            x = torch.cat((x_self_cond, x), dim = 1)
        
        #x = torch.cat((x, cond), dim=1)
        x = self.init_conv(x)
        cond = self.init_cond_conv(cond)
        x = torch.cat((x, cond), dim=1)

        r = x.clone()
        t = self.time_mlp(time)

        h = []
        
        for block1, block2, attn, downsample in self.downs:
            x = block1(x, t)
            h.append(x)
            x = block2(x, t)
            x = attn(x) + x
            h.append(x)

            x = downsample(x)
        x = self.mid_block1(x, t)
        x = self.mid_attn(x) + x
        x = self.mid_block2(x, t)

        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim = 1)
            x = block1(x, t)

            x = torch.cat((x, h.pop()), dim = 1)
            x = block2(x, t)
            x = attn(x) + x

            x = upsample(x)

        x = torch.cat((x, r), dim = 1)

        x = self.final_res_block(x, t)
        
        return self.final_conv(x)



class Unet(nn.Module):
    def __init__(
        self,
        dim,
        init_dim = None,
        out_dim = None,
        dim_mults = (1, 2, 4, 8),
        channels = 3,
        cond_channels = 1,
        self_condition = False,
        resnet_block_groups = 8,
        learned_variance = False,
        learned_sinusoidal_cond = False,
        random_fourier_features = False,
        learned_sinusoidal_dim = 16,
        sinusoidal_pos_emb_theta = 10000,
        attn_dim_head = 32,
        attn_heads = 4,
        full_attn = (False, False, False, True),
        flash_attn = False
    ):
        super().__init__()

        # determine dimensions

        self.channels = channels
        self.cond_channels = cond_channels
        self.self_condition = self_condition
        input_channels = channels * (2 if self_condition else 1)

        init_dim = default(init_dim, dim)
        self.init_conv = nn.Conv2d(input_channels+cond_channels, init_dim, 7, padding = 3)

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        block_klass = partial(ResnetBlock, groups = resnet_block_groups)

        # time embeddings

        time_dim = dim * 4

        self.random_or_learned_sinusoidal_cond = learned_sinusoidal_cond or random_fourier_features

        if self.random_or_learned_sinusoidal_cond:
            sinu_pos_emb = RandomOrLearnedSinusoidalPosEmb(learned_sinusoidal_dim, random_fourier_features)
            fourier_dim = learned_sinusoidal_dim + 1
        else:
            sinu_pos_emb = SinusoidalPosEmb(dim, theta = sinusoidal_pos_emb_theta)
            fourier_dim = dim

        self.time_mlp = nn.Sequential(
            sinu_pos_emb,
            nn.Linear(fourier_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )

        # attention

        num_stages = len(dim_mults)
        full_attn  = cast_tuple(full_attn, num_stages)
        attn_heads = cast_tuple(attn_heads, num_stages)
        attn_dim_head = cast_tuple(attn_dim_head, num_stages)

        assert len(full_attn) == len(dim_mults)

        FullAttention = partial(Attention, flash = flash_attn)

        # layers

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)

        for ind, ((dim_in, dim_out), layer_full_attn, layer_attn_heads, layer_attn_dim_head) in enumerate(zip(in_out, full_attn, attn_heads, attn_dim_head)):
            is_last = ind >= (num_resolutions - 1)

            attn_klass = FullAttention if layer_full_attn else LinearAttention

            self.downs.append(nn.ModuleList([
                block_klass(dim_in, dim_in, time_emb_dim = time_dim),
                block_klass(dim_in, dim_in, time_emb_dim = time_dim),
                attn_klass(dim_in, dim_head = layer_attn_dim_head, heads = layer_attn_heads),
                Downsample(dim_in, dim_out) if not is_last else nn.Conv2d(dim_in, dim_out, 3, padding = 1)
            ]))

        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim = time_dim)
        self.mid_attn = FullAttention(mid_dim, heads = attn_heads[-1], dim_head = attn_dim_head[-1])
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim = time_dim)

        for ind, ((dim_in, dim_out), layer_full_attn, layer_attn_heads, layer_attn_dim_head) in enumerate(zip(*map(reversed, (in_out, full_attn, attn_heads, attn_dim_head)))):
            is_last = ind == (len(in_out) - 1)

            attn_klass = FullAttention if layer_full_attn else LinearAttention

            self.ups.append(nn.ModuleList([
                block_klass(dim_out + dim_in, dim_out, time_emb_dim = time_dim),
                block_klass(dim_out + dim_in, dim_out, time_emb_dim = time_dim),
                attn_klass(dim_out, dim_head = layer_attn_dim_head, heads = layer_attn_heads),
                Upsample(dim_out, dim_in) if not is_last else  nn.Conv2d(dim_out, dim_in, 3, padding = 1)
            ]))

        default_out_dim = channels * (1 if not learned_variance else 2)
        self.out_dim = default(out_dim, default_out_dim)

        self.final_res_block = block_klass(dim * 2, dim, time_emb_dim = time_dim)
        self.final_conv = nn.Conv2d(dim, self.out_dim, 1)

    @property
    def downsample_factor(self):
        return 2 ** (len(self.downs) - 1)

    def forward(self, x, cond, time, x_self_cond = None):
        
        assert all([divisible_by(d, self.downsample_factor) for d in x.shape[-2:]]), f'your input dimensions {x.shape[-2:]} need to be divisible by {self.downsample_factor}, given the unet'

        if self.self_condition:
            x_self_cond = default(x_self_cond, lambda: torch.zeros_like(x))
            x = torch.cat((x_self_cond, x), dim = 1)
        x = torch.cat((x, cond), dim=1)
        x = self.init_conv(x)
        r = x.clone()
        t = self.time_mlp(time)

        h = []
        
        for block1, block2, attn, downsample in self.downs:
            x = block1(x, t)
            h.append(x)
            x = block2(x, t)
            x = attn(x) + x
            h.append(x)

            x = downsample(x)
        x = self.mid_block1(x, t)
        x = self.mid_attn(x) + x
        x = self.mid_block2(x, t)

        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim = 1)
            x = block1(x, t)

            x = torch.cat((x, h.pop()), dim = 1)
            x = block2(x, t)
            x = attn(x) + x

            x = upsample(x)

        x = torch.cat((x, r), dim = 1)

        x = self.final_res_block(x, t)
        
        return self.final_conv(x)

# gaussian diffusion trainer class

def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))

def linear_beta_schedule(timesteps):
    """
    linear schedule, proposed in original ddpm paper
    """
    scale = 1000 / timesteps
    beta_start = scale * 0.0001
    beta_end = scale * 0.02
    return torch.linspace(beta_start, beta_end, timesteps, dtype = torch.float64)

def cosine_beta_schedule(timesteps, s = 0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps, dtype = torch.float64) / timesteps
    alphas_cumprod = torch.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)

def sigmoid_beta_schedule(timesteps, start = -3, end = 3, tau = 1, clamp_min = 1e-5):
    """
    sigmoid schedule
    proposed in https://arxiv.org/abs/2212.11972 - Figure 8
    better for images > 64x64, when used during training
    """
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps, dtype = torch.float64) / timesteps
    v_start = torch.tensor(start / tau).sigmoid()
    v_end = torch.tensor(end / tau).sigmoid()
    alphas_cumprod = (-((t * (end - start) + start) / tau).sigmoid() + v_end) / (v_end - v_start)
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)

def make_beta_schedule(n_timestep=1000, linear_start=1e-4, linear_end=2e-2):
    # return np.linspace(linear_start, linear_end, n_timestep)
    betas = (
        torch.linspace(linear_start ** 0.5, linear_end ** 0.5, n_timestep, dtype=torch.float32) ** 2
    )
    return betas.numpy()
def compute_gaussian_product_coef(sigma1, sigma2):
    """ Given p1 = N(x_t|x_0, sigma_1**2) and p2 = N(x_t|x_1, sigma_2**2)
        return p1 * p2 = N(x_t| coef1 * x0 + coef2 * x1, var) """

    denom = sigma1**2 + sigma2**2
    coef1 = sigma2**2 / denom
    coef2 = sigma1**2 / denom
    var = (sigma1**2 * sigma2**2) / denom
    return coef1, coef2, var
def unsqueeze_xdim(z, xdim):
    bc_dim = (...,) + (None,) * len(xdim)
    return z[bc_dim]
    
class GaussianDiffusion(nn.Module):
    def __init__(
        self,
        model,
        *,
        image_size,
        objective = 'pred_noise',
        auto_normalize = True,
        offset_noise_strength = 0.,  # https://www.crosslabs.org/blog/diffusion-with-offset-noise
        sigma_max = 0.4,
        sigma_min = 0.00004,
        sigma_data = 1.0,
        cov_xy = 0.93,
        dataset_mean = 0.15,
        dataset_mean_end = None,
        dataset_sigma = 0.16,
        dataset_sigma_end = None,
        rho=7
    ):
        super().__init__()
        assert not (type(self) == GaussianDiffusion and model.channels != model.out_dim)
        assert not model.random_or_learned_sinusoidal_cond
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.rho=rho
        self.model = model
        
        self.channels = self.model.channels
        self.self_condition = self.model.self_condition
        self.dataset_mean = dataset_mean
        self.dataset_sigma = dataset_sigma
        if dataset_mean_end == None:
            self.dataset_mean_end=self.dataset_mean
        else:
            self.dataset_mean_end=dataset_mean_end

        if dataset_sigma_end == None:
            self.dataset_sigma_end=self.dataset_sigma
        else:
            self.dataset_sigma_end=dataset_sigma_end
        
        self.image_size = image_size

        self.objective = objective

        self.sigma_data = sigma_data
        self.sigma_data_end=sigma_data
        self.c=1
        self.cov_xy=cov_xy

        assert objective in {'pred_noise', 'pred_x0', 'pred_v'}, 'objective must be either pred_noise (predict noise) or pred_x0 (predict image start) or pred_v (predict v [v-parameterization as defined in appendix D of progressive distillation paper, used in imagen-video successfully])'

        # helper function to register buffer from float64 to float32


        self.offset_noise_strength = offset_noise_strength

        # derive loss weight
        # snr - signal noise ratio


        # auto-normalization of data [0, 1] -> [-1, 1] - can turn off by setting it to be False

    def normalize_img(self, img):
        assert img.shape[1]==1
        return (img-self.dataset_mean)/self.dataset_sigma

    def normalize_cond(self, img):
        assert img.shape[1] == 3
        new_img = img.clone()
        new_img[:,0:self.channels,:,:] = (img[:,0:self.channels,:,:]-self.dataset_mean_end)/self.dataset_sigma_end
        return new_img

    def unnormalize(self, t):
        return t*self.dataset_sigma+self.dataset_mean
    
    @property
    def device(self):
        return self.betas.device

    def ddim_p_posterior(self, nprev, n, x_n, x_N, x0, ita):
        assert nprev < n
        std_n     = n   #sigma_(n+1)
        std_nprev = nprev  #sigma_(n)
        std_delta = (std_n**2 - std_nprev**2).sqrt() #alpha_n
        std_bar_nprev = (self.sigma_max*self.sigma_max-std_nprev*std_nprev).sqrt() #sigma_bar(n)
        std_bar_n = (self.sigma_max*self.sigma_max-std_n*std_n).sqrt() #sigma_bar(n+1)

        gn = std_nprev*std_delta/(((std_nprev**2)+(std_delta**2)).sqrt())
        gn = ita * gn
        
        gn_max = (((std_nprev**2)*(std_bar_nprev**2))/((std_nprev**2)+(std_bar_nprev**2))).sqrt()
        #gn = min(gn_max, gn)
        
        xt_prev = (std_bar_nprev**2)*x0/((std_bar_nprev**2)+(std_nprev**2))
        xt_prev = xt_prev + (std_nprev**2)*x_N/((std_bar_nprev**2)+(std_nprev**2))

        if gn<gn_max:
            k = (((std_nprev**2)*(std_bar_nprev**2))-((gn**2)*((std_nprev**2)+(std_bar_nprev**2)))).sqrt()/(std_n*std_bar_n)
            xt_prev = xt_prev + k * x_n

            xt_prev = xt_prev - k *(((std_bar_n**2)*x0/((std_bar_n**2)+(std_n**2)))+((std_n**2)*x_N/((std_bar_n**2)+(std_n**2))))
        else:
            gn = gn_max
        xt_prev = xt_prev + gn* torch.randn_like(xt_prev)     
        
        #mu_x0, mu_xn, var = compute_gaussian_product_coef(std_nprev, std_delta)
        #xt_prev2 = mu_x0 * x0 + mu_xn * x_n
          
        return xt_prev
    def p_posterior(self, nprev, n, x_n, x0):
        """ Sample p(x_{nprev} | x_n, x_0), i.e. eq 4"""

        assert nprev < n
        std_n     = self.std_fwd[n]
        std_nprev = self.std_fwd[nprev]
        std_delta = (std_n**2 - std_nprev**2).sqrt()

        mu_x0, mu_xn, var = compute_gaussian_product_coef(std_nprev, std_delta)

        xt_prev = mu_x0 * x0 + mu_xn * x_n
        #print(ot_ode)
        #if not ot_ode and nprev > 0:
        xt_prev = xt_prev + var.sqrt() * torch.randn_like(xt_prev)

        return xt_prev
    
    def to_d(self, x, sigma, denoised, x_T, w=1, stochastic=False):
        """Converts a denoiser output to a Karras ODE derivative."""
        sigma_max = self.sigma_max
        grad_pxtlx0 = (denoised - x) / append_dims(sigma**2, x.ndim)
        if (sigma==sigma_max) & (stochastic==False):
            print("error in to_d")
            return 0
        elif (sigma==sigma_max) & (stochastic==True):
            grad_pxTlxt =0
        else:
            grad_pxTlxt = (x_T - x) / (append_dims(torch.ones_like(sigma)*sigma_max**2, x.ndim) - append_dims(sigma**2, x.ndim))
        gt2 = 2*sigma
        d = - (0.5 if not stochastic else 1) * gt2 * (grad_pxtlx0 - w * grad_pxTlxt * (0 if stochastic else 1))
        if stochastic:
            return d, gt2
        else:
            return d
        
    def std_noise_t(self, t):
        std_t = t* torch.sqrt(1 - t**2 / self.sigma_max**2)
        return std_t
    
    @torch.inference_mode()
    def ddim_sample(self, cond, shape, sampling_timesteps, return_all_timesteps = False):
        batch, device = shape[0], cond.device
        
        sigmas = get_sigmas_karras(sampling_timesteps, self.sigma_min, self.sigma_max, self.rho, device=device)
        indices = range(len(sigmas) - 1)

        x = cond[:,0:self.channels,:,:]
        s_in = x.new_ones([x.shape[0]])
        x_T = cond[:,0:self.channels,:,:]
        #x_T = x

        #imgs = [img.detach()]
        imgs = []
        x_start = None
        nfe = 0

        for i in indices:
            if i<1:
            # 1 step euler
                sigma_hat = sigmas[i+1]           
                denoised = self.denoise(x, sigmas[i] * s_in, cond)
                #d_1, gt2 = self.to_d(x, sigmas[i] , denoised, x_T, w=1, stochastic=True)
                #dt = (sigma_hat - sigmas[i])
                #x = x + d_1 * dt+torch.randn_like(x)*self.std_noise_t(sigma_hat)
                x = self.q_sample(sigmas[i+1]*s_in, denoised, x_T)
                nfe += 1
                if return_all_timesteps:
                    imgs.append(x.detach().cpu())
                print("SDE step cnt={}".format(i))
                continue
            
            print("Heun step cnt={}".format(i))
        
            sigma_hat =  sigmas[i]
        
            # heun step
            denoised = self.denoise(x, sigma_hat * s_in, cond)
            d = self.to_d(x, sigma_hat, denoised, x_T)
        
            nfe += 1
            dt = sigmas[i + 1] - sigma_hat
            if sigmas[i + 1] == 0:
                x = x + d * dt
                #x = denoised 
                if return_all_timesteps:
                    imgs.append(x.detach().cpu())
            else:
                # Heun's method
                x_2 = x + d * dt
                denoised_2 = self.denoise(x_2, sigmas[i + 1] * s_in, cond)
               
                d_2 = self.to_d(x_2,  sigmas[i + 1], denoised_2, x_T)
            
                d_prime = (d + d_2) / 2

            # noise = th.zeros_like(x) if 'flow' in pred_mode or pred_mode == 'uncond' else generator.randn_like(x)
                x = x + d_prime * dt #+ noise * (sigmas[i + 1]**2 - sigma_hat**2).abs() ** 0.5
                nfe += 1
        ret = x if not return_all_timesteps else torch.flip(torch.stack(imgs, dim = 1), dims=(1,))

        ret = self.unnormalize(ret)
        return ret

    @torch.inference_mode()
    def ddbm_sample(self, cond, sampling_timesteps, churn_step_ratio=0.33,return_all_timesteps = False):
        device = cond.device
        cond = self.normalize_cond(cond)
        sigmas = get_sigmas_karras(sampling_timesteps, self.sigma_min, self.sigma_max, self.rho, device=device)
        indices = range(len(sigmas) - 1)

        x = cond[:,0:self.channels,:,:]
        s_in = x.new_ones([x.shape[0]])
        x_T = cond[:,0:self.channels,:,:]
        #x_T = x

        #imgs = [img.detach()]
        imgs = []
        nfe = 0
        print("churn_step_ratio={}".format(churn_step_ratio))
        for i in indices:
            if churn_step_ratio > 0:
            # 1 step euler
                sigma_hat = (sigmas[i+1] - sigmas[i]) * churn_step_ratio + sigmas[i]
                denoised =  self.denoise(x, sigmas[i] * s_in, cond)
                d_1, gt2 = self.to_d(x, sigmas[i] , denoised, x_T, w=1, stochastic=True)
                
                dt = (sigma_hat - sigmas[i]) 
                x = x + d_1 * dt + torch.randn_like(x) *((dt).abs() ** 0.5)*gt2.sqrt()

                nfe += 1
            
                if return_all_timesteps:
                    imgs.append(x.detach().cpu())

            else:
                sigma_hat =  sigmas[i]
        
            # heun step
            denoised = self.denoise(x, sigma_hat * s_in, cond)
            d = self.to_d(x, sigma_hat, denoised, x_T)
    
            nfe += 1

            dt = sigmas[i + 1] - sigma_hat
            if sigmas[i + 1] == 0:
            
                x = x + d * dt 
            
            else:
                # Heun's method
                x_2 = x + d * dt
                denoised_2 = self.denoise(x_2, sigmas[i + 1] * s_in, cond)
                d_2 = self.to_d(x_2,  sigmas[i + 1], denoised_2, x_T)
    
                d_prime = (d + d_2) / 2

            # noise = th.zeros_like(x) if 'flow' in pred_mode or pred_mode == 'uncond' else generator.randn_like(x)
                x = x + d_prime * dt #+ noise * (sigmas[i + 1]**2 - sigma_hat**2).abs() ** 0.5
                nfe += 1
        ret = x if not return_all_timesteps else torch.flip(torch.stack(imgs, dim = 1), dims=(1,))
        print("NFE={}".format(nfe))
        ret = self.unnormalize(ret)
        return ret

    @torch.inference_mode()
    def i3sb_sample(self, cond, image_size=128, batch_size = 16, return_all_timesteps = False,sampling_timesteps=100, ita=0):
        cond = self.normalize_cond(cond)
        device = cond.device
        
        sigmas = get_sigmas_karras(sampling_timesteps, self.sigma_min, self.sigma_max, self.rho, device=device)
        indices = range(len(sigmas) - 1)

        x = cond[:,0:self.channels,:,:]
        s_in = x.new_ones([x.shape[0]])
        x_T = cond[:,0:self.channels,:,:]
        #x_T = x

        #imgs = [img.detach()]
        imgs = []
        x_start = None
        nfe = 0

        for i in indices:
            denoised = self.denoise(x, sigmas[i] * s_in, cond)
            if sigmas[i + 1] == 0:
                x = denoised
                #x = denoised 
                if return_all_timesteps:
                    imgs.append(x.detach().cpu())
                continue
            elif i<1:
                x = self.q_sample(sigmas[i+1]*s_in, denoised, x_T)
                nfe += 1
                if return_all_timesteps:
                    imgs.append(x.detach().cpu())
                print("SDE step cnt={}".format(i))
                continue
            else:
                x = self.ddim_p_posterior(sigmas[i+1],sigmas[i],x,x_T,denoised,ita)
                nfe += 1
        ret = x if not return_all_timesteps else torch.flip(torch.stack(imgs, dim = 1), dims=(1,))

        ret = self.unnormalize(ret)
        return ret

    @torch.inference_mode()
    def mesb_sample(self, cond, SM, SM_T, measurement, kx, kT, sampling_timesteps=100, ita=1, CG_iteration=5, image_size=512, return_all_timesteps =False, last_step_consistency=True,mask=True):
        cond = self.normalize_cond(cond)
        device = cond.device
        
        sigmas = get_sigmas_karras(sampling_timesteps, self.sigma_min, self.sigma_max, self.rho, device=device)
        indices = range(len(sigmas) - 1)

        x = cond[:,0:self.channels,:,:]
        s_in = x.new_ones([x.shape[0]])
        x_T = cond[:,0:self.channels,:,:]
        #x_T = x

        #imgs = [img.detach()]
        imgs = []
        nfe = 0
        #ky = torch.exp(-measurement)
        ky = True
        
        ATmeasure = self.back_projection(SM_T, ky*mask*measurement, image_size)
        
        transform_kernel = [[0,-0.25,0],[-0.25,1,-0.25],[0,-0.25,0]]
        transform_kernel = torch.FloatTensor(transform_kernel).unsqueeze(0).unsqueeze(0).to(device)
        transform_weight = nn.Parameter(data=transform_kernel, requires_grad=False)
        
        for i in indices:
            denoised = self.denoise(x, sigmas[i] * s_in, cond)
            if (sigmas[i + 1] == 0)&(last_step_consistency==False):
                x = denoised
                if return_all_timesteps:
                    imgs.append(x.detach().cpu())
                continue
            
            denoised = self.unnormalize(denoised)
           
            def A(x, SM=SM, img_size=image_size, kx=kx):
                Ax=self.calc_projection(x, SM)
                
                ATAx=self.back_projection(SM_T,ky*mask*Ax,img_size)
                return kx*x+ATAx+kT*F.conv2d(x,transform_weight,padding=1)
            y = kx*denoised+ATmeasure+kT*F.conv2d(denoised,transform_weight,padding=1)
            denoised = self.CG(A,denoised,y,CG_iteration)

            denoised = self.normalize_img(denoised)

            if (sigmas[i + 1] == 0)&(last_step_consistency==True):
                print("last step consistency")
                x = denoised
                if return_all_timesteps:
                    imgs.append(x)
                continue 
            elif i<1:
                x = self.q_sample(sigmas[i+1]*s_in, denoised, x_T)
                nfe += 1
                if return_all_timesteps:
                    imgs.append(x.detach().cpu())
                #print("SDE step cnt={}".format(i))
                continue
            else:
                x = self.ddim_p_posterior(sigmas[i+1],sigmas[i],x,x_T,denoised,ita)
                nfe += 1
        ret = x if not return_all_timesteps else torch.flip(torch.stack(imgs, dim = 1), dims=(1,))

        ret = self.unnormalize(ret)
        return ret

    @torch.inference_mode()
    def mesb_v3_sample(self, cond, SM, SM_T, measurement, kx, kT, sampling_timesteps=100, ita=1, CG_iteration=5, image_size=512, return_all_timesteps =False, last_step_consistency=True,mask=True):
        cond = self.normalize_cond(cond)
        device = cond.device
        
        sigmas = get_sigmas_karras(sampling_timesteps, self.sigma_min, self.sigma_max, self.rho, device=device)
        
        indices = range(len(sigmas) - 1)

        x = cond[:,0:self.channels,:,:]
        s_in = x.new_ones([x.shape[0]])
        x_T = cond[:,0:self.channels,:,:]
        #x_T = x

        #imgs = [img.detach()]
        imgs = []
        nfe = 0
        #ky = torch.exp(-measurement)
        ky = True
        
        ATmeasure = self.back_projection(SM_T, ky*mask*measurement, image_size)
        
        transform_kernel = [[0,-0.25,0],[-0.25,1,-0.25],[0,-0.25,0]]
        transform_kernel = torch.FloatTensor(transform_kernel).unsqueeze(0).unsqueeze(0).to(device)
        transform_weight = nn.Parameter(data=transform_kernel, requires_grad=False)
        
        for i in indices:
            denoised = self.denoise(x, sigmas[i] * s_in, cond)
            if (sigmas[i + 1] == 0)&(last_step_consistency==False):
                x = denoised
                if return_all_timesteps:
                    imgs.append(x.detach().cpu())
                continue
            
            denoised = self.unnormalize(denoised)
           
            def A(x, SM=SM, img_size=image_size, kx=kx):
                Ax=self.calc_projection(x, SM)
                
                ATAx=self.back_projection(SM_T,ky*mask*Ax,img_size)
                return kx*x+ATAx+kT*F.conv2d(x,transform_weight,padding=1)
            y = kx*denoised+ATmeasure+kT*F.conv2d(denoised,transform_weight,padding=1)
            """
            print("kx={}".format(kx))
            print("kT={}".format(kT))
            print("before")
            print(torch.norm(measurement-self.calc_projection(denoised, SM)))
            print(torch.norm((1-mask)*(measurement-self.calc_projection(denoised, SM))))
            """
            denoised = self.CG(A,denoised,y,CG_iteration)
            """
            print(torch.norm(measurement-self.calc_projection(denoised, SM)))
            print(torch.norm((1-mask)*(measurement-self.calc_projection(denoised, SM))))
            """
            denoised = self.normalize_img(denoised)

            if (sigmas[i + 1] == 0)&(last_step_consistency==True):
                print("last step consistency")
                x = denoised
                if return_all_timesteps:
                    imgs.append(x)
                continue 
            else:
                x = self.q_sample(sigmas[i+1]*s_in, denoised, x_T)
                nfe += 1

        ret = x if not return_all_timesteps else torch.flip(torch.stack(imgs, dim = 1), dims=(1,))

        ret = self.unnormalize(ret)
        return ret

    @torch.inference_mode()
    def mesb_v4_sample(self, cond, SM, SM_T, measurement, kx, kT, sampling_timesteps=100, ita=1, CG_iteration=5, image_size=512, return_all_timesteps =False, last_step_consistency=True,mask=True):
        cond = self.normalize_cond(cond)
        #print(cond)
        device = cond.device
        
        #sigmas = get_sigmas_karras(sampling_timesteps, self.sigma_min, self.sigma_max, self.rho, device=device)
        sigmas = torch.linspace(self.sigma_max,0,sampling_timesteps+1)
        indices = range(len(sigmas) - 1)

        x = cond[:,0:self.channels,:,:]
        s_in = x.new_ones([x.shape[0]])
        x_T = cond[:,0:self.channels,:,:]
        imgs = []
        nfe = 0
        #ky = torch.exp(-measurement)
        
        ATmeasure = self.back_projection(SM_T, mask*measurement, image_size)
        
        transform_kernel = [[0,-0.25,0],[-0.25,1,-0.25],[0,-0.25,0]]
        transform_kernel = torch.FloatTensor(transform_kernel).unsqueeze(0).unsqueeze(0).to(device)
        transform_weight = nn.Parameter(data=transform_kernel, requires_grad=False)
        
        for i in indices:
            denoised = self.denoise(x, sigmas[i] * s_in, cond)
            if (sigmas[i + 1] == 0)&(last_step_consistency==False):
                x = denoised
                if return_all_timesteps:
                    imgs.append(x.detach().cpu())
                continue

            denoised = self.unnormalize(denoised)

            def A(x, SM=SM, img_size=image_size, kx=kx):
                Ax=self.calc_projection(x, SM)
                
                ATAx=self.back_projection(SM_T,mask*Ax,img_size)
                return kx*x+ATAx+kT*F.conv2d(x,transform_weight,padding=1)
            y = kx*denoised+ATmeasure+kT*F.conv2d(denoised,transform_weight,padding=1)
            denoised = self.CG(A,denoised,y,CG_iteration)

            denoised = self.normalize_img(denoised)

            if (sigmas[i + 1] == 0)&(last_step_consistency==True):
                print("last step consistency")
                x = denoised
                if return_all_timesteps:
                    imgs.append(x)
                continue 
            else:
                x = self.q_sample(sigmas[i+1]*s_in, denoised, x_T)
                nfe += 1

        ret = x if not return_all_timesteps else torch.flip(torch.stack(imgs, dim = 1), dims=(1,))

        ret = self.unnormalize(ret)
        return ret

    @torch.inference_mode()
    def mesb_v2_sample(self, cond, SM, SM_T, measurement, kx, kT, sampling_timesteps=100, ita=1, CG_iteration=5, image_size=512, return_all_timesteps =False, last_step_consistency=True):
        cond = self.normalize_cond(cond)
        device = cond.device
        
        sigmas = get_sigmas_karras(sampling_timesteps, self.sigma_min, self.sigma_max, self.rho, device=device)
        indices = range(len(sigmas) - 1)

        x = cond[:,0:self.channels,:,:]
        s_in = x.new_ones([x.shape[0]])
        x_T = cond[:,0:self.channels,:,:]
        #x_T = x

        #imgs = [img.detach()]
        imgs = []
        nfe = 0
        #ky = torch.exp(-measurement)
        ky = torch.ones_like(-measurement)
        
        ATmeasure = self.back_projection(SM_T, ky*measurement, image_size)
        
        transform_kernel = [[0,-0.25,0],[-0.25,1,-0.25],[0,-0.25,0]]
        transform_kernel = torch.FloatTensor(transform_kernel).unsqueeze(0).unsqueeze(0).to(device)
        transform_weight = nn.Parameter(data=transform_kernel, requires_grad=False)
        prev_denoised = None
        for i in indices:
            denoised = self.denoise(x, sigmas[i] * s_in, cond)
            if prev_denoised == None:
                prev_denoised = denoised
            if (sigmas[i + 1] == 0)&(last_step_consistency==False):
                x = denoised
                if return_all_timesteps:
                    imgs.append(x.detach().cpu())
                continue
            
            denoised = self.unnormalize(denoised)
            prev_denoised = self.unnormalize(prev_denoised)
            
            def A(x, SM=SM, img_size=image_size, kx=kx):
                Ax=self.calc_projection(x, SM)
                
                ATAx=self.back_projection(SM_T,ky*Ax,img_size)
                return kx*x+ATAx+kT*F.conv2d(x,transform_weight,padding=1)
            y = kx*denoised+ATmeasure+kT*F.conv2d(denoised,transform_weight,padding=1)
            denoised = self.CG(A,prev_denoised,y,CG_iteration)

            denoised = self.normalize_img(denoised)
            prev_denoised = denoised

            if (sigmas[i + 1] == 0)&(last_step_consistency==True):
                print("last step consistency")
                x = denoised
                if return_all_timesteps:
                    imgs.append(x)
                continue 
            elif i<1:
                x = self.q_sample(sigmas[i+1]*s_in, denoised, x_T)
                nfe += 1
                if return_all_timesteps:
                    imgs.append(x.detach().cpu())
                #print("SDE step cnt={}".format(i))
                continue
            else:
                x = self.ddim_p_posterior(sigmas[i+1],sigmas[i],x,x_T,denoised,ita)
                nfe += 1
        ret = x if not return_all_timesteps else torch.flip(torch.stack(imgs, dim = 1), dims=(1,))

        ret = self.unnormalize(ret)
        return ret

    @torch.inference_mode()
    def cddb_sample(self, cond, SM, SM_T, measurement, alpha, sampling_timesteps=100, ita=1, CG_iteration=5, image_size=512, return_all_timesteps =False, last_step_consistency=True):
        cond = self.normalize_cond(cond)
        device = cond.device
        
        sigmas = get_sigmas_karras(sampling_timesteps, self.sigma_min, self.sigma_max, self.rho, device=device)
        indices = range(len(sigmas) - 1)

        x = cond[:,0:self.channels,:,:]
        s_in = x.new_ones([x.shape[0]])
        x_T = cond[:,0:self.channels,:,:]
        #x_T = x

        #imgs = [img.detach()]
        imgs = []
        nfe = 0
        
        ATmeasure = self.back_projection(SM_T, measurement, image_size)
               
        for i in indices:
            denoised = self.denoise(x, sigmas[i] * s_in, cond)
            if (sigmas[i + 1] == 0)&(last_step_consistency==False):
                x = denoised
                if return_all_timesteps:
                    imgs.append(x.detach().cpu())
                continue
            
            denoised = self.unnormalize(denoised)
            
            Ax=self.calc_projection(denoised, SM)
            ATAx=self.back_projection(SM_T,Ax,image_size)                          
            y = ATmeasure
            denoised = denoised+alpha*(y-ATAx)

            denoised = self.normalize_img(denoised)

            if (sigmas[i + 1] == 0)&(last_step_consistency==True):
                print("last step consistency")
                x = denoised
                if return_all_timesteps:
                    imgs.append(x)
                continue 
            elif i<1:
                x = self.q_sample(sigmas[i+1]*s_in, denoised, x_T)
                nfe += 1
                if return_all_timesteps:
                    imgs.append(x.detach().cpu())
                #print("SDE step cnt={}".format(i))
                continue
            else:
                x = self.ddim_p_posterior(sigmas[i+1],sigmas[i],x,x_T,denoised,ita)
                nfe += 1
        ret = x if not return_all_timesteps else torch.flip(torch.stack(imgs, dim = 1), dims=(1,))

        ret = self.unnormalize(ret)
        return ret

    @torch.inference_mode()
    def i3sb_adams_sample(self, cond, image_size=128, batch_size = 16, return_all_timesteps = False,sampling_timesteps=100):
        cond = self.normalize_cond(cond)
        device = cond.device
        
        sigmas = get_sigmas_karras(sampling_timesteps, self.sigma_min, self.sigma_max, self.rho, device=device)
        indices = range(len(sigmas) - 1)

        x = cond[:,0:self.channels,:,:]
        s_in = x.new_ones([x.shape[0]])
        x_T = cond[:,0:self.channels,:,:]
        #x_T = x

        #imgs = [img.detach()]
        imgs = []
        x_start = None
        nfe = 0

        for i in indices:
            denoised = self.denoise(x, sigmas[i] * s_in, cond)
            if sigmas[i + 1] == 0:
                x = denoised
                #x = denoised 
                if return_all_timesteps:
                    imgs.append(x.detach().cpu())
                continue
            elif i<1:
                x = self.q_sample(sigmas[i+1]*s_in, denoised, x_T)
                nfe += 1
                if return_all_timesteps:
                    imgs.append(x.detach().cpu())
                print("SDE step cnt={}".format(i))
            else:
                #t_cur = (self.sigma_max*self.sigma_max-sigmas[i]*sigmas[i]).sqrt()/sigmas[i]
                #t_prev1 = (self.sigma_max*self.sigma_max-sigmas[i-1]*sigmas[i-1]).sqrt()/sigmas[i-1]
                #t_next = (self.sigma_max*self.sigma_max-sigmas[i+1]*sigmas[i+1]).sqrt()/sigmas[i+1]
                #A, B = self.get_second_order_Adams_parameter(t_next, t_cur, t_prev1)
                #print("t_prev1={}".format(t_prev1))
                #print("t_cur={}".format(t_cur))
                #print("t_next={}".format(t_next))
                x = self.ddim_p_posterior(sigmas[i+1],sigmas[i],x,x_T,1.5*denoised-0.5*denoised_prev1,0)
                nfe += 1
        
            denoised_prev1 = denoised
        ret = x if not return_all_timesteps else torch.flip(torch.stack(imgs, dim = 1), dims=(1,))

        ret = self.unnormalize(ret)
        return ret
    
    @torch.inference_mode()
    def get_second_order_Adams_parameter(self,t_next, t_cur, t_prev1):
        A = (0.5*(t_next+t_cur)-t_prev1)/(t_cur-t_prev1)
        B = -0.5*(t_next-t_cur)/(t_cur-t_prev1)
        return A, B

    @torch.inference_mode()
    def i3sb_huen_sample(self, cond, image_size=128, batch_size = 16, return_all_timesteps = False,sampling_timesteps=100):
        cond = self.normalize_cond(cond)
        device = cond.device
        
        sigmas = get_sigmas_karras(sampling_timesteps, self.sigma_min, self.sigma_max, self.rho, device=device)
        indices = range(len(sigmas) - 1)

        x = cond[:,0:self.channels,:,:]
        s_in = x.new_ones([x.shape[0]])
        x_T = cond[:,0:self.channels,:,:]
        #x_T = x

        #imgs = [img.detach()]
        imgs = []
        x_start = None
        nfe = 0

        for i in indices:
            denoised = self.denoise(x, sigmas[i] * s_in, cond)
            if sigmas[i + 1] == 0:
                x = denoised
                #x = denoised 
                if return_all_timesteps:
                    imgs.append(x.detach().cpu())
                continue
            elif i<1:
                x = self.q_sample(sigmas[i+1]*s_in, denoised, x_T)
                nfe += 1
                if return_all_timesteps:
                    imgs.append(x.detach().cpu())
                print("SDE step cnt={}".format(i))
                continue
            else:
                print("huen")
                x_next = self.ddim_p_posterior(sigmas[i+1],sigmas[i],x,x_T,denoised,0)                               
                denoised_next = self.denoise(x_next, sigmas[i+1] * s_in, cond)
                denoised_prime = 0.5*(denoised+denoised_next)
                x = self.ddim_p_posterior(sigmas[i+1],sigmas[i],x,x_T,denoised_prime,0)
                
                nfe += 1
        ret = x if not return_all_timesteps else torch.flip(torch.stack(imgs, dim = 1), dims=(1,))

        ret = self.unnormalize(ret)
        return ret

    @torch.inference_mode()
    def sample(self, cond, image_size=128, batch_size = 16, return_all_timesteps = False,sampling_timesteps=100):
        #cond = self.normalize_cond(cond)
        #channels = self.channels
        return self.i3sb_sample(cond, 512, cond.shape[0], False, 1000, 1)

    def calc_projection(self, Img, SM):
        batch = Img.shape[0]
        channel = Img.shape[1]
        Img = torch.reshape(Img, [batch*channel, -1])
        projection = torch.sparse.mm(SM, Img.T).T
        return torch.reshape(projection, [batch, channel, -1])

    def back_projection(self, SM_T, projection, Img_size):
        batch = projection.shape[0]
        channel = projection.shape[1]
        projection = torch.reshape(projection, [batch*channel, -1])
        Imgs = torch.sparse.mm(SM_T, projection.T).T
        return torch.reshape(Imgs, [batch, channel, Img_size, Img_size])

    def CG(self, A, x0, y, N):
        """
        Solving Ax=y starting from x0
        A is a function to calculate Ax
        x0.shape [batch, channel, img_size, img_size]
        y.shape [batch, channel, img_size, img_size]
        N: iteration times
        Ax shape [batch, channel, img_size, img_size]
        """
        r = y - A(x0)
        p = r
        x = x0
        for k in range(N):
            Ap = A(p) #[batch, channel, img_size, img_size]
            pTAp = torch.sum(p*Ap, dim=[2,3],keepdim=True)
            rTr = torch.sum(r*r, dim=[2,3],keepdim=True)
            if torch.mean(rTr)<1e-6:
                break
            alpha = rTr/pTAp
            #print(alpha)
            x = x+alpha*p
            r = r-alpha*Ap
            beta = torch.sum(r*r, dim=[2,3],keepdim=True)/rTr
            p=r+beta*p
        return x


    @torch.inference_mode()
    def interpolate(self, x1, x2, t = None, lam = 0.5):
        b, *_, device = *x1.shape, x1.device
        t = default(t, self.num_timesteps - 1)

        assert x1.shape == x2.shape

        t_batched = torch.full((b,), t, device = device)
        xt1, xt2 = map(lambda x: self.q_sample(x, t = t_batched), (x1, x2))

        img = (1 - lam) * xt1 + lam * xt2

        x_start = None

        for i in tqdm(reversed(range(0, t)), desc = 'interpolation sample time step', total = t):
            self_cond = x_start if self.self_condition else None
            img, x_start = self.p_sample(img, i, self_cond)

        return img

    @torch.amp.autocast('cuda', enabled=False)
    def q_sample(self, t, x0, x1):
        """ Sample q(x_t | x_0, x_1), i.e. eq 11 """

        assert x0.shape == x1.shape
        batch, *xdim = x0.shape

        std_t = t* torch.sqrt(1 - t**2 / self.sigma_max**2)
        mu_x0 = unsqueeze_xdim(t**2 / self.sigma_max**2,  xdim)
        mu_x1 = unsqueeze_xdim((1 - t**2 / self.sigma_max**2) ,  xdim)
        std_t = unsqueeze_xdim(std_t,  xdim)
        mu_t=  mu_x0* x1 + mu_x1* x0
        noise = torch.randn_like(x0)
        xt = (mu_t +  std_t * noise)
        
        return xt.detach()
    
    def compute_label(self, step, x0, xt):
        """ Eq 12 """
        std_fwd = self.get_std_fwd(step, xdim=x0.shape[1:])
        label = (xt - x0) / std_fwd
        return label.detach()
    
    def get_weightings(self, sigma):
        A = sigma**4 / self.sigma_max**4 * self.sigma_data_end**2 + (1 - sigma**2 / self.sigma_max**2)**2 * self.sigma_data**2 + 2*sigma**2 / self.sigma_max**2 * (1 - sigma**2 / self.sigma_max**2) * self.cov_xy + self.c**2 * sigma**2 * (1 - sigma**2 / self.sigma_max**2)
        weightings = A / ((sigma/self.sigma_max)**4 * (self.sigma_data_end**2 * self.sigma_data**2 - self.cov_xy**2) + self.sigma_data**2 * self.c**2 * sigma**2 * (1 - sigma**2/self.sigma_max**2) )
        return weightings    

    def p_losses(self, x_start, cond, t, noise = None, offset_noise_strength = None):
        b, c, h, w = x_start.shape 
 
        # offset noise - https://www.crosslabs.org/blog/diffusion-with-offset-noise

        offset_noise_strength = default(offset_noise_strength, self.offset_noise_strength)

        if offset_noise_strength > 0.:
            offset_noise = torch.randn(x_start.shape[:2], device = self.device)
            noise += offset_noise_strength * rearrange(offset_noise, 'b c -> b c 1 1')

        # noise sample
        x = self.q_sample(t, x0=x_start, x1=cond[:,0:self.channels, :,:])
        # if doing self-conditioning, 50% of the time, predict x_start from current set of times
        # and condition with unet with that
        # this technique will slow down training by 25%, but seems to lower FID significantly

        # predict and take gradient step
        denoised = self.denoise(x, t, cond)
        weights = self.get_weightings(t)
        weights =  append_dims((weights), 4)

        loss = mean_flat(weights * (denoised - x_start) ** 2)

        #loss = loss * extract(self.loss_weight, t, loss.shape)
        return loss.mean()
    
    def denoise(self, x_t, sigmas ,cond):

        c_skip, c_out, c_in = [
            append_dims(x, x_t.ndim) for x in self.get_bridge_scalings(sigmas)
        ]
        rescaled_t = 1000 * 0.25 * torch.log(sigmas + 1e-44)
        model_output = self.model(c_in * x_t, cond, rescaled_t)
        denoised = c_out * model_output + c_skip * x_t
        return denoised
    
    def get_bridge_scalings(self, sigma):
        A = sigma**4 / self.sigma_max**4 * self.sigma_data_end**2 + (1 - sigma**2 / self.sigma_max**2)**2 * self.sigma_data**2 + 2*sigma**2 / self.sigma_max**2 * (1 - sigma**2 / self.sigma_max**2) * self.cov_xy + self.c **2 * sigma**2 * (1 - sigma**2 / self.sigma_max**2)
        c_in = 1 / (A) ** 0.5
        c_skip = ((1 - sigma**2 / self.sigma_max**2) * self.sigma_data**2 + sigma**2 / self.sigma_max**2 * self.cov_xy)/ A
        c_out =((sigma/self.sigma_max)**4 * (self.sigma_data_end**2 * self.sigma_data**2 - self.cov_xy**2) + self.sigma_data**2 *  self.c **2 * sigma**2 * (1 - sigma**2/self.sigma_max**2) )**0.5 * c_in
        return c_skip, c_out, c_in
    
    def forward(self, img, cond, residual=False, residual_rescale=5, *args, **kwargs):
                      
        b, c, h, w, device, img_size, = *img.shape, img.device, self.image_size
        assert h == img_size and w == img_size, f'height and width of image must be {img_size}'
        t = torch.rand(b).to(device) *(self.sigma_max - self.sigma_min) + self.sigma_min

        img = self.normalize_img(img)
        cond = self.normalize_cond(cond)
        if residual:
            return self.p_losses(residual_rescale*(img-cond[:,0:self.channels,:,:]), cond, t, *args, **kwargs)
            #return self.p_losses(residual_rescale*(img-cond), cond, t, *args, **kwargs)
        return self.p_losses(img, cond, t, *args, **kwargs)

# dataset classes

class HL_test_Dataset(Dataset):
    def __init__(
        self,
        folder,
        image_size,
        original_image_size,
        exts = ['raw'],
        position_encoding = False
    ):
        super().__init__()
        self.folder = folder
        self.original_image_size = original_image_size
        self.image_size = image_size
        self.paths = [p for ext in exts for p in sorted(Path(f'{folder}').glob(f'**/*.{ext}'))]
        self.position_encoding = position_encoding
        """
        self.imgs = np.zeros((self.__len__(), 2, self.original_image_size, self.original_image_size), "float32")
        for i in range(self.__len__()):
            #print(i)
            path = self.paths[i]
            self.imgs[i,:,:,:] = xc.rawread(path, [2, self.original_image_size, self.original_image_size], "float")
        self.imgs = torch.tensor(self.imgs)
        #self.imgs = self.transform(self.imgs)
        self.imgs = (self.imgs-1000)/2000
        # position encoding
        if position_encoding:
            x = torch.linspace(-1, 1, self.original_image_size)
            y = torch.linspace(-1, 1, self.original_image_size)
            x1, y1 = torch.meshgrid(x, y)
            x1 = x1.repeat([self.__len__(),1,1,1])
            y1 = y1.repeat([self.__len__(),1,1,1])
            self.imgs = torch.cat((self.imgs, x1, y1), dim=1)
            #print(self.imgs.shape)
        """

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        #path = self.paths[index]
        #img = xc.rawread(path, [2, self.original_image_size, self.original_image_size], "float")
        #img = self.imgs[index, :,:,:]
        path = self.paths[index]
        img = xc.rawread(path, [2, self.original_image_size, self.original_image_size], "float")

        img = torch.tensor(img)

        # position encoding
        if self.position_encoding:
            x = torch.linspace(-1, 1, self.original_image_size)
            y = torch.linspace(-1, 1, self.original_image_size)
            x1, y1 = torch.meshgrid(x, y)
            x1 = x1.repeat([1,1,1])
            y1 = y1.repeat([1,1,1])
            
            img = torch.cat((img, x1, y1), dim=0)
            #print(self.imgs.shape)
        
        i = randint(self.image_size, self.original_image_size)
        j = randint(self.image_size, self.original_image_size)
        img = img[:, i-self.image_size:i, j-self.image_size:j]
        #img = Image.open(path)
        
        return img

class Test_projection_Dataset(Dataset):
    def __init__(
        self,
        folder,
        nd,
        n_view,
        exts = ['raw']
    ):
        super().__init__()
        self.folder = folder
        self.nd = nd
        self.n_view = n_view
        self.paths = [p for ext in exts for p in Path(f'{folder}').glob(f'**/*.{ext}')]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        #path = self.paths[index]
        #img = xc.rawread(path, [2, self.original_image_size, self.original_image_size], "float")
        #img = self.imgs[index, :,:,:]
        path = self.paths[index]
        img = xc.rawread(path, [1, self.n_view, self.nd], "float")

        img = torch.tensor(img)/0.0557    
        #return torch.cat([img[:,int(self.n_view/2):self.n_view,:],img[:,0:int(self.n_view/2),:]],dim=1)
        return img

class HL_Dataset(Dataset):
    def __init__(
        self,
        folder,
        image_size,
        original_image_size,
        exts = ['jpg', 'jpeg', 'png', 'tiff', 'raw'],
        augment_horizontal_flip = True,
        convert_image_to = None,
        position_encoding = False,
        dataset_clip=False
    ):
        super().__init__()
        self.folder = folder
        self.original_image_size = original_image_size
        self.image_size = image_size
        self.paths = [p for ext in exts for p in Path(f'{folder}').glob(f'**/*.{ext}')]

        self.imgs = np.zeros((self.__len__(), 2, self.original_image_size, self.original_image_size), "float32")
        print("calculate dataset mean")
        self.cov_matrix = np.zeros((self.__len__(), 2,2))
        self.dataset_clip=dataset_clip
        if dataset_clip==True:
            print("Warning: you are using dataset clip")
        for i in range(self.__len__()):
            #print(i)
            path = self.paths[i]
            imgs = xc.rawread(path, [2, self.original_image_size, self.original_image_size], "float")
            if dataset_clip==True:
                imgs[imgs<0]=0
                imgs[imgs>1]=1
            self.imgs[i,:,:,:] = imgs
            self.cov_matrix[i,:,:]=np.cov(self.imgs[i,0,:,:].reshape(self.original_image_size*self.original_image_size), self.imgs[i,1,:,:].reshape(self.original_image_size*self.original_image_size))
        print("Covariance matrix")
        print(self.cov_matrix.mean(axis=0))
        print("dataset_mean")
        print(self.imgs.mean(axis=(0,2,3)))
        self.imgs = torch.tensor(self.imgs)
        #self.imgs = (self.imgs+1000)/3000
        self.position_encoding = position_encoding
        

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        #path = self.paths[index]
        #img = xc.rawread(path, [2, self.original_image_size, self.original_image_size], "float")
        img = self.imgs[index, :,:,:]
        if self.position_encoding:
            x = torch.linspace(-1, 1, self.original_image_size)
            y = torch.linspace(-1, 1, self.original_image_size)
            x1, y1 = torch.meshgrid(x, y)
            x1 = x1.repeat([1,1,1])
            y1 = y1.repeat([1,1,1])
            img = torch.cat((img, x1, y1), dim=0)

        i = randint(self.image_size, self.original_image_size)
        j = randint(self.image_size, self.original_image_size)
        img = img[:, i-self.image_size:i, j-self.image_size:j]
        angle = randint(0, 3)
        img = T.functional.rotate(img, 90*angle)
        flip = T.RandomHorizontalFlip()
        img = flip(img)
        
        return img

# trainer class

class Trainer(object):
    def __init__(
        self,
        diffusion_model,
        folder,
        *,
        train_batch_size = 16,
        gradient_accumulate_every = 4,
        augment_horizontal_flip = True,
        train_lr = 1e-4,
        train_num_steps = 100000,
        ema_update_every = 10,
        ema_decay = 0.995,
        adam_betas = (0.9, 0.99),
        save_and_sample_every = 1000,
        num_samples = 4,
        results_folder = './results',
        amp = False,
        mixed_precision_type = 'fp16',
        split_batches = True,
        convert_image_to = None,
        calculate_fid = False,
        inception_block_idx = 2048,
        max_grad_norm = 1.,
        num_fid_samples = 50000,
        save_best_and_latest_only = False,
        original_image_size = 512,
        residual = False,
        residual_rescale = 5,
        position_encoding = False,
        dataset_clip=False
    ):
        super().__init__()
        # accelerator
        self.folder = folder
        self.convert_image_to = convert_image_to

        self.accelerator = Accelerator(
            split_batches = split_batches,
            mixed_precision = mixed_precision_type if amp else 'no'
        )

        # model

        self.model = diffusion_model
        self.channels = diffusion_model.channels
        self.cond_channels = diffusion_model.model.cond_channels
        self.augment_horizontal_flip = augment_horizontal_flip
        # sampling and training hyperparameters

        assert has_int_squareroot(num_samples), 'number of samples must have an integer square root'
        self.num_samples = num_samples
        self.save_and_sample_every = save_and_sample_every

        self.batch_size = train_batch_size

        self.gradient_accumulate_every = gradient_accumulate_every
        #assert (train_batch_size * gradient_accumulate_every) >= 16, f'your effective batch size (train_batch_size x gradient_accumulate_every) should be at least 16 or above'
        self.dataset_clip=dataset_clip
        self.train_num_steps = train_num_steps
        self.image_size = diffusion_model.image_size

        self.loss_record = torch.zeros(self.train_num_steps)

        self.max_grad_norm = max_grad_norm

        # dataset and dataloader
        self.original_image_size = original_image_size
        #self.dl = dl
        # optimizer

        self.opt = Adam(diffusion_model.parameters(), lr = train_lr, betas = adam_betas)

        # for logging results in a folder periodically
        
        if self.accelerator.is_main_process:
            self.ema = EMA(diffusion_model, beta = ema_decay, update_every = ema_update_every)
            self.ema.to(self.device)

        self.results_folder = Path(results_folder)
        self.results_folder.mkdir(exist_ok = True)

        # step counter state

        self.step = 0

        # prepare model, dataloader, optimizer with accelerator

        self.model, self.opt = self.accelerator.prepare(self.model, self.opt)

        # FID-score computation

        self.calculate_fid = calculate_fid and self.accelerator.is_main_process

        if self.calculate_fid:
            self.fid_scorer = FIDEvaluation(
                batch_size=self.batch_size,
                dl=self.dl,
                sampler=self.ema.ema_model,
                channels=self.channels,
                accelerator=self.accelerator,
                stats_dir=results_folder,
                device=self.device,
                num_fid_samples=num_fid_samples,
                inception_block_idx=inception_block_idx
            )

        if save_best_and_latest_only:
            assert calculate_fid, "`calculate_fid` must be True to provide a means for model evaluation for `save_best_and_latest_only`."
            self.best_fid = 1e10 # infinite

        self.save_best_and_latest_only = save_best_and_latest_only
        #self.residual = residual & (self.channels==self.cond_channels)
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
            'loss record': self.loss_record
            
        }

        torch.save(data, str(self.results_folder / f'model-{milestone}.pt'))

    def load(self, milestone):
        accelerator = self.accelerator
        device = accelerator.device

        data = torch.load(str(self.results_folder / f'model-{milestone}.pt'), map_location=device)

        model = self.accelerator.unwrap_model(self.model)
        model.load_state_dict(data['model'])
        self.loss_record = data["loss record"]
        self.step = data['step']
        self.opt.load_state_dict(data['opt'])
        #if self.accelerator.is_main_process:
            #self.ema.load_state_dict(data["ema"])

        if 'version' in data:
            print(f"loading from version {data['version']}")

        if exists(self.accelerator.scaler) and exists(data['scaler']):
            self.accelerator.scaler.load_state_dict(data['scaler'])

    def train(self):
        
        self.ds = HL_Dataset(self.folder, self.image_size, original_image_size=self.original_image_size, augment_horizontal_flip = self.augment_horizontal_flip, convert_image_to = self.convert_image_to, position_encoding=self.position_encoding,dataset_clip=self.dataset_clip)

        assert len(self.ds) >= 100, 'you should have at least 100 images in your folder. at least 10k images recommended'
        dl = DataLoader(self.ds, batch_size = self.batch_size, shuffle = True, pin_memory = True, num_workers = cpu_count())
        
        dl = self.accelerator.prepare(dl)
        self.dl = cycle(dl)

        accelerator = self.accelerator
        device = accelerator.device
        print(self.residual)
        with tqdm(initial = self.step, total = self.train_num_steps, disable = not accelerator.is_main_process) as pbar:

            while self.step < self.train_num_steps:
                total_loss = 0.
                #data = torch.zeros()
                for _ in range(self.gradient_accumulate_every):
                    
                    img = next(self.dl).to(device)
                    data = img[:,0:self.channels,:,:].detach()
                    cond = img[:,self.channels:self.channels+self.cond_channels,:,:].detach()                    
                        

                    #data = data.to(device)
                    #cond = cond.to(device)
                    #print(cond.shape[0])
                    #print(data.shape)
                    #print(data)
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
                                #batches = num_to_groups(self.num_samples, self.batch_size)
                                #all_images_list = list(map(lambda n: self.ema.ema_model.sample(batch_size=n), batches))
                                sample_images = self.ema.ema_model.sample(cond[0:self.num_samples,:,:,:], batch_size=self.num_samples)
                            if self.residual:
                                utils.save_image(((sample_images-0.5)/self.residual_rescale)+cond[0:self.num_samples,0:self.channels,:,:], str(self.results_folder / f'sample-{milestone}.png'), nrow = int(math.sqrt(self.num_samples)))
                            else:
                                utils.save_image(sample_images, str(self.results_folder / f'sample-{milestone}.png'), nrow = int(math.sqrt(self.num_samples)))
                            utils.save_image(data[0:self.num_samples,:,:,:], str(self.results_folder / f'HR-{milestone}.png'), nrow = int(math.sqrt(self.num_samples)))
                            utils.save_image(cond[0:self.num_samples,0:1,:,:], str(self.results_folder / f'LR-{milestone}.png'), nrow = int(math.sqrt(self.num_samples)))

                        # whether to calculate fid

                        if self.calculate_fid:
                            fid_score = self.fid_scorer.fid_score()
                            accelerator.print(f'fid_score: {fid_score}')
                        if self.save_best_and_latest_only:
                            if self.best_fid > fid_score:
                                self.best_fid = fid_score
                                self.save("best")
                            self.save("latest")
                        else:
                            self.save(milestone)
                pbar.update(1)

        accelerator.print('training complete')
