import math
import copy
from pathlib import Path
from random import random, randint
from functools import partial
from collections import namedtuple
from multiprocessing import cpu_count
import gecatsim as xc
import numpy as np

import torch
from torch import nn, einsum
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam

from torchvision import utils
from einops import rearrange, reduce, repeat
from accelerate import Accelerator
from ema_pytorch import EMA
from tqdm.auto import tqdm


ModelPrediction = namedtuple('ModelPrediction', ['pred_noise', 'pred_x_start'])

def exists(x): return x is not None
def default(val, d): return val if exists(val) else (d() if callable(d) else d)
def cast_tuple(t, length=1): return t if isinstance(t, tuple) else ((t,) * length)
def divisible_by(numer, denom): return (numer % denom) == 0
def identity(t, *args, **kwargs): return t

def cycle(dl):
    while True:
        for data in dl:
            yield data

def has_int_squareroot(num): return (math.sqrt(num) ** 2) == num
def num_to_groups(num, divisor):
    groups, remainder = num // divisor, num % divisor
    arr = [divisor] * groups
    if remainder > 0: arr.append(remainder)
    return arr

def normalize_to_neg_one_to_one(x): return x * 2 - 1
def unnormalize_to_zero_to_one(x): return (x + 1) * 0.5



def Upsample3D(dim, dim_out=None):
    return nn.Sequential(
        nn.Upsample(scale_factor=(1, 2, 2), mode='trilinear', align_corners=False),
        nn.Conv3d(dim, default(dim_out, dim), kernel_size=3, padding=1)
    )

def Downsample3D(dim, dim_out=None):

    return nn.Conv3d(dim, default(dim_out, dim), kernel_size=3, stride=(1, 2, 2), padding=1)



class RMSNorm3D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, dim, 1, 1, 1))
    def forward(self, x):
        return F.normalize(x, dim=1) * self.g * (x.shape[1] ** 0.5)

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim, theta=10000):
        super().__init__()
        self.dim = dim; self.theta = theta
    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(self.theta) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb



class Block3D(nn.Module):
    def __init__(self, dim, dim_out, groups=8):
        super().__init__()
        self.proj = nn.Conv3d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()
    def forward(self, x, scale_shift=None):
        x = self.proj(x); x = self.norm(x)
        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift
        return self.act(x)

class ResnetBlock3D(nn.Module):
    def __init__(self, dim, dim_out, *, time_emb_dim=None, groups=8):
        super().__init__()
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, dim_out * 2)) if exists(time_emb_dim) else None
        self.block1 = Block3D(dim, dim_out, groups=groups)
        self.block2 = Block3D(dim_out, dim_out, groups=groups)
        self.res_conv = nn.Conv3d(dim, dim_out, 1) if dim != dim_out else nn.Identity()
    def forward(self, x, t_emb=None):
        scale_shift = None
        if exists(self.mlp) and exists(t_emb):
            t_emb = self.mlp(t_emb)
            t_emb = rearrange(t_emb, 'b c -> b c 1 1 1')
            scale_shift = t_emb.chunk(2, dim=1)
        h = self.block1(x, scale_shift)
        h = self.block2(h)
        return h + self.res_conv(x)



class LinearAttention3D(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32, num_mem_kv=4):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads; hidden = dim_head * heads
        self.norm = RMSNorm3D(dim)
        self.mem_kv = nn.Parameter(torch.randn(2, heads, dim_head, num_mem_kv))
        self.to_qkv = nn.Conv3d(dim, hidden * 3, 1, bias=False)
        self.to_out = nn.Sequential(nn.Conv3d(hidden, dim, 1), RMSNorm3D(dim))
    def forward(self, x):
        b, c, d, h, w = x.shape
        x = self.norm(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=1)
        q = rearrange(q, 'b (h c) d x y -> b h c (d x y)', h=self.heads)
        k = rearrange(k, 'b (h c) d x y -> b h c (d x y)', h=self.heads)
        v = rearrange(v, 'b (h c) d x y -> b h c (d x y)', h=self.heads)

        mk, mv = map(lambda t: repeat(t, 'h c n -> b h c n', b=b), self.mem_kv)
        k, v = torch.cat([mk, k], dim=-1), torch.cat([mv, v], dim=-1)
        q = q.softmax(dim=-2); k = k.softmax(dim=-1)
        q = q * self.scale
        context = torch.einsum('b h d n, b h e n -> b h d e', k, v)
        out = torch.einsum('b h d e, b h d n -> b h e n', context, q)
        out = rearrange(out, 'b h c (n) -> b (h c) n', h=self.heads)
        out = rearrange(out, 'b c (d x y) -> b c d x y', d=d, x=h, y=w)
        return self.to_out(out)

class Attention3D(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32, num_mem_kv=4):
        super().__init__()
        self.heads = heads; hidden = dim_head * heads
        self.norm = RMSNorm3D(dim)
        self.to_qkv = nn.Conv3d(dim, hidden * 3, 1, bias=False)
        self.to_out = nn.Conv3d(hidden, dim, 1)
        self.mem_kv = nn.Parameter(torch.randn(2, heads, num_mem_kv, dim_head))
    def forward(self, x):
        b, c, d, h, w = x.shape
        x = self.norm(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=1)
        q = rearrange(q, 'b (h c) d x y -> b h (d x y) c', h=self.heads)
        k = rearrange(k, 'b (h c) d x y -> b h (d x y) c', h=self.heads)
        v = rearrange(v, 'b (h c) d x y -> b h (d x y) c', h=self.heads)
        mk, mv = map(lambda t: repeat(t, 'h n d -> b h n d', b=b), self.mem_kv)
        k, v = torch.cat([mk, k], dim=-2), torch.cat([mv, v], dim=-2)
        attn = torch.softmax((q @ k.transpose(-1, -2)) / (k.shape[-1] ** 0.5), dim=-1)
        out = attn @ v
        out = rearrange(out, 'b h (d x y) c -> b (h c) d x y', d=d, x=h, y=w)
        return self.to_out(out)



class Distinguish_Unet3D(nn.Module):
    def __init__(
        self,
        dim,
        cond_dim,
        init_dim=None,
        out_dim=None,
        dim_mults=(1, 2, 4, 8),
        channels=1,
        cond_channels=1,
        self_condition=False,
        resnet_block_groups=8,
        learned_variance=False,
        learned_sinusoidal_cond=False,
        random_fourier_features=False,
        learned_sinusoidal_dim=16,
        sinusoidal_pos_emb_theta=10000,
        attn_dim_head=32,
        attn_heads=4,
        full_attn=(False, False, False, True),
        flash_attn = False,
    ):
        super().__init__()
        self.channels = channels
        self.cond_channels = cond_channels
        self.self_condition = self_condition
        input_channels = channels * (2 if self_condition else 1)

        init_dim = default(init_dim, dim)
        self.init_conv = nn.Conv3d(input_channels, init_dim - cond_dim, 7, padding=3)
        self.init_cond_conv = nn.Conv3d(cond_channels, cond_dim, 7, padding=3)

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        block_klass = partial(ResnetBlock3D, groups=resnet_block_groups)


        time_dim = dim * 4
        sinu_pos_emb = SinusoidalPosEmb(dim, theta=sinusoidal_pos_emb_theta)
        fourier_dim = dim
        self.time_mlp = nn.Sequential(
            sinu_pos_emb,
            nn.Linear(fourier_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )


        num_stages = len(dim_mults)
        full_attn = cast_tuple(full_attn, num_stages)
        attn_heads = cast_tuple(attn_heads, num_stages)
        attn_dim_head = cast_tuple(attn_dim_head, num_stages)

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])

        for ind, ((dim_in, dim_out), is_full, n_heads, d_head) in enumerate(zip(in_out, full_attn, attn_heads, attn_dim_head)):
            is_last = ind >= (len(in_out) - 1)
            attn_klass = Attention3D if is_full else LinearAttention3D
            self.downs.append(nn.ModuleList([
                block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                attn_klass(dim_in, dim_head=d_head, heads=n_heads),
                Downsample3D(dim_in, dim_out) if not is_last else nn.Conv3d(dim_in, dim_out, 3, padding=1),
            ]))

        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)
        self.mid_attn = Attention3D(mid_dim, heads=attn_heads[-1], dim_head=attn_dim_head[-1])
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)

        for ind, ((dim_in, dim_out), is_full, n_heads, d_head) in enumerate(zip(*map(reversed, (in_out, full_attn, attn_heads, attn_dim_head)))):
            is_last = ind == (len(in_out) - 1)
            attn_klass = Attention3D if is_full else LinearAttention3D
            self.ups.append(nn.ModuleList([
                block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim),
                block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim),
                attn_klass(dim_out, dim_head=d_head, heads=n_heads),
                Upsample3D(dim_out, dim_in) if not is_last else nn.Conv3d(dim_out, dim_in, 3, padding=1),
            ]))

        default_out_dim = channels * (1 if not learned_variance else 2)
        self.out_dim = default(out_dim, default_out_dim)
        self.final_res_block = block_klass(dim * 2, dim, time_emb_dim=time_dim)
        self.final_conv = nn.Conv3d(dim, self.out_dim, 1)

    @property
    def downsample_factor(self): return 2 ** (len(self.downs) - 1)

    def forward(self, x, cond, time, x_self_cond=None):
        # x, cond: [B, C, D, H, W]
        assert all([divisible_by(s, self.downsample_factor) for s in x.shape[-2:]]), f'input spatial HW {x.shape[-2:]} must be divisible by {self.downsample_factor}'
        if self.self_condition:
            x_self_cond = default(x_self_cond, lambda: torch.zeros_like(x))
            x = torch.cat([x_self_cond, x], dim=1)

        x = self.init_conv(x)
        cond = self.init_cond_conv(cond)
        x = torch.cat([x, cond], dim=1)

        r = x.clone()
        t = self.time_mlp(time)

        hs = []
        for block1, block2, attn, down in self.downs:
            x = block1(x, t); hs.append(x)
            x = block2(x, t); x = attn(x) + x; hs.append(x)
            x = down(x)

        x = self.mid_block1(x, t)
        x = self.mid_attn(x) + x
        x = self.mid_block2(x, t)

        for block1, block2, attn, up in self.ups:
            x = torch.cat([x, hs.pop()], dim=1); x = block1(x, t)
            x = torch.cat([x, hs.pop()], dim=1); x = block2(x, t)
            x = attn(x) + x
            x = up(x)

        x = torch.cat([x, r], dim=1)
        x = self.final_res_block(x, t)
        return self.final_conv(x)


Unet3D = Distinguish_Unet3D 



def make_beta_schedule(n_timestep=1000, linear_start=1e-4, linear_end=2e-2):
    betas = (torch.linspace(linear_start ** 0.5, linear_end ** 0.5, n_timestep, dtype=torch.float32) ** 2)
    return betas.numpy()

def compute_gaussian_product_coef(s1, s2):
    denom = s1**2 + s2**2
    c1 = s2**2 / denom; c2 = s1**2 / denom
    var = (s1**2 * s2**2) / denom
    return c1, c2, var

def unsqueeze_xdim(z, xdim):
    bc_dim = (...,) + (None,) * len(xdim)
    return z[bc_dim]

class GaussianDiffusion3D(nn.Module):
    def __init__(
        self,
        model,
        *,
        image_size,          # (D,H,W)
        timesteps=1000,
        sampling_timesteps=None,
        objective='pred_noise',
        auto_normalize=True,
        beta_max=0.3
    ):
        super().__init__()
        assert not (type(self) == GaussianDiffusion3D and model.channels != model.out_dim)
        self.model = model
        self.channels = model.channels
        self.self_condition = model.self_condition
        self.image_size = image_size  # (D,H,W)
        self.objective = objective

        betas = make_beta_schedule(n_timestep=timesteps, linear_end=beta_max / timesteps)
        betas = np.concatenate([betas[:timesteps // 2], np.flip(betas[:timesteps // 2])])

        std_fwd = np.sqrt(np.cumsum(betas))
        std_bwd = np.sqrt(np.flip(np.cumsum(np.flip(betas))))
        std_bwd[:-1] = std_bwd[1:]
        std_bwd[-1] = 0
        mu_x0, mu_x1, var = compute_gaussian_product_coef(std_fwd, std_bwd)
        std_sb = np.sqrt(var)

        to_torch = partial(torch.tensor, dtype=torch.float32, device='cuda' if torch.cuda.is_available() else 'cpu')
        self.betas = to_torch(betas)
        self.std_fwd = to_torch(std_fwd)
        self.std_bwd = to_torch(std_bwd)
        self.std_sb  = to_torch(std_sb)
        self.mu_x0 = to_torch(mu_x0)
        self.mu_x1 = to_torch(mu_x1)

        self.num_timesteps = int(betas.shape[0])
        self.sampling_timesteps = default(sampling_timesteps, timesteps)
        self.is_ddim_sampling = self.sampling_timesteps < timesteps

        self.normalize = normalize_to_neg_one_to_one if auto_normalize else identity
        self.unnormalize = unnormalize_to_zero_to_one if auto_normalize else identity

    @property
    def device(self): return self.betas.device

    def compute_pred_x0(self, step, xt, net_out, clip_denoise=False):
        std_fwd = self.get_std_fwd(step, xdim=xt.shape[1:])
        x0 = xt - std_fwd * net_out
        if clip_denoise: x0.clamp_(-1., 1.)
        return x0

    def model_predictions(self, x, cond, t, x_self_cond=None, clip_x_start=False):
        net = self.model(x, cond, t, x_self_cond)
        x_start = self.compute_pred_x0(t, x, net, clip_x_start)
        return x_start

    def q_posterior(self, x_start, x_t, t):

        raise NotImplementedError

    @torch.inference_mode()
    def p_posterior(self, nprev, n, x_n, x0):
        assert nprev < n
        std_n     = self.std_fwd[n]
        std_nprev = self.std_fwd[nprev]
        std_delta = (std_n**2 - std_nprev**2).sqrt()
        mu_x0, mu_xn, var = compute_gaussian_product_coef(std_nprev, std_delta)
        mu_x0 = unsqueeze_xdim(mu_x0, x_n.shape[1:])
        mu_xn = unsqueeze_xdim(mu_xn, x_n.shape[1:])
        var   = unsqueeze_xdim(var,   x_n.shape[1:])
        xt_prev = mu_x0 * x0 + mu_xn * x_n
        xt_prev = xt_prev + var.sqrt() * torch.randn_like(xt_prev) if nprev > 0 else xt_prev
        return xt_prev
    

    def ddim_p_posterior(self, nprev, n, x_n, x_N, x0, ita):
        assert nprev < n
        std_n     = self.std_fwd[n]
        std_nprev = self.std_fwd[nprev]
        std_delta = (std_n**2 - std_nprev**2).sqrt()
        std_bar_nprev = self.std_bwd[nprev]
        std_bar_n = self.std_bwd[n]

        gn = std_nprev * std_delta / (((std_nprev**2) + (std_delta**2)).sqrt())
        gn = ita * gn
        
        gn_max = (((std_nprev**2) * (std_bar_nprev**2)) / ((std_nprev**2) + (std_bar_nprev**2))).sqrt()
        
        xt_prev = (std_bar_nprev**2) * x0 / ((std_bar_nprev**2) + (std_nprev**2))
        xt_prev = xt_prev + (std_nprev**2) * x_N / ((std_bar_nprev**2) + (std_nprev**2))

        if gn < gn_max:
            k = (((std_nprev**2) * (std_bar_nprev**2)) - ((gn**2) * ((std_nprev**2) + (std_bar_nprev**2)))).sqrt() / (std_n * std_bar_n)
            xt_prev = xt_prev + k * x_n
            xt_prev = xt_prev - k * (((std_bar_n**2) * x0 / ((std_bar_n**2) + (std_n**2))) + ((std_n**2) * x_N / ((std_bar_n**2) + (std_n**2))))
        
        xt_prev = xt_prev + gn * torch.randn_like(xt_prev)     
        return xt_prev
    
    
    def get_std_fwd(self, step, xdim=None):
        std_fwd = self.std_fwd[step]
        return std_fwd if xdim is None else unsqueeze_xdim(std_fwd, xdim)

    def q_sample(self, step, x0, x1):
        assert x0.shape == x1.shape
        mu_x0  = unsqueeze_xdim(self.mu_x0[step],  x0.shape[1:])
        mu_x1  = unsqueeze_xdim(self.mu_x1[step],  x0.shape[1:])
        std_sb = unsqueeze_xdim(self.std_sb[step], x0.shape[1:])
        xt = mu_x0 * x0 + mu_x1 * x1 + std_sb * torch.randn_like(x0)
        return xt.detach()

    def compute_label(self, step, x0, xt):
        std_fwd = self.get_std_fwd(step, xdim=x0.shape[1:])
        label = (xt - x0) / std_fwd
        return label.detach()

    def p_losses(self, x_start, cond, t):
        x = self.q_sample(step=t, x0=x_start, x1=cond[:, 0:self.channels, ...])
        x_self_cond = None
        if self.self_condition and random() < 0.5:
            with torch.inference_mode():
                x_self_cond = self.model_predictions(x, cond, t, None, clip_x_start=False)
                x_self_cond.detach_()
        model_out = self.model(x, cond, t, x_self_cond)
        target = self.compute_label(step=t, x0=x_start, xt=x)
        loss = F.mse_loss(model_out, target, reduction='none')
        loss = reduce(loss, 'b ... -> b', 'mean')
        return loss.mean()

    def forward(self, img, cond, residual=False, residual_rescale=5):
        b, c, d, h, w = img.shape
        Di, Hi, Wi = self.image_size
        assert (d, h, w) == (Di, Hi, Wi), f'expected volume {(Di,Hi,Wi)} but got {(d,h,w)}'
        t = torch.randint(0, self.num_timesteps, (b,), device=img.device).long()
        img = self.normalize(img); cond = self.normalize(cond)
        if residual:
            return self.p_losses(residual_rescale * (img - cond[:, 0:self.channels, ...]), cond, t)
        return self.p_losses(img, cond, t)

    @torch.inference_mode()
    def sample(self, cond, batch_size=1, return_all_timesteps=False):
        cond = self.normalize(cond)
        b, device = cond.shape[0], self.device
        img = cond[:, 0:self.channels, ...]
        if return_all_timesteps: imgs = []
        x_start = None
        for t in tqdm(reversed(range(0, self.num_timesteps)), total=self.num_timesteps, desc='sampling 3D'):
            time_cond = torch.full((b,), t, device=device, dtype=torch.long)
            self_cond = x_start if self.self_condition else None
            x_start = self.model_predictions(img, cond, time_cond, self_cond, clip_x_start=True)
            if t == 0:
                img = x_start
                if return_all_timesteps: imgs.append(img)
                break
            img = self.p_posterior(t-1, t, img, x_start)
            if return_all_timesteps: imgs.append(x_start)
        ret = img if not return_all_timesteps else torch.stack(imgs, dim=1)
        return self.unnormalize(ret)
    @torch.inference_mode()
    def ita_func_ddim_sample(self, cond, ita_func, image_size=128, batch_size=1, return_all_timesteps=False, ddim_sample=False, sampling_timesteps=10):

        cond = self.normalize(cond)
        batch, device, total_timesteps = cond.shape[0], self.device, self.num_timesteps
        
        times = torch.linspace(-1, total_timesteps - 1, steps = sampling_timesteps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))


        img = cond[:, 0:self.channels, ...] 
        imgs = []
        x_start = None

        for time, time_next in tqdm(time_pairs, desc = '3D sampling loop'):
            time_cond = torch.full((batch,), time, device = device, dtype = torch.long)
            self_cond = x_start if self.self_condition else None
            

            x_start = self.model_predictions(img, cond, time_cond, self_cond, clip_x_start = False)

            if time_next < 0:
                img = x_start
                imgs.append(img.detach())
                continue
            
            if self.std_bwd[time] < 1e-4:
                img = self.p_posterior(time_next, time, img, x_start)
            else:

                img = self.ddim_p_posterior(time_next, time, img, cond[:, 0:self.channels, ...], x_start, ita_func(time_next))

            if return_all_timesteps:
                imgs.append(img.detach())

        ret = img if not return_all_timesteps else torch.flip(torch.stack(imgs, dim = 1), dims=(1,))
        ret = self.unnormalize(ret)
        return ret
    

    @torch.inference_mode()
    # sampled_imgs= diffusion.ddim_sample(condition, condition.shape,step_list[j], 1,False ) 
    def ddim_sample(self, cond, shape, nfe, ita, return_all_timesteps=False):

        cond = self.normalize(cond)
        

        batch, device = shape[0], self.device
        total_timesteps = self.num_timesteps
        sampling_timesteps = nfe
        eta = ita


        times = torch.linspace(-1, total_timesteps - 1, steps = sampling_timesteps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))


        img = cond[:, 0:self.channels, :, :, :] 
        imgs = []
        x_start = None

        for time, time_next in tqdm(time_pairs, desc = '3D sampling loop'):
            time_cond = torch.full((batch,), time, device = device, dtype = torch.long)
            self_cond = x_start if self.self_condition else None
            

            x_start = self.model_predictions(img, cond, time_cond, self_cond, clip_x_start = False)

            if time_next < 0:
                img = x_start
                imgs.append(img.detach())
                continue
            
            if self.std_bwd[time] < 1e-4:

                img = self.p_posterior(time_next, time, img, x_start)
            else:

                img = self.ddim_p_posterior(time_next, time, img, cond[:, 0:self.channels, :, :, :], x_start, eta)

            if return_all_timesteps:
                imgs.append(x_start.detach())


        ret = img if not return_all_timesteps else torch.flip(torch.stack(imgs, dim = 1), dims=(1,))

        ret = self.unnormalize(ret)
        return ret

def rand_crop3d(vol, crop_size):
    # vol: [C, D, H, W]
    C, D, H, W = vol.shape
    cd, ch, cw = crop_size
    

    if D < cd or H < ch or W < cw:
        pad_d = max(0, cd - D)
        pad_h = max(0, ch - H)
        pad_w = max(0, cw - W)

        vol = F.pad(vol, (0, pad_w, 0, pad_h, 0, pad_d))
        _, D, H, W = vol.shape


    sd = randint(0, D - cd)
    sh = randint(0, H - ch)
    sw = randint(0, W - cw)
    
    return vol[:, sd:sd+cd, sh:sh+ch, sw:sw+cw]

def rand_flip3d(vol):

    if random() < 0.5: vol = torch.flip(vol, dims=(2,))  # H
    if random() < 0.5: vol = torch.flip(vol, dims=(3,))  # W
    if random() < 0.5: vol = torch.flip(vol, dims=(1,))  # D
    return vol

def pos_encoding_3d(D, H, W, device):
    z = torch.linspace(0, 1, D, device=device)
    y = torch.linspace(0, 1, H, device=device)
    x = torch.linspace(0, 1, W, device=device)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing='ij')
    pe = torch.stack([zz, yy, xx], dim=0)  # [3,D,H,W]
    return pe
import os  

class HL_VolumeDataset3D(Dataset):
    def __init__(
        self,
        folder,
        image_size,            # (cd, ch, cw) 
        exts=('raw',),
        position_encoding=False
    ):
        super().__init__()
        self.folder = folder
        self.crop_size = tuple(image_size)  # 最终输出尺寸
        self.paths = [p for ext in exts for p in sorted(Path(folder).glob(f'**/*.{ext}'))]
        self.position_encoding = position_encoding
        

        self.H_fixed = 512
        self.W_fixed = 512
        self.Channels = 2  
        self.byte_per_pixel = 4  

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        path = str(self.paths[idx])
        

        file_size = os.path.getsize(path)

        current_D = file_size // (self.Channels * self.H_fixed * self.W_fixed * self.byte_per_pixel)
        

        vol = xc.rawread(path, [self.Channels, current_D, self.H_fixed, self.W_fixed], "float")
        vol = torch.from_numpy(vol)  # 


        vol = rand_crop3d(vol, self.crop_size)

        if self.position_encoding:
            _, d, h, w = vol.shape
            pe = pos_encoding_3d(d, h, w, vol.device)
            vol = torch.cat([vol, pe], dim=0)

        return vol



class Trainer3D(object):
    def __init__(
        self,
        diffusion_model,     # GaussianDiffusion3D
        folder,
        *,
        train_batch_size = 1,
        gradient_accumulate_every = 4,
        train_lr = 1e-4,
        train_num_steps = 100000,
        ema_update_every = 10,
        ema_decay = 0.995,
        adam_betas = (0.9, 0.99),
        save_and_sample_every = 1000,
        num_samples = 1,
        results_folder = './results_3d',
        amp = False,
        mixed_precision_type = 'fp16',
        split_batches = True,
        original_image_size = (32,512,512),   # (D,H,W)
        position_encoding = False
    ):
        super().__init__()
        self.folder = folder
        self.accelerator = Accelerator(split_batches=split_batches, mixed_precision=mixed_precision_type if amp else 'no')

        self.model = diffusion_model
        self.channels = diffusion_model.channels
        self.cond_channels = diffusion_model.model.cond_channels

        self.num_samples = num_samples
        self.save_and_sample_every = save_and_sample_every
        self.batch_size = train_batch_size
        self.gradient_accumulate_every = gradient_accumulate_every

        self.train_num_steps = train_num_steps
        self.image_size = diffusion_model.image_size  # (D,H,W)
        self.loss_record = torch.zeros(self.train_num_steps)
        # self.original_image_size = tuple(original_image_size)
        self.position_encoding = position_encoding

        self.opt = Adam(diffusion_model.parameters(), lr=train_lr, betas=adam_betas)

        if self.accelerator.is_main_process:
            self.ema = EMA(diffusion_model, beta=ema_decay, update_every=ema_update_every)
            self.ema.to(self.device)

        from pathlib import Path
        self.results_folder = Path(results_folder); self.results_folder.mkdir(exist_ok=True)
        self.step = 0
        self.model, self.opt = self.accelerator.prepare(self.model, self.opt)

    @property
    def device(self): return self.accelerator.device

    def _save_slices(self, vol, path_prefix):
        # vol: [B,C,D,H,W] in [0,1]
        b, c, d, h, w = vol.shape
        mid = d // 2
        grid = vol[:, 0:1, mid, :, :]  
        utils.save_image(grid, f"{path_prefix}_midZ.png", nrow=int(math.sqrt(grid.shape[0])))

    def save(self, milestone):
        if not self.accelerator.is_local_main_process: return
        data = {
            'step': self.step,
            'model': self.accelerator.get_state_dict(self.model),
            'opt': self.opt.state_dict(),
            'ema': self.ema.state_dict(),
            'version': '3d',
            'loss record': self.loss_record
        }
        torch.save(data, str(self.results_folder / f'model-{milestone}.pt'))

    def load(self, milestone):
        device = self.accelerator.device
        data = torch.load(str(self.results_folder / f'model-{milestone}.pt'), map_location=device)
        model = self.accelerator.unwrap_model(self.model)
        model.load_state_dict(data['model'])
        self.loss_record = data['loss record']
        self.step = data['step']
        self.opt.load_state_dict(data['opt'])
        if self.accelerator.is_main_process:
            self.ema.load_state_dict(data['ema'])

    def train(self):
        ds = HL_VolumeDataset3D(
            self.folder,
            image_size=self.image_size,             # (d,h,w)
            # original_image_size=self.original_image_size,  # (D,H,W)
            exts=('raw',),
            position_encoding=self.position_encoding
        )
        assert len(ds) >= 2, ' 10 3D volume'
        # dl = DataLoader(ds, batch_size=self.batch_size, shuffle=True, pin_memory=True, num_workers=cpu_count())
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=True, pin_memory=True, num_workers=cpu_count()//4)
        dl = self.accelerator.prepare(dl)
        it = cycle(dl)

        with tqdm(initial=self.step, total=self.train_num_steps, disable=not self.accelerator.is_main_process) as pbar:
            while self.step < self.train_num_steps:
                total_loss = 0.
                for _ in range(self.gradient_accumulate_every):
                    vol = next(it).to(self.device)          # [B, Ctot, d, h, w]
                    data = vol[:, 0:self.channels, ...].detach()
                    cond = vol[:, self.channels:self.channels+self.cond_channels, ...].detach()

                    with self.accelerator.autocast():
                        loss = self.model(data, cond, residual=False)
                        loss = loss / self.gradient_accumulate_every
                        total_loss += loss.item()
                    self.accelerator.backward(loss)

                self.loss_record[self.step] = total_loss
                pbar.set_description(f'loss: {total_loss:.4f}')
                self.accelerator.clip_grad_norm_(self.model.parameters(), 1.0)
                self.opt.step(); self.opt.zero_grad()
                self.step += 1
                if self.accelerator.is_main_process:
                    self.ema.update()
                    if self.step != 0 and self.step % self.save_and_sample_every == 0:
                        milestone = self.step // self.save_and_sample_every
                        self.ema.ema_model.eval()
                        with torch.inference_mode():

                            sample_vol = self.ema.ema_model.sample(cond[:self.num_samples, ...], batch_size=self.num_samples)
                            utils.save_image(cond[:self.num_samples, 0:1, self.image_size[0]//2, :, :], str(self.results_folder / f'condZ-{milestone}.png'))
                            self._save_slices(sample_vol, str(self.results_folder / f'sample-{milestone}'))
                            self._save_slices(data[:self.num_samples, ...], str(self.results_folder / f'gt-{milestone}'))
                        self.save(milestone)
                pbar.update(1)

        self.accelerator.print('training complete')
