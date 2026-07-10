#%%
import argparse
import os
import re
import torch
import numpy as np
import gecatsim as xc

from denoising_diffusion_pytorch.schrodinger_bridge import (
    Distinguish_Unet3D,
    GaussianDiffusion3D,
    Trainer3D
)


def get_args():
    parser = argparse.ArgumentParser(description="3D Schrodinger Bridge Train/Test Script")

    # ==========================
    # mode
    # ==========================
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "test", "train_test"],
        help="运行模式: train / test / train_test"
    )

    # ==========================
    # device / gpu
    # ==========================
    parser.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES")
    parser.add_argument("--device", type=str, default="cuda", help="device")

    # ==========================
    # path
    # ==========================
    parser.add_argument("--train_data", type=str, required=True, help="")
    parser.add_argument("--train_results_folder", type=str, required=True, help="")

    parser.add_argument("--input_folder", type=str, default="", help="")
    parser.add_argument("--test_results_folder", type=str, default="", help="")

    # ==========================
    # model
    # ==========================
    parser.add_argument("--model_dim", type=int, default=64)
    parser.add_argument("--cond_dim", type=int, default=32)
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--cond_channels", type=int, default=3)
    parser.add_argument("--dim_mults", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--flash_attn", action="store_true", help="")

    # ==========================
    # diffusion
    # ==========================
    parser.add_argument("--patch_z", type=int, default=32)
    parser.add_argument("--patch_h", type=int, default=128)
    parser.add_argument("--patch_w", type=int, default=128)

    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--sampling_timesteps", type=int, default=10)
    parser.add_argument("--beta_max", type=float, default=0.3)

    # ==========================
    # train
    # ==========================
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--train_lr", type=float, default=8e-5)
    parser.add_argument("--train_num_steps", type=int, default=50000)
    parser.add_argument("--gradient_accumulate_every", type=int, default=8)
    parser.add_argument("--ema_decay", type=float, default=0.995)
    parser.add_argument("--amp", action="store_true", help="")
    parser.add_argument("--num_samples", type=int, default=4)
    parser.add_argument("--save_and_sample_every", type=int, default=1000)
    parser.add_argument("--position_encoding", action="store_true")

    # ==========================
    # checkpoint
    # ==========================
    parser.add_argument(
        "--load_step",
        type=int,
        default=-1,
        help=""
    )

    # ==========================
    # inference / test
    # ==========================
    parser.add_argument("--overlap_z", type=int, default=4)
    parser.add_argument("--overlap_h", type=int, default=32)
    parser.add_argument("--overlap_w", type=int, default=32)

    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--clip_min", type=float, default=-100)
    parser.add_argument("--clip_max", type=float, default=200)
    parser.add_argument("--norm_div", type=float, default=100.0)
    parser.add_argument("--gaussian_sigma_scale", type=float, default=0.2)

    args = parser.parse_args()
    return args


def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]


def make_3d_gaussian_weight(d, h, w, sigma_scale=0.125, eps=1e-6):
    z = np.linspace(-1, 1, d, dtype=np.float32)
    y = np.linspace(-1, 1, h, dtype=np.float32)
    x = np.linspace(-1, 1, w, dtype=np.float32)

    zz, yy, xx = np.meshgrid(z, y, x, indexing='ij')
    dist2 = zz**2 + yy**2 + xx**2

    sigma2 = sigma_scale ** 2
    weight = np.exp(-0.5 * dist2 / sigma2).astype(np.float32)

    weight = np.maximum(weight, eps)
    return weight


def get_scan_starts(length, patch, stride):


    if patch >= length:
        return [0]

    starts = list(range(0, length - patch + 1, stride))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


def build_model_and_diffusion(args):
    model = Distinguish_Unet3D(
        dim=args.model_dim,
        cond_dim=args.cond_dim,
        dim_mults=tuple(args.dim_mults),
        channels=args.channels,
        cond_channels=args.cond_channels,
        flash_attn=args.flash_attn
    )

    diffusion = GaussianDiffusion3D(
        model,
        image_size=(args.patch_z, args.patch_h, args.patch_w),
        timesteps=args.timesteps,
        sampling_timesteps=args.sampling_timesteps,
        beta_max=args.beta_max
    )
    return model, diffusion


def build_trainer(diffusion, args):
    trainer = Trainer3D(
        diffusion,
        args.train_data,
        train_batch_size=args.train_batch_size,
        train_lr=args.train_lr,
        train_num_steps=args.train_num_steps,
        gradient_accumulate_every=args.gradient_accumulate_every,
        ema_decay=args.ema_decay,
        amp=args.amp,
        results_folder=args.train_results_folder,
        original_image_size=(args.patch_z, args.image_size, args.image_size),
        num_samples=args.num_samples,
        save_and_sample_every=args.save_and_sample_every,
        position_encoding=args.position_encoding
    )
    return trainer


def run_train(trainer, args):
    print("\n================ TRAIN MODE ================\n")

    if args.load_step >= 0:
        print(f"[INFO] Loading checkpoint: {args.load_step}")
        trainer.load(args.load_step)

    trainer.train()


def run_test(diffusion, trainer, args):
    print("\n================ TEST MODE ================\n")

    if args.load_step >= 0:
        print(f"[INFO] Loading checkpoint: {args.load_step}")
        trainer.load(args.load_step)

    input_folder = args.input_folder
    results_folder = args.test_results_folder

    if not input_folder:
        raise ValueError("test  --input_folder")
    if not results_folder:
        raise ValueError("test  --test_results_folder")

    os.makedirs(results_folder, exist_ok=True)

    patch_size = (args.patch_z, args.patch_h, args.patch_w)
    overlap = (args.overlap_z, args.overlap_h, args.overlap_w)
    image_size = args.image_size
    clip_min, clip_max = args.clip_min, args.clip_max
    device = args.device
    sampling_timesteps = args.sampling_timesteps
    gaussian_sigma_scale = args.gaussian_sigma_scale
    norm_div = args.norm_div

    stride = tuple(p - o for p, o in zip(patch_size, overlap))

    assert len(patch_size) == 3
    assert len(overlap) == 3
    for i in range(3):
        assert patch_size[i] > 0, f"patch_size[{i}]  > 0"
        assert 0 <= overlap[i] < patch_size[i], f"overlap[{i}]  0 <= overlap < patch_size"

    print(f"patch_size = {patch_size}")
    print(f"overlap    = {overlap}")
    print(f"stride     = {stride}")
    print(f"input_folder = {input_folder}")
    print(f"results_folder = {results_folder}")

    raw_files = [f for f in os.listdir(input_folder) if f.endswith('.raw')]
    raw_files.sort(key=natural_sort_key)

    print(f"[INFO] Found {len(raw_files)} raw files.")

    x_coords = torch.linspace(0, 1, image_size, dtype=torch.float32)
    y_coords = torch.linspace(0, 1, image_size, dtype=torch.float32)
    gy_full, gx_full = torch.meshgrid(y_coords, x_coords, indexing='ij')

    for filename in raw_files:
        path = os.path.join(input_folder, filename)
        print(f"\n--> : {filename}")

        file_bytes = os.path.getsize(path)
        current_z = int(file_bytes // (image_size * image_size * 4))

        img_data = xc.rawread(path, [current_z, image_size, image_size], "float").astype(np.float32)

        HR_vol = np.clip(img_data, clip_min, clip_max).astype(np.float32)
        LR_vol = np.clip(img_data, clip_min, clip_max).astype(np.float32)

        HR_norm = HR_vol / norm_div
        LR_norm = LR_vol / norm_div

        recon_accum = np.zeros((current_z, image_size, image_size), dtype=np.float32)
        weight_accum = np.zeros((current_z, image_size, image_size), dtype=np.float32)

        z_starts = get_scan_starts(current_z, patch_size[0], stride[0])
        y_starts = get_scan_starts(image_size, patch_size[1], stride[1])
        x_starts = get_scan_starts(image_size, patch_size[2], stride[2])

        print(f"    current_z = {current_z}")
        print(f"    num z patches = {len(z_starts)}")
        print(f"    num y patches = {len(y_starts)}")
        print(f"    num x patches = {len(x_starts)}")

        for z in z_starts:
            z_e = min(z + patch_size[0], current_z)
            curr_d = z_e - z

            for y in y_starts:
                y_e = min(y + patch_size[1], image_size)
                curr_h = y_e - y

                for x in x_starts:
                    x_e = min(x + patch_size[2], image_size)
                    curr_w = x_e - x

                    print(f"    patch z:{z}-{z_e}, y:{y}-{y_e}, x:{x}-{x_e}")

                    p_lr = torch.from_numpy(
                        LR_norm[z:z_e, y:y_e, x:x_e]
                    ).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)

                    gx_patch_2d = gx_full[y:y_e, x:x_e]
                    gy_patch_2d = gy_full[y:y_e, x:x_e]

                    gx_p = gx_patch_2d.unsqueeze(0).unsqueeze(0).unsqueeze(2).repeat(1, 1, curr_d, 1, 1).to(device)
                    gy_p = gy_patch_2d.unsqueeze(0).unsqueeze(0).unsqueeze(2).repeat(1, 1, curr_d, 1, 1).to(device)

                    condition = torch.cat((p_lr, gx_p, gy_p), dim=1)

                    with torch.no_grad():
                        sampled_patch = diffusion.ita_func_ddim_sample(
                            condition,
                            ita_func=lambda step: 0,
                            sampling_timesteps=sampling_timesteps
                        )

                    res_np = sampled_patch[0, 0].detach().cpu().numpy().astype(np.float32)

                    patch_weight = make_3d_gaussian_weight(
                        curr_d, curr_h, curr_w,
                        sigma_scale=gaussian_sigma_scale
                    )

                    recon_accum[z:z_e, y:y_e, x:x_e] += res_np * patch_weight
                    weight_accum[z:z_e, y:y_e, x:x_e] += patch_weight

                    del p_lr, gx_p, gy_p, condition, sampled_patch, res_np
                    torch.cuda.empty_cache()

        recon_vol = recon_accum / np.maximum(weight_accum, 1e-8)
        recon_final = recon_vol * norm_div

        final_combined = np.stack([HR_vol, LR_vol, recon_final], axis=0).astype(np.float32)

        name_base = os.path.splitext(filename)[0]
        output_path = os.path.join(
            results_folder,
            f"Combined_{name_base}_3x{current_z}x{image_size}x{image_size}.raw"
        )

        xc.rawwrite(output_path, final_combined)
        print(f"--> save: {output_path}")

        del img_data, HR_vol, LR_vol, HR_norm, LR_norm
        del recon_accum, weight_accum, recon_vol, recon_final, final_combined
        torch.cuda.empty_cache()

    print("Done.")


if __name__ == '__main__':
    args = get_args()

    print("\n================ ARGS ================\n")
    for k, v in vars(args).items():
        print(f"{k}: {v}")
    print("\n======================================\n")

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    model, diffusion = build_model_and_diffusion(args)
    trainer = build_trainer(diffusion, args)

    if args.mode == "train":
        run_train(trainer, args)

    elif args.mode == "test":
        run_test(diffusion, trainer, args)

    elif args.mode == "train_test":
        run_train(trainer, args)
        run_test(diffusion, trainer, args)

    else:
        raise ValueError(f"Unknown mode: {args.mode}")
# %%