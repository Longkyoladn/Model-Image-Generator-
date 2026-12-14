"""Lớp mô hình DDPM tuân thủ GenerativeModel trong src/interface.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.interface import GenerativeModel
from src.models.ddpm.diffusion import GaussianDiffusion, validate_sampler_args
from src.models.ddpm.unet import UNet


class DDPMModel(GenerativeModel):
    """Mô hình DDPM unconditional hỗ trợ lấy mẫu bằng DDIM và DDPM (có respacing)."""

    name: str = "ddpm"

    def __init__(
        self,
        unet: nn.Module,
        diffusion: GaussianDiffusion,
        image_shape: tuple[int, int, int],
        train_unet: nn.Module | None = None,
        default_sampler: str = "ddim",
        default_steps: int = 100,
        default_eta: float = 0.0,
    ) -> None:
        if len(image_shape) != 3:
            raise ValueError(f"image_shape phải là (C, H, W), nhận {image_shape!r}")
        self.name = "ddpm"
        self.image_shape = (int(image_shape[0]), int(image_shape[1]), int(image_shape[2]))
        self.unet = unet
        self.train_unet = train_unet if train_unet is not None else unet
        self.diffusion = diffusion
        self.default_sampler = str(default_sampler)
        self.default_steps = int(default_steps)
        self.default_eta = float(default_eta)

    def sampling_modules(self) -> dict[str, nn.Module]:
        return {"unet": self.unet}

    def training_modules(self) -> dict[str, nn.Module]:
        return {"unet": self.train_unet}

    def to(self, device: str | torch.device) -> "DDPMModel":
        dev = torch.device(device)
        self.unet.to(dev)
        if self.train_unet is not self.unet:
            self.train_unet.to(dev)
        self.diffusion.to(dev)
        return self

    def eval(self) -> "DDPMModel":
        self.unet.eval()
        return self

    def forward_passes_per_image(self, **kwargs: Any) -> int:
        sampler = str(kwargs.get("sampler", self.default_sampler))
        steps = kwargs.get("steps", self.default_steps)
        eta = float(kwargs.get("eta", self.default_eta))
        validate_sampler_args(sampler, steps, self.diffusion.num_timesteps, eta=eta)
        return int(steps)

    def example_inputs(self) -> dict[str, tuple[torch.Tensor, ...]]:
        dev = self.device
        x = torch.zeros(1, *self.image_shape, device=dev, dtype=torch.float32)
        t = torch.zeros(1, device=dev, dtype=torch.long)
        return {"unet": (x, t)}

    @torch.no_grad()
    def sample_from_noise(
        self,
        noise: torch.Tensor,
        sampler: str | None = None,
        steps: int | None = None,
        eta: float | None = None,
        generator: torch.Generator | None = None,
        clip_denoised: bool = True,
        return_trajectory: bool = False,
        trajectory_steps: int = 8,
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[int, torch.Tensor]]]:
        """Khử nhiễu từ initial noise `x_T` (n, C, H, W) bằng U-Net sampling (ưu tiên EMA)."""
        chosen_sampler = self.default_sampler if sampler is None else str(sampler)
        chosen_steps = self.default_steps if steps is None else steps
        chosen_eta = self.default_eta if eta is None else float(eta)
        validate_sampler_args(chosen_sampler, chosen_steps, self.diffusion.num_timesteps, eta=chosen_eta)

        expected_c, expected_h, expected_w = self.image_shape
        if noise.ndim != 4 or tuple(noise.shape[1:]) != (expected_c, expected_h, expected_w):
            raise ValueError(
                f"noise phải có shape (n, {expected_c}, {expected_h}, {expected_w}), nhận {tuple(noise.shape)}"
            )

        was_training = self.unet.training
        self.unet.eval()
        try:
            self.diffusion.to(self.device)
            noise_dev = noise.to(device=self.device, dtype=torch.float32)
            out = self.diffusion.sample_from_noise(
                unet=self.unet,
                noise=noise_dev,
                sampler=chosen_sampler,
                steps=int(chosen_steps),
                eta=chosen_eta,
                generator=generator,
                clip_denoised=clip_denoised,
                return_trajectory=return_trajectory,
                trajectory_steps=trajectory_steps,
            )
        finally:
            if was_training:
                self.unet.train()
        return out

    @torch.no_grad()
    def sample(
        self,
        n: int,
        seed: int | None = None,
        sampler: str | None = None,
        steps: int | None = None,
        eta: float = 0.0,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Sinh `n` ảnh float trong [0, 1] trên `self.device`."""
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise ValueError(f"n phải là số nguyên dương, nhận {n!r}")
        if kwargs:
            unknown = sorted(kwargs.keys())
            raise ValueError(f"Tham số không hỗ trợ cho DDPM.sample(): {unknown}")

        chosen_sampler = self.default_sampler if sampler is None else str(sampler)
        chosen_steps = self.default_steps if steps is None else steps
        chosen_eta = float(eta)
        validate_sampler_args(chosen_sampler, chosen_steps, self.diffusion.num_timesteps, eta=chosen_eta)

        gen_xt = self.make_generator(seed)
        gen_step = self.make_generator(None if seed is None else int(seed) + 1_000_003)
        x_t = torch.randn(
            (n, *self.image_shape),
            generator=gen_xt,
            device=self.device,
            dtype=torch.float32,
        )
        images = self.sample_from_noise(
            x_t,
            sampler=chosen_sampler,
            steps=int(chosen_steps),
            eta=chosen_eta,
            generator=gen_step,
            return_trajectory=False,
        )
        assert isinstance(images, torch.Tensor)
        return images.to(device=self.device)


def load_model(checkpoint: str, device: str = "cpu") -> DDPMModel:
    """Nạp checkpoint DDPM lên `device`, ưu tiên trọng số EMA khi sinh ảnh."""
    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint DDPM: {ckpt_path}")

    dev = torch.device(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Checkpoint không hợp lệ (không phải dict): {ckpt_path}")
    if ckpt.get("model") != "ddpm":
        raise ValueError(f"Checkpoint {ckpt_path} có model={ckpt.get('model')!r}, cần 'ddpm'.")

    model_cfg = ckpt.get("model_config")
    diff_cfg = ckpt.get("diffusion_config")
    image_shape = ckpt.get("image_shape")
    if not isinstance(model_cfg, dict) or not isinstance(diff_cfg, dict) or not image_shape:
        raise ValueError(
            f"Checkpoint {ckpt_path} thiếu model_config, diffusion_config hoặc image_shape."
        )

    unet = UNet(**model_cfg)
    state_dict = ckpt.get("ema_state_dict") or ckpt.get("unet_state_dict")
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError(f"Checkpoint {ckpt_path} không có ema_state_dict hoặc unet_state_dict.")
    unet.load_state_dict(state_dict, strict=True)

    diffusion = GaussianDiffusion(**diff_cfg)
    sampling_cfg = (ckpt.get("resolved_config") or {}).get("sampling") or {}
    model = DDPMModel(
        unet=unet,
        diffusion=diffusion,
        image_shape=tuple(int(x) for x in image_shape),
        default_sampler=str(sampling_cfg.get("sampler", "ddim")),
        default_steps=int(sampling_cfg.get("steps", 100)),
        default_eta=float(sampling_cfg.get("eta", 0.0)),
    )
    return model.to(dev).eval()
