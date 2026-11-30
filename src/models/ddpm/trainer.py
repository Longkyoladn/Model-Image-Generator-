"""EMA, DDPMTrainer (kế thừa src.interface.Trainer), lưu/khôi phục checkpoint & RNG."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from configs.common import ROOT, normalize_config
from src.interface import Trainer
from src.models.ddpm.diffusion import GaussianDiffusion
from src.models.ddpm.model import DDPMModel
from src.models.ddpm.unet import UNet

CHECKPOINT_FORMAT_VERSION = 1


def resolve_config_path(config_path: str | Path) -> Path:
    """Tìm file YAML cấu hình DDPM tuyệt đối hoặc tương đối từ gốc repo."""
    p = Path(config_path)
    if p.is_file():
        return p.resolve()
    candidate = ROOT / p
    if candidate.is_file():
        return candidate.resolve()
    raise FileNotFoundError(f"Không tìm thấy file cấu hình DDPM: {config_path}")


def load_ddpm_config(config_path: str | Path) -> tuple[dict[str, Any], Path]:
    """Đọc và kiểm tra tính hợp lệ cơ bản của file YAML cấu hình DDPM."""
    resolved_path = resolve_config_path(config_path)
    cfg = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"File cấu hình DDPM phải là mapping YAML: {resolved_path}")
    for section in ("dataset", "model", "diffusion", "training"):
        if not isinstance(cfg.get(section), dict):
            raise ValueError(f"Config {resolved_path} thiếu mục bắt buộc '{section}'.")
    return cfg, resolved_path


class EMA:
    """Exponential Moving Average (decay mặc định 0.9999) giữ bản sao U-Net ở fp32."""

    def __init__(self, model: nn.Module, decay: float = 0.9999) -> None:
        if not (0.0 <= decay <= 1.0):
            raise ValueError(f"EMA decay phải nằm trong [0, 1], nhận {decay}")
        self.decay = float(decay)
        self.ema_model = copy.deepcopy(model).float().eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        self.num_updates: int = 0

    def to(self, device: str | torch.device) -> "EMA":
        self.ema_model.to(device)
        return self

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        one_minus = 1.0 - self.decay
        for ema_p, p in zip(self.ema_model.parameters(), model.parameters()):
            ema_p.mul_(self.decay).add_(p.detach().float(), alpha=one_minus)
        for ema_b, b in zip(self.ema_model.buffers(), model.buffers()):
            ema_b.copy_(b.detach())

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.ema_model.state_dict()

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.ema_model.load_state_dict(state_dict, strict=True)


def capture_rng_states() -> dict[str, Any]:
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().cpu(),
    }
    if torch.cuda.is_available():
        states["cuda"] = [s.cpu() for s in torch.cuda.get_rng_state_all()]
    return states


def restore_rng_states(states: dict[str, Any] | None) -> None:
    if not states:
        return
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch" in states and states["torch"] is not None:
        torch.set_rng_state(states["torch"].detach().cpu().to(torch.uint8))
    if "cuda" in states and states["cuda"] is not None and torch.cuda.is_available():
        cuda_states = [s.detach().cpu().to(torch.uint8) for s in states["cuda"]]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
        elif cuda_states:
            torch.cuda.set_rng_state(cuda_states[0])


class DDPMTrainer(Trainer):
    """Đối tượng huấn luyện DDPM tuân thủ src.interface.Trainer."""

    def __init__(
        self,
        config: dict[str, Any],
        device: str | torch.device = "cpu",
        config_path: str | None = None,
    ) -> None:
        self.full_config = copy.deepcopy(config)
        self.config_path = normalize_config(config_path) if config_path else None
        self.device = torch.device(device)

        ds_cfg = config["dataset"]
        m_cfg = config["model"]
        diff_cfg = config["diffusion"]
        tr_cfg = config["training"]
        samp_cfg = config.get("sampling") or {}

        self.dataset: str = str(ds_cfg["name"])
        raw_shape = ds_cfg["image_shape"]
        if len(raw_shape) != 3:
            raise ValueError(f"dataset.image_shape phải có 3 phần tử [C, H, W], nhận {raw_shape!r}")
        self.image_shape = (int(raw_shape[0]), int(raw_shape[1]), int(raw_shape[2]))

        self.batch_size = int(tr_cfg["batch_size"])
        if self.batch_size <= 0:
            raise ValueError(f"training.batch_size phải > 0, nhận {self.batch_size}")

        precision = str(tr_cfg.get("precision", "fp32")).lower()
        if precision not in ("fp32", "fp16"):
            raise ValueError(f"training.precision phải là 'fp32' hoặc 'fp16', nhận {precision!r}")
        self.precision = precision
        self.use_amp = self.precision == "fp16" and self.device.type == "cuda"
        self.num_gpus = 1

        self.seed = int(tr_cfg.get("seed", 42))
        self.learning_rate = float(tr_cfg["learning_rate"])
        betas_opt = tr_cfg.get("betas", [0.9, 0.999])
        self.adam_betas = (float(betas_opt[0]), float(betas_opt[1]))
        self.weight_decay = float(tr_cfg.get("weight_decay", 0.0))
        self.ema_decay = float(tr_cfg.get("ema_decay", 0.9999))
        self.grad_clip = float(tr_cfg.get("grad_clip", 1.0))

        self.unet_config = {
            "in_channels": int(m_cfg.get("in_channels", self.image_shape[0])),
            "out_channels": int(m_cfg.get("out_channels", self.image_shape[0])),
            "image_size": int(m_cfg.get("image_size", self.image_shape[1])),
            "base_channels": int(m_cfg["base_channels"]),
            "channel_mult": [int(x) for x in m_cfg["channel_mult"]],
            "num_res_blocks": int(m_cfg.get("num_res_blocks", 2)),
            "attention_resolutions": [int(x) for x in m_cfg.get("attention_resolutions", [16])],
            "dropout": float(m_cfg.get("dropout", 0.1)),
        }
        self.diffusion_config = {
            "timesteps": int(diff_cfg.get("timesteps", 1000)),
            "noise_schedule": str(diff_cfg.get("noise_schedule", "linear")),
            "beta_start": float(diff_cfg.get("beta_start", 1e-4)),
            "beta_end": float(diff_cfg.get("beta_end", 0.02)),
            "cosine_s": float(diff_cfg.get("cosine_s", 0.008)),
            "prediction_type": str(diff_cfg.get("prediction_type", "epsilon")),
        }

        self.unet = UNet(**self.unet_config).to(self.device)
        self.unet.train()
        self.ema = EMA(self.unet, decay=self.ema_decay).to(self.device)
        self.diffusion = GaussianDiffusion(**self.diffusion_config).to(self.device)

        opt_name = str(tr_cfg.get("optimizer", "adam")).lower()
        if opt_name != "adam":
            raise ValueError(f"Chỉ hỗ trợ optimizer='adam', nhận {opt_name!r}")
        self.optimizer = torch.optim.Adam(
            self.unet.parameters(),
            lr=self.learning_rate,
            betas=self.adam_betas,
            weight_decay=self.weight_decay,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.default_sampler = str(samp_cfg.get("sampler", "ddim"))
        self.default_steps = int(samp_cfg.get("steps", 100))
        self.default_eta = float(samp_cfg.get("eta", 0.0))

        self.global_step: int = 0
        self.epoch: int = 0
        self.train_seconds: float = 0.0
        self.last_loss: float = 0.0
        self.last_grad_norm: float = 0.0
        self.loss_ema: float | None = None
        self.hardware_seconds: dict[str, float] = {}
        self.curve: list[dict[str, Any]] = []
        self.overfit_subset: dict[str, Any] | None = None

    def build_model(self, use_ema: bool = True) -> DDPMModel:
        """Tạo đối tượng DDPMModel phục vụ lấy mẫu / kiểm tra contract ngay trong lúc train."""
        sampling_net = self.ema.ema_model if use_ema else self.unet
        model = DDPMModel(
            unet=sampling_net,
            diffusion=self.diffusion,
            image_shape=self.image_shape,
            train_unet=self.unet,
            default_sampler=self.default_sampler,
            default_steps=self.default_steps,
            default_eta=self.default_eta,
        )
        return model.eval()

    def train_step(self, images: torch.Tensor) -> None:
        """Thực hiện đúng 1 bước huấn luyện DDPM (1 forward U-Net + 1 backward + EMA update)."""
        self.unet.train()
        x_0 = images.to(device=self.device, dtype=torch.float32, non_blocking=True)
        b = x_0.shape[0]

        t = torch.randint(0, self.diffusion.num_timesteps, (b,), device=self.device, dtype=torch.long)
        noise = torch.randn(x_0.shape, device=self.device, dtype=torch.float32)
        x_t = self.diffusion.q_sample(x_0, t, noise=noise)

        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
            pred_noise = self.unet(x_t, t)
        loss = F.mse_loss(pred_noise.float(), noise)

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Loss không hữu hạn (loss={loss.item()}) tại global_step={self.global_step + 1}."
            )

        if self.use_amp:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            if self.grad_clip > 0.0:
                grad_norm_t = torch.nn.utils.clip_grad_norm_(self.unet.parameters(), self.grad_clip)
                grad_norm = float(grad_norm_t.detach().item())
            else:
                grad_norm = 0.0
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if self.grad_clip > 0.0:
                grad_norm_t = torch.nn.utils.clip_grad_norm_(self.unet.parameters(), self.grad_clip)
                grad_norm = float(grad_norm_t.detach().item())
            else:
                grad_norm = 0.0
            self.optimizer.step()

        self.ema.update(self.unet)
        self.global_step += 1

        loss_val = float(loss.detach().item())
        self.last_loss = loss_val
        self.last_grad_norm = grad_norm
        self.loss_ema = loss_val if self.loss_ema is None else (0.98 * self.loss_ema + 0.02 * loss_val)

    def checkpoint_payload(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "model": "ddpm",
            "dataset": self.dataset,
            "image_shape": list(self.image_shape),
            "model_config": self.unet.get_config(),
            "diffusion_config": self.diffusion.get_config(),
            "unet_state_dict": self.unet.state_dict(),
            "ema_state_dict": self.ema.state_dict(),
            "ema_num_updates": self.ema.num_updates,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "global_step": int(self.global_step),
            "epoch": int(self.epoch),
            "train_seconds": float(self.train_seconds),
            "config_path": self.config_path,
            "resolved_config": self.full_config,
            "seed": int(self.seed),
            "rng_states": capture_rng_states(),
            "loss_ema": self.loss_ema,
            "hardware_seconds": dict(self.hardware_seconds),
            "curve": copy.deepcopy(self.curve),
            "overfit_subset": copy.deepcopy(self.overfit_subset),
        }
        if extra:
            payload.update(extra)
        return payload

    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
        """Lưu checkpoint an toàn qua file tạm để tránh hỏng file nếu phiên bị ngắt."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        torch.save(self.checkpoint_payload(extra=extra), tmp)
        tmp.replace(out)
        return out

    def load_checkpoint(self, path: str | Path, restore_rng: bool = True) -> dict[str, Any]:
        """Khôi phục toàn bộ trạng thái huấn luyện để resume chính xác."""
        ckpt_path = Path(path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy checkpoint để resume: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ckpt.get("model") != "ddpm":
            raise ValueError(f"Checkpoint {ckpt_path} không phải mô hình DDPM.")

        self.unet.load_state_dict(ckpt["unet_state_dict"], strict=True)
        self.unet.to(self.device)

        self.ema.load_state_dict(ckpt["ema_state_dict"])
        self.ema.num_updates = int(ckpt.get("ema_num_updates", ckpt.get("global_step", 0)))
        self.ema.to(self.device)

        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        for state in self.optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(self.device)

        if "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"]:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])

        self.global_step = int(ckpt["global_step"])
        self.epoch = int(ckpt.get("epoch", 0))
        self.train_seconds = float(ckpt.get("train_seconds", 0.0))
        self.loss_ema = ckpt.get("loss_ema")
        self.hardware_seconds = {
            str(k): float(v) for k, v in (ckpt.get("hardware_seconds") or {}).items()
        }
        self.curve = list(ckpt.get("curve") or [])
        self.overfit_subset = ckpt.get("overfit_subset")

        if restore_rng:
            restore_rng_states(ckpt.get("rng_states"))
        return ckpt


def build_trainer(config: str, device: str = "cpu") -> DDPMTrainer:
    """Factory tạo DDPMTrainer từ đường dẫn file YAML cho evaluation/calibrate.py."""
    cfg_dict, resolved = load_ddpm_config(config)
    return DDPMTrainer(cfg_dict, device=device, config_path=normalize_config(str(resolved)))
