"""Improved DDPM respacing và DDIM.

- Lịch nhiễu linear (beta_start=1e-4, beta_end=0.02) và cosine (s=0.008, clamp beta <= 0.999).
- Mọi hệ số diffusion được register_buffer ở fp32.
- Hỗ trợ respacing K bước cho DDPM (ví dụ DDPM 500 từ T=1000) theo Improved DDPM:
      new_beta_i = 1 - alpha_bar[t_i] / alpha_bar[t_{i-1}]
  với timestep truyền vào U-Net được ánh xạ về miền gốc [0, T-1].
- Hỗ trợ DDIM với tham số eta (eta=0 tất định hoàn toàn từ x_T).
- Ảnh train thuộc [-1, 1]; ảnh trả về từ các hàm sample_* thuộc [0, 1].
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def make_beta_schedule(
    schedule: str = "linear",
    timesteps: int = 1000,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
    cosine_s: float = 0.008,
) -> torch.Tensor:
    """Tạo dãy beta (float64) có độ dài `timesteps`."""
    if timesteps <= 0:
        raise ValueError(f"timesteps phải > 0, nhận {timesteps}")
    if schedule == "linear":
        if not (0.0 < beta_start < beta_end < 1.0):
            raise ValueError(f"beta_start/beta_end không hợp lệ: ({beta_start}, {beta_end})")
        return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)
    if schedule == "cosine":
        steps = timesteps + 1
        t = torch.linspace(0, timesteps, steps, dtype=torch.float64) / timesteps
        alphas_cumprod = torch.cos(((t + cosine_s) / (1.0 + cosine_s)) * (math.pi * 0.5)) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clamp(betas, min=1e-8, max=0.999)
    raise ValueError(f"Lịch nhiễu không hợp lệ: {schedule!r}. Chọn 'linear' hoặc 'cosine'.")


def select_timesteps(num_timesteps: int, steps: int, device: torch.device | None = None) -> torch.Tensor:
    """Chọn `steps` mốc thời gian tăng dần nghiêm ngặt trong [0, num_timesteps - 1]."""
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise ValueError(f"steps phải là số nguyên dương, nhận {steps!r}")
    if steps <= 0 or steps > num_timesteps:
        raise ValueError(f"steps phải nằm trong [1, {num_timesteps}], nhận {steps}")
    if steps == num_timesteps:
        seq = torch.arange(num_timesteps, dtype=torch.long)
    elif steps == 1:
        seq = torch.tensor([num_timesteps - 1], dtype=torch.long)
    else:
        seq = torch.linspace(0, num_timesteps - 1, steps, dtype=torch.float64).round().to(torch.long)
    return seq.to(device=device) if device is not None else seq


def _compute_schedule_tensors(betas_f64: torch.Tensor) -> dict[str, torch.Tensor]:
    """Tính đầy đủ các hệ số forward/posterior từ vector `betas` (float64) và trả về fp32."""
    betas = betas_f64.to(torch.float64)
    alphas = 1.0 - betas
    alpha_cumprod = torch.cumprod(alphas, dim=0)
    alpha_cumprod_prev = torch.cat(
        [torch.ones(1, dtype=torch.float64, device=betas.device), alpha_cumprod[:-1]], dim=0
    )
    sqrt_alpha_cumprod = torch.sqrt(alpha_cumprod)
    sqrt_one_minus_alpha_cumprod = torch.sqrt(torch.clamp(1.0 - alpha_cumprod, min=1e-20))

    posterior_variance = betas * (1.0 - alpha_cumprod_prev) / torch.clamp(1.0 - alpha_cumprod, min=1e-20)
    if posterior_variance.numel() > 1:
        clipped_var = torch.cat([posterior_variance[1:2], posterior_variance[1:]], dim=0)
    else:
        clipped_var = posterior_variance
    posterior_log_variance = torch.log(torch.clamp(clipped_var, min=1e-20))
    posterior_mean_coef1 = betas * torch.sqrt(alpha_cumprod_prev) / torch.clamp(1.0 - alpha_cumprod, min=1e-20)
    posterior_mean_coef2 = (
        (1.0 - alpha_cumprod_prev) * torch.sqrt(alphas) / torch.clamp(1.0 - alpha_cumprod, min=1e-20)
    )

    return {
        "betas": betas.float(),
        "alphas": alphas.float(),
        "alpha_cumprod": alpha_cumprod.float(),
        "alpha_cumprod_prev": alpha_cumprod_prev.float(),
        "sqrt_alpha_cumprod": sqrt_alpha_cumprod.float(),
        "sqrt_one_minus_alpha_cumprod": sqrt_one_minus_alpha_cumprod.float(),
        "posterior_variance": posterior_variance.float(),
        "posterior_log_variance": posterior_log_variance.float(),
        "posterior_mean_coef1": posterior_mean_coef1.float(),
        "posterior_mean_coef2": posterior_mean_coef2.float(),
    }


def validate_sampler_args(sampler: str, steps: int, num_timesteps: int, eta: float = 0.0) -> None:
    if sampler not in ("ddpm", "ddim"):
        raise ValueError(f"sampler chỉ nhận 'ddpm' hoặc 'ddim', nhận {sampler!r}")
    select_timesteps(num_timesteps, steps)
    if not isinstance(eta, (int, float)) or isinstance(eta, bool) or math.isnan(eta) or eta < 0.0:
        raise ValueError(f"eta phải là số thực >= 0, nhận {eta!r}")


class GaussianDiffusion(nn.Module):
    """Quá trình khuếch tán thuận/ngược cho DDPM và DDIM."""

    BUFFER_NAMES = (
        "betas",
        "alphas",
        "alpha_cumprod",
        "alpha_cumprod_prev",
        "sqrt_alpha_cumprod",
        "sqrt_one_minus_alpha_cumprod",
        "posterior_variance",
        "posterior_log_variance",
        "posterior_mean_coef1",
        "posterior_mean_coef2",
    )

    def __init__(
        self,
        timesteps: int = 1000,
        noise_schedule: str = "linear",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        cosine_s: float = 0.008,
        prediction_type: str = "epsilon",
    ) -> None:
        super().__init__()
        if prediction_type != "epsilon":
            raise ValueError(f"Chỉ hỗ trợ prediction_type='epsilon', nhận {prediction_type!r}")

        self.num_timesteps = int(timesteps)
        self.noise_schedule = str(noise_schedule)
        self.beta_start = float(beta_start)
        self.beta_end = float(beta_end)
        self.cosine_s = float(cosine_s)
        self.prediction_type = prediction_type

        betas_f64 = make_beta_schedule(
            schedule=self.noise_schedule,
            timesteps=self.num_timesteps,
            beta_start=self.beta_start,
            beta_end=self.beta_end,
            cosine_s=self.cosine_s,
        )
        tensors = _compute_schedule_tensors(betas_f64)
        for name in self.BUFFER_NAMES:
            self.register_buffer(name, tensors[name], persistent=True)

    def get_config(self) -> dict[str, Any]:
        return {
            "timesteps": self.num_timesteps,
            "noise_schedule": self.noise_schedule,
            "beta_start": self.beta_start,
            "beta_end": self.beta_end,
            "cosine_s": self.cosine_s,
            "prediction_type": self.prediction_type,
        }

    def _apply(self, fn):
        """Giữ toàn bộ diffusion coefficients luôn ở fp32 ngay cả khi gọi .half()."""
        super()._apply(fn)
        for name in self.BUFFER_NAMES:
            buf = getattr(self, name, None)
            if buf is not None and buf.dtype != torch.float32:
                setattr(self, name, buf.float())
        return self

    @staticmethod
    def extract(a: torch.Tensor, t: torch.Tensor, x_shape: tuple[int, ...] | torch.Size) -> torch.Tensor:
        """Lấy hệ số tại chỉ số `t` (B,) và mở chiều về (B, 1, 1, 1) ở fp32."""
        b = t.shape[0]
        out = a.to(device=t.device, dtype=torch.float32).gather(0, t.long())
        return out.reshape(b, *((1,) * (len(x_shape) - 1)))

    def build_respaced_schedule(self, steps: int) -> dict[str, torch.Tensor]:
        """Tạo lịch nhiễu respaced theo Improved DDPM: new_beta_i = 1 - alpha_bar[t_i] / alpha_bar[t_prev]."""
        timestep_map = select_timesteps(self.num_timesteps, steps, device=self.alpha_cumprod.device)
        if steps == self.num_timesteps:
            sched = {name: getattr(self, name) for name in self.BUFFER_NAMES}
            sched["timestep_map"] = timestep_map
            return sched

        alpha_bar = self.alpha_cumprod.to(torch.float64)
        selected_alpha_bar = alpha_bar.gather(0, timestep_map)
        prev_alpha_bar = torch.cat(
            [torch.ones(1, dtype=torch.float64, device=alpha_bar.device), selected_alpha_bar[:-1]],
            dim=0,
        )
        new_betas = torch.clamp(1.0 - selected_alpha_bar / prev_alpha_bar, min=1e-8, max=0.999)
        sched = _compute_schedule_tensors(new_betas)
        sched["timestep_map"] = timestep_map
        return sched

    def _get_coef(self, name: str, schedule: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        if schedule is not None and name in schedule:
            return schedule[name]
        return getattr(self, name)

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Công thức đóng q(x_t | x_0) = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon."""
        x_start_f32 = x_start.float()
        if noise is None:
            noise = torch.randn(
                x_start_f32.shape,
                device=x_start_f32.device,
                dtype=torch.float32,
                generator=generator,
            )
        else:
            noise = noise.float()
        c1 = self.extract(self.sqrt_alpha_cumprod, t, x_start_f32.shape)
        c2 = self.extract(self.sqrt_one_minus_alpha_cumprod, t, x_start_f32.shape)
        return c1 * x_start_f32 + c2 * noise

    def predict_x0_from_noise(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
        schedule: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Ước lượng x_0 từ x_t và epsilon dự đoán."""
        x_t_f32 = x_t.float()
        noise_f32 = noise.float()
        sqrt_ab = self.extract(self._get_coef("sqrt_alpha_cumprod", schedule), t, x_t_f32.shape)
        sqrt_one_minus_ab = self.extract(
            self._get_coef("sqrt_one_minus_alpha_cumprod", schedule), t, x_t_f32.shape
        )
        return (x_t_f32 - sqrt_one_minus_ab * noise_f32) / torch.clamp(sqrt_ab, min=1e-12)

    def q_posterior(
        self,
        x_start: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        schedule: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tính q(x_{t-1} | x_t, x_0) = N(posterior_mean, posterior_variance)."""
        x_start_f32 = x_start.float()
        x_t_f32 = x_t.float()
        coef1 = self.extract(self._get_coef("posterior_mean_coef1", schedule), t, x_t_f32.shape)
        coef2 = self.extract(self._get_coef("posterior_mean_coef2", schedule), t, x_t_f32.shape)
        posterior_mean = coef1 * x_start_f32 + coef2 * x_t_f32
        posterior_var = self.extract(self._get_coef("posterior_variance", schedule), t, x_t_f32.shape)
        posterior_log_var = self.extract(
            self._get_coef("posterior_log_variance", schedule), t, x_t_f32.shape
        )
        return posterior_mean, posterior_var, posterior_log_var

    def p_mean_variance(
        self,
        unet: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        clip_denoised: bool = True,
        schedule: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Tính trung bình và phương sai của bước khử nhiễu p_theta(x_{t-1} | x_t)."""
        if schedule is not None and "timestep_map" in schedule:
            model_t = schedule["timestep_map"].to(device=t.device).gather(0, t.long())
        else:
            model_t = t.long()

        pred_noise = unet(x_t, model_t).float()
        pred_x0 = self.predict_x0_from_noise(x_t, t, pred_noise, schedule=schedule)
        if clip_denoised:
            pred_x0 = pred_x0.clamp(-1.0, 1.0)
        mean, var, log_var = self.q_posterior(pred_x0, x_t, t, schedule=schedule)
        return {
            "mean": mean,
            "variance": var,
            "log_variance": log_var,
            "pred_x0": pred_x0,
            "pred_noise": pred_noise,
        }

    def p_sample(
        self,
        unet: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        generator: torch.Generator | None = None,
        clip_denoised: bool = True,
        schedule: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Thực hiện một bước lấy mẫu ngược DDPM từ x_t sang x_{t-1}."""
        out = self.p_mean_variance(unet, x_t, t, clip_denoised=clip_denoised, schedule=schedule)
        noise = torch.randn(
            x_t.shape,
            device=x_t.device,
            dtype=torch.float32,
            generator=generator,
        )
        nonzero_mask = (t != 0).float().reshape(x_t.shape[0], *((1,) * (x_t.ndim - 1)))
        return out["mean"] + nonzero_mask * torch.exp(0.5 * out["log_variance"]) * noise

    def training_loss(
        self,
        unet: nn.Module,
        x_start: torch.Tensor,
        t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Loss đơn giản L_simple = MSE(epsilon, epsilon_theta(x_t, t)) với 1 lần gọi U-Net."""
        b = x_start.shape[0]
        device = x_start.device
        if t is None:
            t = torch.randint(0, self.num_timesteps, (b,), device=device, generator=generator, dtype=torch.long)
        else:
            t = t.to(device=device, dtype=torch.long)
        if noise is None:
            noise = torch.randn(x_start.shape, device=device, dtype=torch.float32, generator=generator)
        else:
            noise = noise.to(device=device, dtype=torch.float32)

        x_t = self.q_sample(x_start.float(), t, noise=noise)
        pred_noise = unet(x_t, t)
        return F.mse_loss(pred_noise.float(), noise)

    @staticmethod
    def _to_unit_range(x: torch.Tensor) -> torch.Tensor:
        """Đổi tensor từ miền [-1, 1] về [0, 1] và clamp an toàn."""
        return ((x.float() + 1.0) * 0.5).clamp(0.0, 1.0)

    @torch.no_grad()
    def sample_ddpm(
        self,
        unet: nn.Module,
        shape: tuple[int, int, int, int],
        steps: int | None = None,
        generator: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
        clip_denoised: bool = True,
        return_trajectory: bool = False,
        trajectory_steps: int = 8,
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[int, torch.Tensor]]]:
        """Sinh ảnh bằng DDPM (hỗ trợ respacing khi `steps < T`)."""
        num_steps = self.num_timesteps if steps is None else int(steps)
        validate_sampler_args("ddpm", num_steps, self.num_timesteps)
        device = self.alpha_cumprod.device

        if noise is None:
            x = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
        else:
            if tuple(noise.shape) != tuple(shape):
                raise ValueError(f"Shape của noise {tuple(noise.shape)} khác {tuple(shape)}")
            x = noise.to(device=device, dtype=torch.float32)

        schedule = self.build_respaced_schedule(num_steps)
        timestep_map = schedule["timestep_map"]
        capture_indices = set(
            torch.linspace(num_steps - 1, 0, min(trajectory_steps, num_steps)).round().to(torch.long).tolist()
        )
        trajectory: list[tuple[int, torch.Tensor]] = []
        if return_trajectory:
            trajectory.append((int(timestep_map[-1].item()), self._to_unit_range(x).cpu()))

        b = shape[0]
        for idx in reversed(range(num_steps)):
            t_idx = torch.full((b,), idx, device=device, dtype=torch.long)
            x = self.p_sample(
                unet,
                x,
                t_idx,
                generator=generator,
                clip_denoised=clip_denoised,
                schedule=schedule,
            )
            if return_trajectory and idx in capture_indices:
                orig_t = int(timestep_map[idx].item())
                trajectory.append((orig_t, self._to_unit_range(x).cpu()))

        images = self._to_unit_range(x)
        if return_trajectory:
            return images, trajectory
        return images

    @torch.no_grad()
    def sample_ddim(
        self,
        unet: nn.Module,
        shape: tuple[int, int, int, int],
        steps: int = 100,
        eta: float = 0.0,
        generator: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
        clip_denoised: bool = True,
        return_trajectory: bool = False,
        trajectory_steps: int = 8,
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[int, torch.Tensor]]]:
        """Sinh ảnh bằng DDIM (Song et al., 2020). Khi eta=0, hoàn toàn tất định từ x_T."""
        validate_sampler_args("ddim", steps, self.num_timesteps, eta=eta)
        device = self.alpha_cumprod.device

        if noise is None:
            x = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
        else:
            if tuple(noise.shape) != tuple(shape):
                raise ValueError(f"Shape của noise {tuple(noise.shape)} khác {tuple(shape)}")
            x = noise.to(device=device, dtype=torch.float32)

        t_seq = select_timesteps(self.num_timesteps, steps, device=device)
        capture_indices = set(
            torch.linspace(steps - 1, 0, min(trajectory_steps, steps)).round().to(torch.long).tolist()
        )
        trajectory: list[tuple[int, torch.Tensor]] = []
        if return_trajectory:
            trajectory.append((int(t_seq[-1].item()), self._to_unit_range(x).cpu()))

        b = shape[0]
        for idx in reversed(range(steps)):
            t_cur = int(t_seq[idx].item())
            t_batch = torch.full((b,), t_cur, device=device, dtype=torch.long)

            alpha_bar_t = self.alpha_cumprod[t_cur].float()
            if idx > 0:
                t_prev = int(t_seq[idx - 1].item())
                alpha_bar_prev = self.alpha_cumprod[t_prev].float()
            else:
                alpha_bar_prev = torch.ones((), device=device, dtype=torch.float32)

            pred_noise = unet(x, t_batch).float()
            sqrt_ab_t = torch.sqrt(alpha_bar_t)
            sqrt_one_minus_ab_t = torch.sqrt(torch.clamp(1.0 - alpha_bar_t, min=1e-12))
            pred_x0 = (x - sqrt_one_minus_ab_t * pred_noise) / torch.clamp(sqrt_ab_t, min=1e-12)
            if clip_denoised:
                pred_x0 = pred_x0.clamp(-1.0, 1.0)

            eps_hat = (x - sqrt_ab_t * pred_x0) / sqrt_one_minus_ab_t

            if eta > 0.0 and idx > 0:
                sigma_sq = (
                    (eta**2)
                    * ((1.0 - alpha_bar_prev) / torch.clamp(1.0 - alpha_bar_t, min=1e-12))
                    * torch.clamp(1.0 - alpha_bar_t / torch.clamp(alpha_bar_prev, min=1e-12), min=0.0)
                )
                sigma = torch.sqrt(torch.clamp(sigma_sq, min=0.0))
            else:
                sigma_sq = torch.zeros((), device=device, dtype=torch.float32)
                sigma = torch.zeros((), device=device, dtype=torch.float32)

            dir_xt_coef = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma_sq, min=0.0))
            x = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt_coef * eps_hat
            if float(sigma.item()) > 0.0:
                z = torch.randn(x.shape, device=device, dtype=torch.float32, generator=generator)
                x = x + sigma * z

            if return_trajectory and idx in capture_indices:
                trajectory.append((t_cur, self._to_unit_range(x).cpu()))

        images = self._to_unit_range(x)
        if return_trajectory:
            return images, trajectory
        return images

    @torch.no_grad()
    def sample_from_noise(
        self,
        unet: nn.Module,
        noise: torch.Tensor,
        sampler: str = "ddim",
        steps: int = 100,
        eta: float = 0.0,
        generator: torch.Generator | None = None,
        clip_denoised: bool = True,
        return_trajectory: bool = False,
        trajectory_steps: int = 8,
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[int, torch.Tensor]]]:
        """Khử nhiễu từ một tensor nhiễu khởi tạo `noise` (B, C, H, W) đã cho trước."""
        if noise.ndim != 4:
            raise ValueError(f"noise phải có 4 chiều (B, C, H, W), nhận shape {tuple(noise.shape)}")
        validate_sampler_args(sampler, steps, self.num_timesteps, eta=eta)
        shape = (noise.shape[0], noise.shape[1], noise.shape[2], noise.shape[3])
        if sampler == "ddim":
            return self.sample_ddim(
                unet=unet,
                shape=shape,
                steps=steps,
                eta=eta,
                generator=generator,
                noise=noise,
                clip_denoised=clip_denoised,
                return_trajectory=return_trajectory,
                trajectory_steps=trajectory_steps,
            )
        return self.sample_ddpm(
            unet=unet,
            shape=shape,
            steps=steps,
            generator=generator,
            noise=noise,
            clip_denoised=clip_denoised,
            return_trajectory=return_trajectory,
            trajectory_steps=trajectory_steps,
        )
