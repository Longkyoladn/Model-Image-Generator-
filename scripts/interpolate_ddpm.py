"""Latent Interpolation cho DDPM bằng SLERP/LERP trên nhiễu khởi tạo x_T.

Tuân thủ evaluation/interpolation_spec.md (mục 3.3 & 4) và TASK_ASSIGNMENT.md (mục 3.3, 4.2):
- Hai đầu mút x_T^(1) và x_T^(2) sinh từ seed=42 và seed=100.
- Nội suy cầu SLERP 10 bước trên không gian nhiễu Gaussian.
- Khử nhiễu tất định bằng model.sample_from_noise(..., sampler="ddim", steps=100, eta=0.0).
- Xuất ảnh lưới nrow=10 qua save_grid của scripts/render_samples.py tại:
  outputs/figures/<dataset>/ddpm__<run_name>[__<label>]/interpolation.png
- method="both": hàng 1 SLERP, hàng 2 LERP, dùng chung hai đầu mút.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

from scripts.render_samples import figure_dir, save_grid  # noqa: E402
from src.interface import load_model  # noqa: E402
from src.models.ddpm.model import DDPMModel  # noqa: E402


def slerp_noise(
    z1: torch.Tensor,
    z2: torch.Tensor,
    steps: int = 10,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Nội suy cầu SLERP đúng công thức mục 2.2 của evaluation/interpolation_spec.md."""
    if steps < 2:
        raise ValueError(f"interpolation_steps phải >= 2, nhận {steps}")
    if z1.shape != z2.shape:
        raise ValueError(f"Shape của z1 {tuple(z1.shape)} và z2 {tuple(z2.shape)} phải giống nhau.")

    single_shape = z1.shape[1:] if z1.ndim == 4 and z1.shape[0] == 1 else z1.shape
    v1 = z1.reshape(-1).float()
    v2 = z2.reshape(-1).float()

    n1 = torch.linalg.vector_norm(v1)
    n2 = torch.linalg.vector_norm(v2)
    cos_omega = torch.clamp(torch.dot(v1, v2) / torch.clamp(n1 * n2, min=eps), -1.0, 1.0)
    omega = torch.acos(cos_omega)
    sin_omega = torch.sin(omega)

    alphas = torch.linspace(0.0, 1.0, steps, device=z1.device, dtype=torch.float32)
    if float(omega.abs().item()) < eps or float(sin_omega.abs().item()) < eps:
        interp = (1.0 - alphas[:, None]) * v1[None, :] + alphas[:, None] * v2[None, :]
    else:
        w1 = torch.sin((1.0 - alphas) * omega) / sin_omega
        w2 = torch.sin(alphas * omega) / sin_omega
        interp = w1[:, None] * v1[None, :] + w2[:, None] * v2[None, :]

    return interp.reshape(steps, *single_shape).to(dtype=torch.float32)


def lerp_noise(z1: torch.Tensor, z2: torch.Tensor, steps: int = 10) -> torch.Tensor:
    """Nội suy tuyến tính cùng shape và hai đầu mút với slerp_noise()."""
    if steps < 2:
        raise ValueError(f"interpolation_steps phải >= 2, nhận {steps}")
    if z1.shape != z2.shape:
        raise ValueError(f"Shape của z1 {tuple(z1.shape)} và z2 {tuple(z2.shape)} phải giống nhau.")

    single_shape = z1.shape[1:] if z1.ndim == 4 and z1.shape[0] == 1 else z1.shape
    alphas = torch.linspace(0.0, 1.0, steps, device=z1.device, dtype=torch.float32)
    v1 = z1.reshape(-1).float()
    v2 = z2.reshape(-1).float()
    interp = (1.0 - alphas[:, None]) * v1[None, :] + alphas[:, None] * v2[None, :]
    return interp.reshape(steps, *single_shape)


def render_interpolation(
    checkpoint: str | Path,
    dataset: str,
    run_name: str,
    label: str = "ddim100",
    seed_start: int = 42,
    seed_end: int = 100,
    interpolation_steps: int = 10,
    sampling_steps: int = 100,
    eta: float = 0.0,
    device: str = "cuda",
    figures_dir: str | Path = "outputs/figures",
    method: str = "slerp",
) -> Path:
    """Sinh SLERP, LERP hoặc cả hai (SLERP trên, LERP dưới) bằng DDIM tất định."""
    if method not in ("slerp", "lerp", "both"):
        raise ValueError(f"method phải là 'slerp', 'lerp' hoặc 'both', nhận {method!r}")
    if float(eta) != 0.0:
        raise ValueError("Nội suy DDPM yêu cầu DDIM eta=0 để đường chuyển tiếp tất định.")
    if interpolation_steps < 2:
        raise ValueError(f"interpolation_steps phải >= 2, nhận {interpolation_steps}")

    resolved_device = device
    if resolved_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Yêu cầu device='cuda' nhưng máy hiện tại không có CUDA GPU.")

    model = load_model("ddpm", str(checkpoint), resolved_device)
    assert isinstance(model, DDPMModel)

    with torch.inference_mode():
        g1 = model.make_generator(int(seed_start))
        g2 = model.make_generator(int(seed_end))
        z1 = torch.randn((1, *model.image_shape), generator=g1, device=model.device, dtype=torch.float32)
        z2 = torch.randn((1, *model.image_shape), generator=g2, device=model.device, dtype=torch.float32)

        methods = ("slerp", "lerp") if method == "both" else (method,)
        rows = []
        for chosen_method in methods:
            interpolate = slerp_noise if chosen_method == "slerp" else lerp_noise
            noises = interpolate(z1, z2, steps=int(interpolation_steps))
            gen_step = model.make_generator(int(seed_start) + 10_000_000)
            images = model.sample_from_noise(
                noises,
                sampler="ddim",
                steps=int(sampling_steps),
                eta=0.0,
                generator=gen_step,
                return_trajectory=False,
            )
            assert isinstance(images, torch.Tensor)
            # Giải mã từng hàng riêng, chuyển kết quả về CPU để giảm VRAM.
            rows.append(images.cpu())
        images = torch.cat(rows, dim=0)

    out_path = figure_dir(figures_dir, dataset, "ddpm", run_name, label) / "interpolation.png"
    return save_grid(images, out_path, nrow=int(interpolation_steps))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sinh ảnh nội suy SLERP/LERP x_T cho DDPM bằng DDIM.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", required=True, choices=["fashion_mnist", "cifar10", "celeba"])
    p.add_argument("--run-name", "--run_name", dest="run_name", required=True)
    p.add_argument("--label", default="ddim100")
    p.add_argument("--seed-start", "--seed_start", dest="seed_start", type=int, default=42)
    p.add_argument("--seed-end", "--seed_end", dest="seed_end", type=int, default=100)
    p.add_argument("--interpolation-steps", "--interpolation_steps", dest="interpolation_steps", type=int, default=10)
    p.add_argument("--sampling-steps", "--sampling_steps", dest="sampling_steps", type=int, default=100)
    p.add_argument("--eta", type=float, default=0.0)
    p.add_argument("--method", choices=["slerp", "lerp", "both"], default="slerp")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--figures-dir", "--figures_dir", dest="figures_dir", default="outputs/figures")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = render_interpolation(
        checkpoint=args.checkpoint,
        dataset=args.dataset,
        run_name=args.run_name,
        label=args.label,
        seed_start=args.seed_start,
        seed_end=args.seed_end,
        interpolation_steps=args.interpolation_steps,
        sampling_steps=args.sampling_steps,
        eta=args.eta,
        device=args.device,
        figures_dir=args.figures_dir,
        method=args.method,
    )
    print(f"Đã ghi ảnh nội suy DDPM tại {out}")


if __name__ == "__main__":
    main()
