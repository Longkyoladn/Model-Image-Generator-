"""Standalone interpolation study; does not change the legacy renderers.

All image tensors exposed by this module use [0, 1]. Only raw VAE/DCGAN
decoder/generator outputs are mapped from [-1, 1], exactly once.
"""

from __future__ import annotations

import csv
import json
import math
import platform
import time
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn.functional as F

from evaluation.interpolation import linear_interpolate, slerp
from scripts.render_samples import save_grid

METHODS = ("slerp", "lerp", "normalized_lerp")


def _positive_int(value: int, name: str, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


def _validate_endpoints(z1: torch.Tensor, z2: torch.Tensor, steps: int) -> None:
    _positive_int(steps, "steps", 2)
    if z1.shape != z2.shape or z1.numel() == 0:
        raise ValueError("Endpoints must have the same nonempty shape.")
    if z1.device != z2.device or z1.dtype != z2.dtype:
        raise ValueError("Endpoints must have the same device and dtype.")
    if not z1.is_floating_point() or not torch.isfinite(z1).all() or not torch.isfinite(z2).all():
        raise ValueError("Endpoints must be finite floating-point tensors.")


def normalized_lerp(z1: torch.Tensor, z2: torch.Tensor, steps: int = 10) -> torch.Tensor:
    """Variance-normalized LERP, not unit-norm normalization.

    z(a) = ((1-a)*z1 + a*z2) / sqrt((1-a)**2 + a**2).
    Gaussian marginals are preserved only for independent N(0, I) endpoints;
    this is not a claim about encoded VAE posterior means or image quality.
    """
    _validate_endpoints(z1, z2, steps)
    # Accumulate low-precision inputs in fp32; preserve fp64 inputs.
    dtype = torch.float64 if z1.dtype == torch.float64 else torch.float32
    alpha = torch.linspace(0, 1, steps, device=z1.device, dtype=dtype)
    alpha = alpha.reshape((steps,) + (1,) * z1.ndim)
    result = ((1 - alpha) * z1.to(dtype) + alpha * z2.to(dtype))
    result = result / torch.sqrt((1 - alpha).square() + alpha.square())
    return result.to(z1.dtype)


def interpolate_path(z1: torch.Tensor, z2: torch.Tensor, steps: int, method: str) -> torch.Tensor:
    """Use the existing shared LERP/SLERP without changing their behavior."""
    _validate_endpoints(z1, z2, steps)
    functions = {"slerp": slerp, "lerp": linear_interpolate, "normalized_lerp": normalized_lerp}
    if method not in functions:
        raise ValueError(f"Unknown method {method!r}; choose from {METHODS}.")
    result = functions[method](z1, z2, steps=steps)
    if not torch.isfinite(result).all():
        raise ValueError(f"{method} produced nonfinite values.")
    return result


@torch.inference_mode()
def decode_study_batch(model, latents: torch.Tensor, sampling_steps: int = 100) -> torch.Tensor:
    """Explicit range contract for supported project models, study-only."""
    if model.name == "vae":
        raw = model.decoder(latents)
    elif model.name == "dcgan":
        raw = model.generator(latents)
    elif model.name == "ddpm":
        _positive_int(sampling_steps, "sampling_steps", 2)
        # eta=0 consumes no stochastic step noise. Reset the generator for
        # every call as an additional guard against per-method seed drift.
        raw = model.sample_from_noise(
            latents, sampler="ddim", steps=sampling_steps, eta=0.0,
            generator=model.make_generator(0), return_trajectory=False,
        )
    else:
        raise ValueError("Study supports only vae, dcgan and ddpm.")
    if not isinstance(raw, torch.Tensor) or raw.ndim != 4 or raw.shape[0] != latents.shape[0]:
        raise ValueError("Decoder must return an (N, C, H, W) tensor.")
    if not raw.is_floating_point() or not torch.isfinite(raw).all():
        raise ValueError("Decoder returned nonfinite or non-floating-point images.")
    lower = 0.0 if model.name == "ddpm" else -1.0
    if raw.min() < lower - 1e-5 or raw.max() > 1.0 + 1e-5:
        raise ValueError(f"{model.name} output violates its [{lower}, 1] contract.")
    # Do NOT infer the range from raw.min(): a Tanh batch can be all positive.
    images = raw if model.name == "ddpm" else (raw + 1.0) / 2.0
    return images.float().clamp(0, 1)


class LPIPSDistance:
    """Adjacent/endpoint LPIPS, not random-pair diversity.

    Grayscale is repeated to RGB. Images are resized to 64x64 by default to
    support AlexNet on the project's 32x32 datasets, then mapped to [-1, 1].
    Construction may download pretrained weights; never constructed on import.
    """

    def __init__(self, device: str | torch.device, batch_size: int = 8, image_size: int = 64):
        _positive_int(batch_size, "batch_size")
        _positive_int(image_size, "image_size", 64)
        import lpips

        self.device = torch.device(device)
        self.batch_size = batch_size
        self.image_size = image_size
        self.network = lpips.LPIPS(net="alex").to(self.device).eval()
        self.network.requires_grad_(False)
        self.metadata = {
            "name": "lpips", "net": "alex", "version": version("lpips"),
            "torchvision_version": version("torchvision"),
            "image_size": image_size, "resize": "bilinear, align_corners=False",
            "grayscale": "repeat to RGB", "input_range": "explicit [0,1] -> [-1,1]",
        }

    def _prepare(self, images: torch.Tensor) -> torch.Tensor:
        images = images.to(self.device, dtype=torch.float32)
        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)
        if images.shape[1] != 3:
            raise ValueError("LPIPS requires one or three image channels.")
        images = F.interpolate(
            images, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False,
        )
        return images * 2 - 1

    @torch.inference_mode()
    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if a.shape != b.shape or a.ndim != 4 or a.shape[0] == 0:
            raise ValueError("LPIPS requires matching nonempty image batches.")
        distances = []
        for start in range(0, len(a), self.batch_size):
            x = self._prepare(a[start:start + self.batch_size])
            y = self._prepare(b[start:start + self.batch_size])
            distances.append(self.network(x, y).flatten().cpu())
        return torch.cat(distances)


def _distances(distance, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    values = distance(a, b).detach().float().cpu().flatten()
    if values.numel() != len(a) or not torch.isfinite(values).all():
        raise ValueError("Perceptual distance must return one finite value per pair.")
    return values


def path_metrics(
    latents: torch.Tensor,
    images: torch.Tensor,
    reference_endpoints: torch.Tensor,
    distance,
) -> tuple[dict, list[dict]]:
    """Metrics on unquantized [0,1] images, before PNG rendering."""
    if len(latents) < 2 or len(latents) != len(images):
        raise ValueError("A path needs at least two matching latent/image frames.")
    if reference_endpoints.shape != images[[0, -1]].shape:
        raise ValueError("Reference endpoints must match the first and last images.")
    adjacent = _distances(distance, images[:-1], images[1:])
    endpoint = _distances(distance, images[:1], images[-1:])[0].item()
    norms = latents.detach().float().reshape(len(latents), -1).norm(dim=1).cpu()
    rms = norms / math.sqrt(latents[0].numel())
    errors = (images[[0, -1]].cpu() - reference_endpoints.cpu()).abs().flatten(1).amax(1)
    metrics = {
        "adjacent_lpips_mean": adjacent.mean().item(),
        "adjacent_lpips_std": adjacent.std(unbiased=False).item(),
        "adjacent_lpips_max": adjacent.max().item(),
        "lpips_path_length": adjacent.sum().item(),
        "endpoint_lpips": endpoint,
        "start_endpoint_max_abs_error": errors[0].item(),
        "end_endpoint_max_abs_error": errors[1].item(),
    }
    frames = [
        {
            "frame": i, "alpha": i / (len(latents) - 1),
            "latent_l2": norms[i].item(), "latent_rms": rms[i].item(),
            "lpips_to_next": adjacent[i].item() if i < len(adjacent) else None,
        }
        for i in range(len(latents))
    ]
    return metrics, frames


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _render_path(model, latents: torch.Tensor, sampling_steps: int, batch_size: int) -> torch.Tensor:
    return torch.cat([
        decode_study_batch(model, batch, sampling_steps).cpu()
        for batch in latents.split(batch_size)
    ])


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def evaluate_interpolation_study(
    model,
    output_dir: str | Path,
    seed_pairs=((42, 100), (123, 456), (2026, 2027)),
    interpolation_steps: int = 10,
    sampling_steps: int = 100,
    batch_size: int = 2,
    methods=METHODS,
    distance=None,
    provenance: dict | None = None,
) -> Path:
    """Evaluate one already-loaded checkpoint, using the same endpoints per method.

    output_dir must NOT exist: the study never overwrites old report outputs.
    `distance` is injectable for mock-only tests; default is pretrained LPIPS.
    No training, checkpoint writes or model loading happen here.
    """
    _positive_int(interpolation_steps, "interpolation_steps", 2)
    _positive_int(sampling_steps, "sampling_steps", 2)
    _positive_int(batch_size, "batch_size")
    methods = tuple(methods)
    if not methods or len(set(methods)) != len(methods) or any(m not in METHODS for m in methods):
        raise ValueError(f"Choose unique methods from {METHODS}.")
    seed_pairs = [tuple(pair) for pair in seed_pairs]
    if not seed_pairs or len(set(seed_pairs)) != len(seed_pairs):
        raise ValueError("Provide nonempty, unique seed pairs.")
    for pair in seed_pairs:
        if len(pair) != 2 or pair[0] == pair[1]:
            raise ValueError("Each pair must contain two different seeds.")
        if any(isinstance(s, bool) or not isinstance(s, int) or not 0 <= s < 2**63 for s in pair):
            raise ValueError("Seeds must be integers in [0, 2**63).")
    if model.name not in ("vae", "dcgan", "ddpm"):
        raise ValueError("Study supports only vae, dcgan and ddpm.")
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(f"Use a fresh study output directory: {output}")
    device = torch.device(model.device)
    shape = tuple(model.image_shape) if model.name == "ddpm" else (int(model.latent_dim),)
    if not shape or any(dim <= 0 for dim in shape):
        raise ValueError("Invalid model latent/noise shape.")
    distance = LPIPSDistance(device) if distance is None else distance
    model.eval()
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "schema_version": 1, "model": model.name, "endpoint_distribution": "prior N(0,I)",
        "seed_pairs": seed_pairs, "methods": methods, "grid_rows": methods,
        "interpolation_steps": interpolation_steps, "latent_shape": shape,
        "sampling": {"sampler": "ddim", "steps": sampling_steps, "eta": 0.0}
        if model.name == "ddpm" else {"sampler": "decoder/generator"},
        "batch_size": batch_size, "image_range": "[0,1]",
        "range_conversion": "DDPM already [0,1]; VAE/DCGAN raw Tanh -> (raw+1)/2",
        "distance": getattr(distance, "metadata", {"name": "custom; not necessarily LPIPS"}),
        "runtime": {
            "python": platform.python_version(), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
        "timing": "synchronized wall seconds; decode + range conversion + CPU transfer only; "
        "excludes endpoint reference render, interpolation, LPIPS, export and model load; "
        "reference endpoints rendered first (warm-up), not a throughput benchmark",
        "std": "population std (ddof=0); summary aggregates per-pair scalar metrics",
        "provenance": provenance or {},
    }
    _write_json(output / "study.json", metadata)
    all_metrics, all_frames = [], []
    for pair_index, (seed1, seed2) in enumerate(seed_pairs):
        endpoints = [
            torch.randn(
                shape, device=device, dtype=torch.float32,
                generator=torch.Generator(device=device).manual_seed(seed),
            )
            for seed in (seed1, seed2)
        ]
        references = _render_path(model, torch.stack(endpoints), sampling_steps, batch_size)
        rows, pair_metrics, pair_frames = [], [], []
        pair_dir = output / f"pair_{pair_index:03d}_{seed1}_{seed2}"
        pair_dir.mkdir()
        for method in methods:
            latents = interpolate_path(*endpoints, steps=interpolation_steps, method=method)
            _sync(device)
            started = time.perf_counter()
            images = _render_path(model, latents, sampling_steps, batch_size)
            _sync(device)
            elapsed = time.perf_counter() - started
            metrics, frames = path_metrics(latents, images, references, distance)
            identity = {"pair": pair_index, "seed_start": seed1, "seed_end": seed2, "method": method}
            record = {**identity, **metrics, "sampling_wall_seconds": elapsed}
            pair_metrics.append(record)
            all_metrics.append(record)
            pair_frames.extend({**identity, **frame} for frame in frames)
            rows.append(images)
        all_frames.extend(pair_frames)
        _write_json(pair_dir / "metrics.json", pair_metrics)
        _write_csv(pair_dir / "metrics.csv", pair_metrics)
        _write_csv(pair_dir / "frames.csv", pair_frames)
        save_grid(torch.cat(rows), pair_dir / "interpolation.png", nrow=interpolation_steps)
    summary = []
    metric_names = [key for key in all_metrics[0] if key not in ("pair", "seed_start", "seed_end", "method")]
    for method in methods:
        records = [record for record in all_metrics if record["method"] == method]
        for metric in metric_names:
            values = torch.tensor([record[metric] for record in records], dtype=torch.float64)
            summary.append({
                "method": method, "metric": metric, "pairs": len(records),
                "mean": values.mean().item(), "std": values.std(unbiased=False).item(),
                "min": values.min().item(), "max": values.max().item(),
            })
    _write_csv(output / "metrics.csv", all_metrics)
    _write_csv(output / "frames.csv", all_frames)
    _write_json(output / "summary.json", summary)
    _write_csv(output / "summary.csv", summary)
    return output
