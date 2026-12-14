"""Sinh ảnh đánh giá theo lô cho DDPM (hỗ trợ DDIM100, DDPM500 và resume an toàn).

Tuân thủ mục 2.6, 4.0 của TASK_ASSIGNMENT.md:
- Lưu ảnh PNG uint8 = round(clamp(x, 0, 1) * 255) với tên 000000.png, 000001.png, ...
- Fashion-MNIST lưu mode "L"; CIFAR-10 và CelebA lưu mode "RGB"; không lưu JPEG.
- Đảm bảo 10.000 ảnh đầu tiên của bộ DDIM100 (50k) và DDPM500 (10k) có cùng initial noise x_T
  khi dùng cùng root seed (42), cùng batch_size và cùng checkpoint.
- Kiểm tra dãy file PNG liên tục trước khi resume và ghi sampling_manifest.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from src.interface import load_model  # noqa: E402
from src.models.ddpm.diffusion import validate_sampler_args  # noqa: E402
from src.models.ddpm.model import DDPMModel  # noqa: E402


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def encode_png_uint8(images: torch.Tensor) -> np.ndarray:
    """Chuyển tensor float (N, C, H, W) về mảng uint8 (N, H, W, C) theo round(clamp(x) * 255)."""
    clamped = images.detach().float().clamp(0.0, 1.0).cpu()
    return (clamped * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()


def save_png_batch(images: torch.Tensor, output_dir: Path, start_index: int) -> None:
    """Lưu một batch tensor ảnh ra các file PNG 000000.png, 000001.png, ..."""
    output_dir.mkdir(parents=True, exist_ok=True)
    arr = encode_png_uint8(images)
    channels = arr.shape[3]
    for offset in range(arr.shape[0]):
        idx = start_index + offset
        out_path = output_dir / f"{idx:06d}.png"
        if channels == 1:
            img = Image.fromarray(arr[offset, :, :, 0], mode="L")
        elif channels == 3:
            img = Image.fromarray(arr[offset], mode="RGB")
        else:
            raise ValueError(f"Số kênh ảnh không hỗ trợ khi lưu PNG: {channels}")
        img.save(out_path, format="PNG")


def _check_existing_pngs(output_dir: Path, num_samples: int, resume: bool) -> int:
    """Kiểm tra thư mục đích và trả về chỉ số bắt đầu sinh tiếp (`start_index`)."""
    if not output_dir.exists():
        return 0

    jpegs = list(output_dir.glob("*.jpg")) + list(output_dir.glob("*.jpeg"))
    if jpegs:
        raise RuntimeError(f"Thư mục {output_dir} chứa file JPEG không hợp lệ (mục 2.6): {jpegs[0]}")

    png_files = sorted(output_dir.glob("*.png"))
    manifest_path = output_dir / "sampling_manifest.json"

    if not resume:
        if png_files or manifest_path.exists():
            raise FileExistsError(
                f"Thư mục {output_dir} đã có dữ liệu ({len(png_files)} file PNG). "
                "Truyền resume=True / --resume để sinh tiếp hoặc chọn thư mục mới."
            )
        return 0

    expected_names = [f"{i:06d}.png" for i in range(len(png_files))]
    actual_names = [p.name for p in png_files]
    if actual_names != expected_names:
        for i, (exp, act) in enumerate(zip(expected_names, actual_names)):
            if exp != act:
                raise RuntimeError(
                    f"Chuỗi file PNG trong {output_dir} bị đứt quãng tại vị trí {i}: "
                    f"cần {exp}, thấy {act}. Không thể resume an toàn."
                )
        raise RuntimeError(f"Danh sách PNG trong {output_dir} không liên tục từ 000000.png.")

    if len(png_files) > num_samples:
        raise RuntimeError(
            f"Thư mục {output_dir} đã có {len(png_files)} ảnh > num_samples={num_samples}."
        )

    # Kiểm tra file cuối cùng đọc được bình thường (phòng trường hợp crash khi đang ghi file lẻ)
    if png_files:
        last_file = png_files[-1]
        try:
            with Image.open(last_file) as im:
                im.verify()
        except Exception as err:  # noqa: BLE001
            raise RuntimeError(f"File PNG cuối cùng {last_file} bị hỏng: {err}") from err

    return len(png_files)


def generate_samples(
    checkpoint: str | Path,
    num_samples: int = 50000,
    batch_size: int = 64,
    seed: int = 42,
    output_dir: str | Path = "outputs/samples/ddpm",
    device: str | None = None,
    sampler: str = "ddim",
    steps: int = 100,
    eta: float = 0.0,
    resume: bool = False,
) -> Path:
    """Sinh `num_samples` ảnh PNG chuẩn hoá từ checkpoint DDPM và ghi sampling_manifest.json."""
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
        raise ValueError(f"num_samples phải là số nguyên dương, nhận {num_samples!r}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"batch_size phải là số nguyên dương, nhận {batch_size!r}")

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model("ddpm", str(checkpoint), resolved_device)
    assert isinstance(model, DDPMModel)
    validate_sampler_args(sampler, steps, model.diffusion.num_timesteps, eta=float(eta))

    out_dir = Path(output_dir)
    manifest_path = out_dir / "sampling_manifest.json"
    start_idx = _check_existing_pngs(out_dir, num_samples=num_samples, resume=resume)

    if resume and manifest_path.is_file():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        checks = {
            "sampler": str(sampler),
            "steps": int(steps),
            "eta": float(eta),
            "seed": int(seed),
            "batch_size": int(batch_size),
            "image_shape": list(model.image_shape),
        }
        for key, val in checks.items():
            if key in prev and prev[key] != val:
                raise ValueError(
                    f"Không thể resume tại {out_dir}: tham số {key}={val!r} khác manifest cũ ({prev[key]!r})."
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_str = str(Path(checkpoint))

    def build_manifest(count: int, complete: bool) -> dict[str, Any]:
        return {
            "checkpoint": ckpt_str,
            "sampler": str(sampler),
            "steps": int(steps),
            "eta": float(eta),
            "seed": int(seed),
            "batch_size": int(batch_size),
            "num_samples": int(num_samples),
            "image_shape": list(model.image_shape),
            "generated_count": int(count),
            "complete": bool(complete),
        }

    if start_idx == num_samples:
        _write_json_atomic(manifest_path, build_manifest(num_samples, True))
        return out_dir

    _write_json_atomic(manifest_path, build_manifest(start_idx, False))

    cur_idx = start_idx
    with torch.inference_mode():
        while cur_idx < num_samples:
            batch_idx = cur_idx // batch_size
            offset = cur_idx % batch_size
            cur_bs = min(batch_size - offset, num_samples - cur_idx)

            # Luôn sinh đủ noise của lô `batch_size` từ seed + batch_idx rồi cắt lát:
            # bảo đảm ảnh thứ i (0..9999) có cùng initial noise x_T bất kể num_samples là 10k hay 50k,
            # đồng thời resume từ bất kỳ chỉ số nào cũng tái tạo đúng x_T.
            gen_xt = model.make_generator(int(seed) + batch_idx)
            full_noise = torch.randn(
                (batch_size, *model.image_shape),
                generator=gen_xt,
                device=model.device,
                dtype=torch.float32,
            )
            x_t = full_noise[offset : offset + cur_bs]

            gen_step = model.make_generator(int(seed) + 10_000_000 + batch_idx * batch_size + offset)
            images = model.sample_from_noise(
                x_t,
                sampler=sampler,
                steps=int(steps),
                eta=float(eta),
                generator=gen_step,
                return_trajectory=False,
            )
            assert isinstance(images, torch.Tensor)
            save_png_batch(images, out_dir, start_index=cur_idx)
            cur_idx += cur_bs
            _write_json_atomic(manifest_path, build_manifest(cur_idx, False))

    # Xác thực cuối cùng: đủ số lượng, liên tục, không JPEG
    final_count = _check_existing_pngs(out_dir, num_samples=num_samples, resume=True)
    if final_count != num_samples:
        raise RuntimeError(f"Số lượng PNG sau khi sinh ({final_count}) khác {num_samples}.")
    _write_json_atomic(manifest_path, build_manifest(num_samples, True))
    return out_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sinh ảnh PNG cho DDPM (DDIM / DDPM respaced).")
    p.add_argument("--checkpoint", required=True, help="Đường dẫn checkpoint .pt của DDPM.")
    p.add_argument("--num-samples", "--num_samples", dest="num_samples", type=int, default=50000)
    p.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", "--output_dir", dest="output_dir", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--sampler", choices=["ddim", "ddpm"], default="ddim")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--eta", type=float, default=0.0)
    p.add_argument("--resume", action="store_true", help="Sinh tiếp từ chuỗi PNG hiện có.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = generate_samples(
        checkpoint=args.checkpoint,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        seed=args.seed,
        output_dir=args.output_dir,
        device=args.device,
        sampler=args.sampler,
        steps=args.steps,
        eta=args.eta,
        resume=args.resume,
    )
    print(
        f"Đã hoàn tất {args.num_samples} ảnh ({args.sampler}, {args.steps} step, seed={args.seed}) tại {out}"
    )


if __name__ == "__main__":
    main()
