"""Huấn luyện DDPM unconditional trên Fashion-MNIST, CIFAR-10 và CelebA.

- Stage 0 (`overfit`): 256 ảnh cố định từ train split (seed=42), kiểm tra loss giảm và resume.
- Pilot (`pilot`): chạy thử 3k–5k step cho selected baseline, sinh 1.000 ảnh DDIM50 sanity-check.
- Stage 1 (`tuning`): chạy ngắn và đánh giá KID-5k trên validation bằng EMA + DDIM100.
- Stage 2 (`full`): train đầy đủ selected baseline, lưu checkpoint định kỳ, history.jsonl và run metadata.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader, Dataset, Subset  # noqa: E402

from configs.common import ROOT, git_commit, normalize_config, sync  # noqa: E402
from datasets.preprocessing.builder import build_dataloader, load_yaml_config  # noqa: E402
from datasets.preprocessing.celeba import find_celeba_img_dir, find_celeba_meta_file  # noqa: E402
from evaluation.calibrate import device_key  # noqa: E402
from evaluation.fid import calculate_kid_tuning, load_config as load_fid_config  # noqa: E402
from scripts.render_samples import save_grid  # noqa: E402
from scripts.sample_ddpm import generate_samples  # noqa: E402
from src.models.ddpm.trainer import DDPMTrainer, load_ddpm_config  # noqa: E402

VALID_STAGES = ("overfit", "pilot", "tuning", "full")
FORBIDDEN_RUN_KEYS = {"params_m", "gmacs_per_forward", "train_flops", "gpu_hours_t4"}


def _write_json_atomic(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return path


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_run_name_for(dataset: str, exp_name: str, stage: str) -> str:
    if stage == "full":
        return f"ddpm_{dataset}_{exp_name}"
    return f"ddpm_{dataset}_{exp_name}_{stage}"


def prepare_training_dataset(config_path: str | Path, stage: str) -> Dataset:
    """Nạp dataset ở lớp CLI trước khi gọi core training."""
    cfg, _ = load_ddpm_config(config_path)
    tr_cfg = cfg["training"]
    ds_section = cfg["dataset"]
    dataset_name = str(ds_section["name"]).lower()
    ds_yaml_path = ds_section.get("dataset_config", f"configs/datasets_config/{dataset_name}.yaml")
    ds_cfg = copy.deepcopy(load_yaml_config(ds_yaml_path))
    ds_cfg["conditional"] = {"enabled": False}

    if stage == "overfit":
        train_aug = ds_cfg.setdefault("augmentation", {}).setdefault("train", {})
        train_aug["horizontal_flip"] = False
        train_aug["flip_probability"] = 0.0

    if dataset_name == "celeba":
        raw_dir = ds_cfg.get("datasets_config", {}).get("raw_dir", "datasets/raw/celeba")
        if not Path(raw_dir).is_absolute() and not Path(raw_dir).exists():
            candidate = ROOT / raw_dir
            if candidate.exists():
                raw_dir = str(candidate)
        if find_celeba_img_dir(raw_dir) is None:
            raise FileNotFoundError(f"[DDPM] Không tìm thấy thư mục ảnh CelebA tại {raw_dir!r}.")
        if find_celeba_meta_file(raw_dir, ["list_eval_partition.txt", "list_eval_partition.csv"]) is None:
            raise FileNotFoundError(
                f"[DDPM] Không tìm thấy official partition trong {raw_dir!r}; không chấp nhận fallback split."
            )

    _, dataset = build_dataloader(
        ds_cfg,
        split="train",
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(tr_cfg.get("num_workers", 0)),
    )
    return dataset


def _prepare_loader_from_dataset(
    cfg: dict[str, Any],
    train_dataset: Dataset,
    stage: str,
    batch_size: int,
    seed: int,
    overfit_samples: int | None = None,
) -> tuple[DataLoader, dict[str, Any] | None]:
    """Validate dataset đã chuẩn bị và tạo DataLoader có seed cố định."""
    tr_cfg = cfg["training"]
    ds_section = cfg["dataset"]
    dataset_name = str(ds_section["name"]).lower()
    expected_shape = tuple(int(x) for x in ds_section["image_shape"])
    base_ds = train_dataset

    if len(base_ds) == 0:
        raise RuntimeError(f"Tập train của {dataset_name!r} rỗng (len=0).")

    subset_info: dict[str, Any] | None = None
    active_ds: Dataset = base_ds
    if stage == "overfit":
        n_sub = int(overfit_samples or 256)
        if len(base_ds) < n_sub:
            raise ValueError(
                f"Tập train của {dataset_name!r} chỉ có {len(base_ds)} ảnh < overfit_samples={n_sub}."
            )
        rng = np.random.default_rng(42)
        indices = sorted(int(i) for i in rng.choice(len(base_ds), size=n_sub, replace=False))
        digest = hashlib.sha256(json.dumps(indices).encode("utf-8")).hexdigest()[:16]
        active_ds = Subset(base_ds, indices)
        subset_info = {
            "count": n_sub,
            "seed": 42,
            "split": "train",
            "sha256": digest,
            "indices": indices,
        }

    eff_bs = min(batch_size, len(active_ds))
    num_workers = 0 if stage == "overfit" else int(tr_cfg.get("num_workers", 0))
    dl_gen = torch.Generator().manual_seed(int(seed))
    loader = DataLoader(
        active_ds,
        batch_size=eff_bs,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=(len(active_ds) >= batch_size and stage != "overfit"),
        generator=dl_gen,
    )

    # Kiểm tra nhanh batch đầu tiên đúng shape, hữu hạn và thuộc [-1, 1]
    sample_item = active_ds[0]
    first_img = sample_item[0] if isinstance(sample_item, (tuple, list)) else sample_item
    if not isinstance(first_img, torch.Tensor):
        raise TypeError(f"Dataset trả về kiểu {type(first_img).__name__}, cần torch.Tensor.")
    if tuple(first_img.shape) != expected_shape:
        raise ValueError(
            f"Ảnh của dataset {dataset_name!r} có shape {tuple(first_img.shape)}, config cần {expected_shape}."
        )
    if not torch.isfinite(first_img).all():
        raise ValueError(f"Ảnh đầu tiên của dataset {dataset_name!r} chứa NaN/Inf.")
    if float(first_img.min().item()) < -1.05 or float(first_img.max().item()) > 1.05:
        raise ValueError(
            f"Ảnh train của {dataset_name!r} nằm trong [{first_img.min().item():.3f}, {first_img.max().item():.3f}], "
            "cần chuẩn hoá về [-1, 1]."
        )

    return loader, subset_info


def _truncate_history_after_step(history_path: Path, max_step: int) -> None:
    """Khi resume, giữ lại các bản ghi có step <= max_step để history.jsonl không bị trùng."""
    if not history_path.is_file():
        return
    kept: list[str] = []
    for line in history_path.read_text(encoding="utf-8").splitlines():
        line_s = line.strip()
        if not line_s:
            continue
        try:
            rec = json.loads(line_s)
        except json.JSONDecodeError:
            continue
        if int(rec.get("step", 0)) <= max_step:
            kept.append(json.dumps(rec, ensure_ascii=False))
    history_path.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")


def _append_history(history_path: Path, record: dict[str, Any]) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


@torch.no_grad()
def _save_fixed_samples(trainer: DDPMTrainer, out_path: Path, num_images: int = 16, seed: int = 42) -> torch.Tensor:
    model = trainer.build_model(use_ema=True)
    images = model.sample(
        num_images,
        seed=seed,
        sampler=trainer.default_sampler,
        steps=trainer.default_steps,
        eta=trainer.default_eta,
    )
    save_grid(images, out_path, nrow=int(math.isqrt(num_images)) or 4)
    return images


def _evaluate_checkpoint_kid(
    checkpoint_path: Path,
    dataset: str,
    image_size: int,
    val_reference_dir: Path,
    device: str,
    sampler: str = "ddim",
    steps: int = 100,
    eta: float = 0.0,
    batch_size: int = 64,
    seed: int = 42,
    fid_config_path: Path = ROOT / "configs" / "eval" / "fid.yaml",
    cache_dir: Path = ROOT / "outputs" / "cache" / "fid",
) -> dict[str, float]:
    """Sinh 5.000 ảnh EMA (DDIM100) vào thư mục tạm rồi tính KID với toàn bộ validation split."""
    if not val_reference_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh tham chiếu validation: {val_reference_dir}")
    fid_cfg, _ = load_fid_config(fid_config_path)
    num_tuning = int(fid_cfg.get("num_gen_tuning", 5000))

    with tempfile.TemporaryDirectory(prefix=f"ddpm_kid_{dataset}_") as tmp_dir:
        generate_samples(
            checkpoint=checkpoint_path,
            num_samples=num_tuning,
            batch_size=batch_size,
            seed=seed,
            output_dir=tmp_dir,
            device=device,
            sampler=sampler,
            steps=steps,
            eta=eta,
            resume=False,
        )
        return calculate_kid_tuning(
            fake_dir=tmp_dir,
            val_dir=val_reference_dir,
            cfg=fid_cfg,
            device=device,
            seed=seed,
            cache_dir=cache_dir,
            dataset=dataset,
            resolution=image_size,
        )


def build_run_metadata(
    trainer: DDPMTrainer,
    run_name: str,
    stage: str,
    checkpoint_name: str,
    num_samples: int,
) -> dict[str, Any]:
    """Tạo dict metadata `kind = 'run'` đúng tuyệt đối mục 4.3 của TASK_ASSIGNMENT.md."""
    hardware_list = [
        {"device": dev_name, "train_hours": float(sec) / 3600.0}
        for dev_name, sec in trainer.hardware_seconds.items()
    ]
    if not hardware_list:
        hw_name = device_key(trainer.device, trainer.num_gpus)
        hardware_list = [{"device": hw_name, "train_hours": float(trainer.train_seconds) / 3600.0}]

    sorted_curve = sorted(trainer.curve, key=lambda item: int(item["step"]))
    record: dict[str, Any] = {
        "kind": "run",
        "model": "ddpm",
        "dataset": trainer.dataset,
        "run_name": run_name,
        "stage": stage,
        "config": normalize_config(trainer.config_path),
        "image_size": int(trainer.image_shape[1]),
        "num_samples": int(num_samples),
        "seed": int(trainer.seed),
        "sampler": trainer.default_sampler,
        "sampling_steps": int(trainer.default_steps),
        "checkpoint": checkpoint_name,
        "train_steps": int(trainer.global_step),
        "batch_size": int(trainer.batch_size),
        "precision": trainer.precision,
        "hardware": hardware_list,
        "curve": sorted_curve,
        "eval_config": "configs/eval/fid.yaml",
        "commit": git_commit() or "unknown",
    }
    if trainer.overfit_subset is not None:
        record["overfit_subset"] = {
            "count": trainer.overfit_subset["count"],
            "seed": trainer.overfit_subset["seed"],
            "split": trainer.overfit_subset["split"],
            "sha256": trainer.overfit_subset["sha256"],
        }
    assert not (FORBIDDEN_RUN_KEYS & set(record.keys())), "Metadata run chứa trường cấm điền tay."
    return record


def run_training(
    config_path: str | Path,
    train_dataset: Dataset,
    stage: str = "full",
    run_name: str | None = None,
    device: str | None = None,
    max_steps: int | None = None,
    overfit_samples: int | None = None,
    resume_checkpoint: str | Path | None = None,
    val_reference_dir: str | Path | None = None,
    *,
    log_every: int | None = None,
    save_every: int | None = None,
    sample_every: int | None = None,
    eval_every: int | None = None,
    output_root: str | Path | None = None,
    temporary_sample_root: str | Path | None = None,
    fid_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train trên dataset đã chuẩn bị; hàm này không tải dữ liệu ngầm."""
    if stage not in VALID_STAGES:
        raise ValueError(f"stage phải thuộc {VALID_STAGES}, nhận {stage!r}")

    cfg, resolved_cfg_path = load_ddpm_config(config_path)
    tr_cfg = cfg["training"]
    samp_cfg = cfg.get("sampling") or {}
    exp_cfg = cfg.get("experiment") or {}

    dataset_name = str(cfg["dataset"]["name"])
    exp_name = str(exp_cfg.get("name") or resolved_cfg_path.stem)
    resolved_run_name = run_name or default_run_name_for(dataset_name, exp_name, stage)
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    stage_step_defaults = {
        "overfit": int(tr_cfg.get("overfit_steps", 1000)),
        "pilot": int(tr_cfg.get("pilot_steps", 5000)),
        "tuning": int(tr_cfg.get("tuning_steps", tr_cfg.get("pilot_steps", 30000))),
        "full": int(tr_cfg.get("full_steps", 100000)),
    }
    target_steps = int(max_steps if max_steps is not None else stage_step_defaults[stage])
    if target_steps <= 0:
        raise ValueError(f"target_steps phải > 0, nhận {target_steps}")

    seed = int(tr_cfg.get("seed", 42))
    set_global_seed(seed)

    root_out = Path(output_root) if output_root is not None else (ROOT / "outputs")
    ckpt_dir = root_out / "checkpoints" / "ddpm" / dataset_name / resolved_run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    history_path = ckpt_dir / "history.jsonl"

    trainer = DDPMTrainer(
        cfg,
        device=resolved_device,
        config_path=normalize_config(str(resolved_cfg_path)),
    )

    loader, subset_info = _prepare_loader_from_dataset(
        cfg=cfg,
        train_dataset=train_dataset,
        stage=stage,
        batch_size=trainer.batch_size,
        seed=seed,
        overfit_samples=overfit_samples,
    )
    if subset_info is not None:
        trainer.overfit_subset = subset_info
        _write_json_atomic(ckpt_dir / "overfit_subset.json", subset_info)

    lowest_kid: float | None = None
    if resume_checkpoint is not None:
        trainer.load_checkpoint(resume_checkpoint, restore_rng=True)
        _truncate_history_after_step(history_path, trainer.global_step)
        if trainer.curve:
            lowest_kid = min(float(p["kid_val_mean"]) for p in trainer.curve)
    else:
        history_path.write_text("", encoding="utf-8")

    eff_log_every = int(log_every if log_every is not None else tr_cfg.get("log_every", 100))
    default_save = max(target_steps // 2, 1) if stage in ("overfit", "pilot") else int(tr_cfg.get("save_every", 10000))
    eff_save_every = int(save_every if save_every is not None else default_save)
    eff_sample_every = int(sample_every if sample_every is not None else eff_save_every)
    eff_eval_every = int(eval_every if eval_every is not None else tr_cfg.get("eval_every", 25000))

    hw_name = device_key(trainer.device, trainer.num_gpus)
    trainer.hardware_seconds.setdefault(hw_name, 0.0)

    val_dir_path = Path(val_reference_dir) if val_reference_dir is not None else None
    initial_loss: float | None = None
    data_iter = iter(loader)

    while trainer.global_step < target_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            trainer.epoch += 1
            data_iter = iter(loader)
            batch = next(data_iter)

        images = batch[0] if isinstance(batch, (tuple, list)) else batch

        # Chỉ bấm giờ đúng bước huấn luyện (không tính logging, lưu checkpoint hay tính KID)
        sync(trainer.device)
        t0 = time.perf_counter()
        trainer.train_step(images)
        sync(trainer.device)
        dt = time.perf_counter() - t0

        trainer.train_seconds += dt
        trainer.hardware_seconds[hw_name] = trainer.hardware_seconds.get(hw_name, 0.0) + dt

        step = trainer.global_step
        if initial_loss is None:
            initial_loss = trainer.last_loss

        should_log = (step == 1) or (eff_log_every > 0 and step % eff_log_every == 0) or (step == target_steps)
        should_save = (eff_save_every > 0 and step % eff_save_every == 0) or (step == target_steps)
        should_sample = (eff_sample_every > 0 and step % eff_sample_every == 0) or (step == target_steps)
        should_eval_kid = (
            val_dir_path is not None
            and stage in ("tuning", "full")
            and ((eff_eval_every > 0 and step % eff_eval_every == 0) or (step == target_steps))
        )

        kid_res: dict[str, float] | None = None
        if should_save or should_eval_kid:
            step_ckpt = ckpt_dir / f"checkpoint_step_{step:06d}.pt"
            trainer.save_checkpoint(step_ckpt, extra={"run_name": resolved_run_name, "stage": stage})
            shutil.copy2(step_ckpt, ckpt_dir / "checkpoint_latest.pt")

            if should_eval_kid and val_dir_path is not None:
                kid_res = _evaluate_checkpoint_kid(
                    checkpoint_path=step_ckpt,
                    dataset=dataset_name,
                    image_size=trainer.image_shape[1],
                    val_reference_dir=val_dir_path,
                    device=resolved_device,
                    sampler=trainer.default_sampler,
                    steps=trainer.default_steps,
                    eta=trainer.default_eta,
                    batch_size=trainer.batch_size,
                    seed=seed,
                    cache_dir=Path(fid_cache_dir) if fid_cache_dir is not None else ROOT / "outputs" / "cache" / "fid",
                )
                hw_hours_now = {k: float(v) / 3600.0 for k, v in trainer.hardware_seconds.items()}
                trainer.curve = [p for p in trainer.curve if int(p["step"]) != step]
                trainer.curve.append(
                    {
                        "step": int(step),
                        "kid_val_mean": float(kid_res["kid_val_mean"]),
                        "kid_val_std": float(kid_res["kid_val_std"]),
                        "hardware_hours": hw_hours_now,
                    }
                )
                trainer.curve.sort(key=lambda item: int(item["step"]))
                # Cập nhật lại curve trong checkpoint vừa lưu để resume không mất điểm KID
                trainer.save_checkpoint(step_ckpt, extra={"run_name": resolved_run_name, "stage": stage})
                shutil.copy2(step_ckpt, ckpt_dir / "checkpoint_latest.pt")

                if lowest_kid is None or kid_res["kid_val_mean"] <= lowest_kid:
                    lowest_kid = float(kid_res["kid_val_mean"])
                    shutil.copy2(step_ckpt, ckpt_dir / "checkpoint_selected.pt")

        if should_sample:
            _save_fixed_samples(
                trainer,
                ckpt_dir / "samples" / f"step_{step:06d}.png",
                num_images=16,
                seed=42,
            )

        if should_log or kid_res is not None:
            lr_now = float(trainer.optimizer.param_groups[0]["lr"])
            rec: dict[str, Any] = {
                "step": int(step),
                "epoch": int(trainer.epoch),
                "loss": float(trainer.last_loss),
                "loss_ema": float(trainer.loss_ema if trainer.loss_ema is not None else trainer.last_loss),
                "learning_rate": lr_now,
                "grad_norm": float(trainer.last_grad_norm),
                "train_seconds": float(trainer.train_seconds),
                "samples_seen": int(step * trainer.batch_size),
            }
            if kid_res is not None:
                rec["kid_val_mean"] = float(kid_res["kid_val_mean"])
                rec["kid_val_std"] = float(kid_res["kid_val_std"])
            _append_history(history_path, rec)

    final_ckpt = ckpt_dir / "checkpoint_final.pt"
    trainer.save_checkpoint(final_ckpt, extra={"run_name": resolved_run_name, "stage": stage})
    shutil.copy2(final_ckpt, ckpt_dir / "checkpoint_latest.pt")
    selected_ckpt = ckpt_dir / "checkpoint_selected.pt"
    if not selected_ckpt.is_file():
        shutil.copy2(final_ckpt, selected_ckpt)

    final_samples = _save_fixed_samples(
        trainer,
        ckpt_dir / "samples" / "final_16.png",
        num_images=16,
        seed=42,
    )

    pilot_samples_dir: Path | None = None
    pilot_grid_path: Path | None = None
    if stage == "pilot":
        pilot_num = int(samp_cfg.get("pilot_num_samples", 1000))
        pilot_sampler = str(samp_cfg.get("pilot_sampler", "ddim"))
        pilot_steps = int(samp_cfg.get("pilot_steps", 50))
        sample_root = Path(temporary_sample_root) if temporary_sample_root is not None else root_out / "samples"
        pilot_samples_dir = sample_root / dataset_name / "ddpm" / f"{resolved_run_name}__ddim50_pilot"
        generate_samples(
            checkpoint=selected_ckpt,
            num_samples=pilot_num,
            batch_size=trainer.batch_size,
            seed=42,
            output_dir=pilot_samples_dir,
            device=resolved_device,
            sampler=pilot_sampler,
            steps=pilot_steps,
            eta=0.0,
            resume=True,
        )
        # Lưu lưới 64 ảnh đầu của tập 1.000 ảnh DDIM50 để kiểm tra trực quan sanity-check
        pilot_model = trainer.build_model(use_ema=True)
        with torch.inference_mode():
            pilot_preview = pilot_model.sample(
                min(64, pilot_num), seed=42, sampler=pilot_sampler, steps=pilot_steps, eta=0.0
            )
        pilot_grid_path = save_grid(pilot_preview, ckpt_dir / "samples" / "pilot_ddim50_grid.png", nrow=8)

    num_samples_by_stage = {
        "overfit": 16,
        "pilot": int(samp_cfg.get("pilot_num_samples", 1000)),
        "tuning": int(samp_cfg.get("kid_curve_num_samples", 5000)),
        "full": int(samp_cfg.get("final_num_samples", 50000)),
    }

    run_metadata_path: Path | None = None
    if stage in ("overfit", "tuning", "full"):
        run_meta = build_run_metadata(
            trainer=trainer,
            run_name=resolved_run_name,
            stage=stage,
            checkpoint_name=selected_ckpt.name,
            num_samples=num_samples_by_stage[stage],
        )
        run_metadata_path = _write_json_atomic(root_out / "metrics" / "runs" / f"{resolved_run_name}.json", run_meta)
        _write_json_atomic(ckpt_dir / "run_metadata.json", run_meta)
    else:
        # Pilot chỉ phục vụ sanity-check, tuyệt đối không ghi KID proxy hay official run/quality JSON
        pilot_meta = {
            "protocol_stage": "pilot",
            "selection_label": "selected baseline",
            "dataset": dataset_name,
            "run_name": resolved_run_name,
            "config": normalize_config(str(resolved_cfg_path)),
            "train_steps": int(trainer.global_step),
            "train_seconds": float(trainer.train_seconds),
            "checkpoint": str(selected_ckpt),
            "pilot_samples_dir": str(pilot_samples_dir) if pilot_samples_dir else None,
            "pilot_grid_path": str(pilot_grid_path) if pilot_grid_path else None,
        }
        _write_json_atomic(ckpt_dir / "pilot_metadata.json", pilot_meta)

    summary = {
        "dataset": dataset_name,
        "experiment": exp_name,
        "selection_label": "selected baseline",
        "stage": stage,
        "run_name": resolved_run_name,
        "config": normalize_config(str(resolved_cfg_path)),
        "checkpoint_dir": str(ckpt_dir),
        "checkpoint_selected": str(selected_ckpt),
        "checkpoint_final": str(final_ckpt),
        "history_path": str(history_path),
        "run_metadata_path": str(run_metadata_path) if run_metadata_path else None,
        "pilot_samples_dir": str(pilot_samples_dir) if pilot_samples_dir else None,
        "pilot_grid_path": str(pilot_grid_path) if pilot_grid_path else None,
        "train_steps": int(trainer.global_step),
        "train_seconds": float(trainer.train_seconds),
        "initial_loss": initial_loss,
        "final_loss": float(trainer.last_loss),
        "final_loss_ema": float(trainer.loss_ema if trainer.loss_ema is not None else trainer.last_loss),
        "sample_std": float(final_samples.std().item()),
        "sample_min": float(final_samples.min().item()),
        "sample_max": float(final_samples.max().item()),
        "lowest_kid_val_mean": lowest_kid,
        "curve": trainer.curve,
        "overfit_subset_sha256": subset_info["sha256"] if subset_info else None,
    }
    _write_json_atomic(ckpt_dir / "summary.json", summary)
    return summary


def evaluate_saved_checkpoints_kid(
    run_name: str,
    dataset: str,
    checkpoint_dir: str | Path,
    val_reference_dir: str | Path,
    device: str | None = None,
    batch_size: int = 64,
    seed: int = 42,
    runs_dir: str | Path = ROOT / "outputs" / "metrics" / "runs",
    cache_dir: str | Path = ROOT / "outputs" / "cache" / "fid",
) -> list[dict[str, Any]]:
    """Tính KID-5k validation cho các checkpoint đã lưu của một lần full train và cập nhật curve."""
    ckpt_folder = Path(checkpoint_dir)
    val_dir = Path(val_reference_dir)
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    step_ckpts = sorted(ckpt_folder.glob("checkpoint_step_*.pt"))
    if not step_ckpts and (ckpt_folder / "checkpoint_final.pt").is_file():
        step_ckpts = [ckpt_folder / "checkpoint_final.pt"]
    if not step_ckpts:
        raise FileNotFoundError(f"Không tìm thấy checkpoint nào trong {ckpt_folder}")

    curve: list[dict[str, Any]] = []
    best_kid: float | None = None
    best_src: Path | None = None

    for ckpt_path in step_ckpts:
        ckpt_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        step = int(ckpt_meta["global_step"])
        image_size = int(ckpt_meta["image_shape"][1])
        samp_cfg = (ckpt_meta.get("resolved_config") or {}).get("sampling") or {}
        hw_secs = ckpt_meta.get("hardware_seconds") or {}
        hw_hours = {str(k): float(v) / 3600.0 for k, v in hw_secs.items()}

        kid = _evaluate_checkpoint_kid(
            checkpoint_path=ckpt_path,
            dataset=dataset,
            image_size=image_size,
            val_reference_dir=val_dir,
            device=resolved_device,
            sampler=str(samp_cfg.get("sampler", "ddim")),
            steps=int(samp_cfg.get("steps", 100)),
            eta=float(samp_cfg.get("eta", 0.0)),
            batch_size=batch_size,
            seed=seed,
            cache_dir=Path(cache_dir),
        )
        point = {
            "step": step,
            "kid_val_mean": float(kid["kid_val_mean"]),
            "kid_val_std": float(kid["kid_val_std"]),
            "hardware_hours": hw_hours,
        }
        curve.append(point)
        if best_kid is None or point["kid_val_mean"] <= best_kid:
            best_kid = point["kid_val_mean"]
            best_src = ckpt_path

    curve.sort(key=lambda item: int(item["step"]))
    if best_src is not None:
        shutil.copy2(best_src, ckpt_folder / "checkpoint_selected.pt")

    run_json = Path(runs_dir) / f"{run_name}.json"
    if run_json.is_file():
        rec = json.loads(run_json.read_text(encoding="utf-8"))
        rec["curve"] = curve
        rec["checkpoint"] = "checkpoint_selected.pt"
        _write_json_atomic(run_json, rec)
    return curve


def benchmark_training_throughput(
    config_path: str | Path,
    device: str | None = None,
    warmup_steps: int = 20,
    measure_steps: int = 200,
    step_budgets: tuple[int, ...] = (80000, 100000, 120000, 150000, 200000),
) -> dict[str, Any]:
    """Đo throughput, thời gian mỗi step, peak VRAM và ước lượng giờ train cho Stage 2."""
    cfg, resolved = load_ddpm_config(config_path)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    trainer = DDPMTrainer(cfg, device=dev, config_path=normalize_config(str(resolved)))
    batch = torch.rand(trainer.batch_size, *trainer.image_shape, device=dev) * 2.0 - 1.0

    for _ in range(warmup_steps):
        trainer.train_step(batch)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    sync(dev)
    t0 = time.perf_counter()
    for _ in range(measure_steps):
        trainer.train_step(batch)
    sync(dev)
    elapsed = time.perf_counter() - t0

    step_s = elapsed / measure_steps
    peak_mb = (torch.cuda.max_memory_allocated(dev) / 2**20) if dev.type == "cuda" else None
    estimates = {str(s): (s * step_s) / 3600.0 for s in step_budgets}
    return {
        "config": normalize_config(str(resolved)),
        "dataset": trainer.dataset,
        "device": device_key(dev, trainer.num_gpus),
        "batch_size": trainer.batch_size,
        "precision": trainer.precision,
        "params_m": sum(p.numel() for p in trainer.unet.parameters()) / 1e6,
        "warmup_steps": warmup_steps,
        "measured_steps": measure_steps,
        "step_time_ms": step_s * 1000.0,
        "throughput_img_s": trainer.batch_size / step_s,
        "peak_memory_mb": peak_mb,
        "estimated_hours_by_steps": estimates,
    }


def write_ddpm_speed_spec(
    dataset: str,
    selected_config: str = "base",
    run_name: str | None = None,
    checkpoint: str | Path | None = None,
    batch_sizes: list[int] | None = None,
    precision: str = "fp32",
    quality_main: str | None = None,
    quality_sampler: str | None = None,
    run_metadata: str | None = None,
    spec_path: str | Path | None = None,
) -> Path:
    """Tạo hoặc cập nhật configs/eval/speed_ddpm_<dataset>.yaml từ SELECTED_CONFIG."""
    resolved_run = run_name or f"ddpm_{dataset}_{selected_config}"
    resolved_ckpt = str(
        checkpoint
        or f"outputs/checkpoints/ddpm/{dataset}/{resolved_run}/checkpoint_selected.pt"
    ).replace("\\", "/")
    trainer_cfg = f"configs/ddpm/{dataset}/{selected_config}.yaml"

    main_target: dict[str, Any] = {
        "model": "ddpm",
        "checkpoint": resolved_ckpt,
        "run_name": resolved_run,
        "label": "ddim100",
        "warmup": 1,
        "repeats": 5,
        "sample_kwargs": {"sampler": "ddim", "steps": 100},
        "trainer_config": trainer_cfg,
    }
    sampler_target: dict[str, Any] = {
        "model": "ddpm",
        "checkpoint": resolved_ckpt,
        "run_name": resolved_run,
        "label": "ddpm500",
        "comparison": "sampler",
        "warmup": 1,
        "repeats": 1,
        "sample_kwargs": {"sampler": "ddpm", "steps": 500},
        "trainer_config": trainer_cfg,
    }
    if quality_main:
        main_target["quality"] = str(quality_main).replace("\\", "/")
    if quality_sampler:
        sampler_target["quality"] = str(quality_sampler).replace("\\", "/")
    if run_metadata:
        main_target["run_metadata"] = str(run_metadata).replace("\\", "/")
        sampler_target["run_metadata"] = str(run_metadata).replace("\\", "/")

    spec: dict[str, Any] = {
        "dataset": dataset,
        "precision": precision,
        "batch_sizes": list(batch_sizes or [1, 64]),
        "warmup": 1,
        "repeats": 5,
        "seed": 0,
        "smoke": {
            "batch_sizes": [1, 4],
            "warmup": 1,
            "repeats": 2,
            "num_quality_images": 200,
        },
        "targets": [main_target, sampler_target],
    }

    out = Path(spec_path) if spec_path is not None else (ROOT / "configs" / "eval" / f"speed_ddpm_{dataset}.yaml")
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Spec kiểm tra smoke test và đo tốc độ sinh cho DDPM trên {dataset}\n"
        f"# Sinh tự động từ selected config: {trainer_cfg}\n\n"
    )
    out.write_text(header + yaml.safe_dump(spec, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Huấn luyện DDPM unconditional.")
    p.add_argument("--config", required=True, help="Đường dẫn file YAML trong configs/ddpm/<dataset>/.")
    p.add_argument("--stage", choices=list(VALID_STAGES), default="full")
    p.add_argument("--run-name", "--run_name", dest="run_name", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--max-steps", "--max_steps", dest="max_steps", type=int, default=None)
    p.add_argument("--overfit-samples", "--overfit_samples", dest="overfit_samples", type=int, default=None)
    p.add_argument("--resume", dest="resume_checkpoint", default=None)
    p.add_argument("--val-reference-dir", "--val_reference_dir", dest="val_reference_dir", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    train_dataset = prepare_training_dataset(args.config, args.stage)
    summary = run_training(
        config_path=args.config,
        train_dataset=train_dataset,
        stage=args.stage,
        run_name=args.run_name,
        device=args.device,
        max_steps=args.max_steps,
        overfit_samples=args.overfit_samples,
        resume_checkpoint=args.resume_checkpoint,
        val_reference_dir=args.val_reference_dir,
    )
    print(
        f"Hoàn tất DDPM [{summary['dataset']} | {summary['stage']} | {summary['run_name']}]: "
        f"{summary['train_steps']} steps, {summary['train_seconds']:.1f}s, "
        f"loss_ema={summary['final_loss_ema']:.5f} -> {summary['checkpoint_selected']}"
    )


if __name__ == "__main__":
    main()
