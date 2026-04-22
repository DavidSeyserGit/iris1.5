"""Projector-only training for IRIS-2 (frozen RADIO + frozen Ouro-1.4B).

Example:
    python train.py --config iris-2.yaml
    python train.py --config iris-2.yaml --lr 5e-4 --compile   # CLI overrides YAML
"""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import ImageCaptionJSONL, IrisCollator, LLaVAPretrainDataset
from model import IrisConfig, IrisVLM


_UNSET = object()


def build_parser() -> argparse.ArgumentParser:
    """CLI parser. Defaults are ``_UNSET`` so we can tell user-provided flags
    apart from defaults and let YAML fill the rest.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None, help="Path to YAML config")

    # data / output
    p.add_argument("--dataset_type", choices=["jsonl", "llava_pretrain"], default=_UNSET,
                   help="Source format for training data.")
    p.add_argument("--train_jsonl", type=str, default=_UNSET,
                   help="Path to JSONL (dataset_type=jsonl).")
    p.add_argument("--llava_annotations", type=str, default=_UNSET,
                   help="Path to blip_laion_cc_sbu_558k.json (dataset_type=llava_pretrain).")
    p.add_argument("--image_root", type=str, default=_UNSET)
    p.add_argument(
        "--llava_check_image_files",
        default=_UNSET,
        action=argparse.BooleanOptionalAction,
        help="If true, stat every image path (very slow for 558K files). Use only for partial / corrupt trees.",
    )
    p.add_argument("--output_dir", type=str, default=_UNSET)

    # model
    p.add_argument("--radio_version", type=str, default=_UNSET, help="torch.hub RADIO version (e.g. radio_v2.5-h)")
    p.add_argument("--radio_repo", type=str, default=_UNSET, help="torch.hub repo, default NVlabs/RADIO")
    p.add_argument("--ouro_name", type=str, default=_UNSET)
    p.add_argument("--image_size", type=int, default=_UNSET)
    p.add_argument("--projector_hidden_mult", type=int, default=_UNSET)
    p.add_argument(
        "--projector_num_intermediate",
        type=int,
        default=_UNSET,
        help="H-width MLP blocks before the final Linear to the LLM (default 1 = LLaVA-style 2-Linear MLP).",
    )
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default=_UNSET)

    # tokenization
    p.add_argument("--max_prompt_len", type=int, default=_UNSET)
    p.add_argument("--max_response_len", type=int, default=_UNSET)

    # optimization
    p.add_argument("--batch_size", type=int, default=_UNSET)
    p.add_argument("--grad_accum", type=int, default=_UNSET)
    p.add_argument("--num_workers", type=int, default=_UNSET)
    p.add_argument("--lr", type=float, default=_UNSET)
    p.add_argument("--weight_decay", type=float, default=_UNSET)
    p.add_argument("--warmup_steps", type=int, default=_UNSET)
    p.add_argument(
        "--warmup_type",
        choices=["cosine", "linear"],
        default=_UNSET,
        help="How LR rises from 0 to the base value during warmup. "
        "``cosine`` = smooth 0→1 curve; ``linear`` = straight ramp (legacy).",
    )
    p.add_argument(
        "--max_epochs",
        type=float,
        default=_UNSET,
        help="Train for this many *full* passes over the dataloader. "
        "Can be fractional (e.g. 0.25). Mutually exclusive with --steps / --max_steps unless legacy override.",
    )
    p.add_argument(
        "--max_steps",
        type=int,
        default=_UNSET,
        help="Hard cap on optimizer steps (rare; prefer max_epochs).",
    )
    p.add_argument(
        "--steps",
        type=int,
        default=_UNSET,
        help="(Legacy) exact number of optimizer steps, overrides max_epochs / max_steps.",
    )
    p.add_argument("--grad_clip", type=float, default=_UNSET)

    # compile
    p.add_argument("--compile", action="store_true", default=_UNSET,
                   help="torch.compile the vision + LM submodules")
    p.add_argument("--compile_mode",
                   choices=["default", "reduce-overhead", "max-autotune"],
                   default=_UNSET)

    # logging / ckpt / device
    p.add_argument("--log_every", type=int, default=_UNSET)
    p.add_argument("--save_every", type=int, default=_UNSET)
    p.add_argument(
        "--use_wandb",
        default=_UNSET,
        action=argparse.BooleanOptionalAction,
        help="Log metrics to Weights & Biases (requires ``wandb`` and login).",
    )
    p.add_argument("--wandb_project", type=str, default=_UNSET, help="W&B project name")
    p.add_argument("--wandb_run_name", type=str, default=_UNSET, help="W&B run name (optional)")
    p.add_argument("--wandb_entity", type=str, default=_UNSET, help="W&B entity / team (optional)")
    p.add_argument(
        "--wandb_tags",
        type=str,
        default=_UNSET,
        help="Comma-separated W&B tags, e.g. 'alignment,ouro' (overrides YAML if set).",
    )
    p.add_argument("--device", type=str, default=_UNSET)
    return p


_DEFAULTS: dict = {
    "dataset_type": "llava_pretrain",
    "train_jsonl": None,
    "llava_annotations": None,
    "llava_check_image_files": False,
    "image_root": None,
    "output_dir": "runs/iris2",
    "radio_version": "radio_v2.5-h",
    "radio_repo": "NVlabs/RADIO",
    "ouro_name": "ByteDance/Ouro-1.4B",
    "image_size": 432,
    "projector_hidden_mult": 1,
    "projector_num_intermediate": 1,
    "dtype": "bf16",
    "max_prompt_len": 64,
    "max_response_len": 192,
    "batch_size": 4,
    "grad_accum": 1,
    "num_workers": 2,
    "lr": 1e-3,
    "weight_decay": 0.0,
    "warmup_steps": 100,
    "warmup_type": "cosine",
    "max_epochs": 1.0,
    "max_steps": None,
    "steps": None,  # legacy: fixed optimizer step count, overrides max_epochs
    "grad_clip": 1.0,
    "compile": False,
    "compile_mode": "default",
    "log_every": 10,
    "save_every": 1000,
    "use_wandb": False,
    "wandb_project": "iris-2",
    "wandb_run_name": None,
    "wandb_entity": None,
    "wandb_tags": [],
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


def load_config() -> argparse.Namespace:
    """Merge priority: CLI args > YAML file > hard-coded defaults."""
    parser = build_parser()
    cli = vars(parser.parse_args())
    config_path = cli.pop("config", None)

    yaml_cfg: dict = {}
    if config_path is not None:
        with open(config_path, "r") as f:
            yaml_cfg = yaml.safe_load(f) or {}

    merged: dict = {}
    for key, default in _DEFAULTS.items():
        if cli.get(key, _UNSET) is not _UNSET:
            merged[key] = cli[key]
        elif key in yaml_cfg:
            merged[key] = yaml_cfg[key]
        else:
            merged[key] = default

    # W&B: normalize tags (YAML list or CLI comma-separated string).
    wtags = merged.get("wandb_tags")
    if isinstance(wtags, str):
        merged["wandb_tags"] = [t.strip() for t in wtags.split(",") if t.strip()]
    elif wtags is None:
        merged["wandb_tags"] = []
    elif not isinstance(wtags, list):
        parser.error("wandb_tags must be a YAML list or a comma-separated string from --wandb_tags")
    for k in ("wandb_run_name", "wandb_entity"):
        if merged.get(k) == "":
            merged[k] = None

    unknown = set(yaml_cfg) - set(_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown keys in {config_path}: {sorted(unknown)}")

    if merged["dataset_type"] == "jsonl":
        if merged["train_jsonl"] is None:
            parser.error("train_jsonl is required when dataset_type=jsonl")
    elif merged["dataset_type"] == "llava_pretrain":
        if merged["llava_annotations"] is None or merged["image_root"] is None:
            parser.error(
                "llava_annotations and image_root are required when dataset_type=llava_pretrain"
            )

    # Training duration: prefer explicit legacy ``steps`` if set; otherwise
    # ``max_epochs`` × dataloader length (computed in ``main`` once the
    # DataLoader exists). ``max_steps`` is an optional hard cap.
    if merged.get("max_epochs") is not None and merged["max_epochs"] <= 0:
        parser.error("max_epochs must be positive")
    if merged.get("max_steps") is not None and merged["max_steps"] <= 0:
        parser.error("max_steps must be positive (or null / omitted)")
    if merged.get("steps") is not None and merged["steps"] <= 0:
        parser.error("steps must be positive (or null / omitted)")

    n_duration_keys = int(merged.get("steps") is not None)
    n_duration_keys += int(merged.get("max_epochs") is not None)
    n_duration_keys += int(merged.get("max_steps") is not None)
    if n_duration_keys == 0:
        parser.error("Specify training duration: max_epochs (recommended) or max_steps, or legacy steps")
    if n_duration_keys > 1 and merged.get("steps") is not None:
        parser.error(
            "``steps`` (legacy) cannot be used together with max_epochs or max_steps — "
            "remove ``steps`` from the YAML, or set steps=null"
        )
    if merged.get("max_epochs") is not None and merged.get("max_steps") is not None and merged.get("steps") is None:
        # This combination is valid: epoch budget with an optional cap.
        pass

    return argparse.Namespace(**merged)


def build_lr_lambda(warmup: int, total: int, warmup_type: str = "cosine"):
    """LR multiplier: warmup (0→1) then cosine decay (1→0) to end of training.

    ``LambdaLR`` passes ``last_epoch`` as ``step``. During warmup we map
    ``step`` in ``[0 .. warmup-1]`` to a multiplier in ``(0 .. 1]``.

    - **cosine** (default): ``0.5 * (1 - cos(π * (step+1) / warmup))`` — smooth
      rise to full LR on the last warmup step (``step == warmup-1``).
    - **linear**: ``step / warmup`` — legacy straight ramp (ends slightly below
      1.0 at ``step == warmup-1``; then decay branch hits full base LR at ``step == warmup``).
    """

    def fn(step: int) -> float:
        w = max(0, int(warmup))
        if w > 0 and step < w:
            if warmup_type == "linear":
                # matches previous iris-2 behavior: ``step / w`` (PyTorch ``last_epoch``)
                return float(step) / float(max(1, w))
            # cosine warmup: 0 at step 0, ~1.0 as step approaches w-1, exactly 1 at w-1
            return 0.5 * (1.0 - math.cos(math.pi * float(step + 1) / float(w)))
        progress = (step - w) / max(1, total - w)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return fn


def _optim_steps_from_duration(
    *,
    max_epochs: float | None,
    max_steps: int | None,
    legacy_steps: int | None,
    spe: int,
) -> tuple[int, int | None]:
    """Return (total_optim_steps, raw_uncapped_from_epochs or None).

    ``spe`` = steps per effective epoch (dataloader iters, drop_last=True).
    If both ``max_epochs`` and ``max_steps`` are set, the smaller of the
    epoch-budget and the cap is used.
    """
    if legacy_steps is not None:
        return int(legacy_steps), None

    raw_from_epochs: int | None = None
    if max_epochs is not None:
        raw = int(math.floor(max_epochs * spe + 1e-6))
        if raw < 1:
            raise ValueError(
                f"max_epochs={max_epochs} is too small for this dataloader: "
                f"would yield 0 optimizer steps (spe={spe})."
            )
        raw_from_epochs = raw

    if max_steps is not None and max_epochs is not None:
        assert raw_from_epochs is not None
        return min(raw_from_epochs, int(max_steps)), raw_from_epochs

    if max_steps is not None:
        return int(max_steps), None

    assert raw_from_epochs is not None
    return raw_from_epochs, raw_from_epochs


def main() -> None:
    args = load_config()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    cfg = IrisConfig(
        radio_version=args.radio_version,
        radio_repo=args.radio_repo,
        ouro_name=args.ouro_name,
        image_size=args.image_size,
        projector_hidden_mult=args.projector_hidden_mult,
        projector_num_intermediate=args.projector_num_intermediate,
        torch_dtype=dtype,
    )
    model = IrisVLM(cfg).to(args.device)
    model.vision.eval()
    model.llm.eval()
    model.projector.train()

    if args.compile:
        model.compile_components(mode=args.compile_mode, dynamic=True)
        print(f"[compile] mode={args.compile_mode} dynamic=True")

    n_train = sum(p.numel() for p in model.trainable_parameters())
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[params] trainable={n_train:,} / total={n_total:,}  ({100*n_train/n_total:.4f}%)")

    collate = IrisCollator(
        tokenizer=model.tokenizer,
        image_processor=model.image_processor,
        max_prompt_len=args.max_prompt_len,
        max_response_len=args.max_response_len,
    )
    if args.dataset_type == "llava_pretrain":
        print(
            f"[dataset] LLaVAPretrainDataset (check_image_files={args.llava_check_image_files!r}) ...",
            flush=True,
        )
        ds = LLaVAPretrainDataset(
            annotations_file=args.llava_annotations,
            image_root=args.image_root,
            check_image_files=args.llava_check_image_files,
        )
    else:
        ds = ImageCaptionJSONL(args.train_jsonl, image_root=args.image_root)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate,
        pin_memory=(args.device == "cuda"),
        drop_last=True,
    )

    steps_per_epoch = len(loader)
    total_optim, raw_epoch_budget = _optim_steps_from_duration(
        max_epochs=args.max_epochs,
        max_steps=args.max_steps,
        legacy_steps=args.steps,
        spe=steps_per_epoch,
    )
    if args.max_epochs is not None and args.max_steps is not None and args.steps is None and raw_epoch_budget is not None:
        if total_optim < raw_epoch_budget:
            print(
                f"[train] capping: max_steps={args.max_steps} is smaller than the "
                f"full max_epochs={args.max_epochs} budget "
                f"({raw_epoch_budget:,} steps) → training {total_optim:,} steps total"
            )
    if args.steps is not None:
        print(
            f"[train] mode=legacy_steps  total_optim_steps={total_optim:,}  "
            f"(dataloader: {len(ds):,} samples, {steps_per_epoch:,} steps/epoch @ batch={args.batch_size}, grad_accum={args.grad_accum})"
        )
    else:
        print(
            f"[train] dataloader: {len(ds):,} samples, {steps_per_epoch:,} steps/epoch "
            f"(batch={args.batch_size}, grad_accum={args.grad_accum})  "
            f"total_optim_steps={total_optim:,}  "
            f"(max_epochs={args.max_epochs!r}, max_steps={args.max_steps!r})"
        )

    wandb_mod = None
    if args.use_wandb:
        try:
            import wandb
        except ImportError as e:
            raise RuntimeError("use_wandb is true but the ``wandb`` package is not installed. "
                               "Run: pip install wandb") from e
        wandb_mod = wandb
        wb_dir = Path(args.output_dir) / "wandb"
        wb_dir.mkdir(parents=True, exist_ok=True)
        wandb_mod.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            entity=args.wandb_entity,
            tags=args.wandb_tags if args.wandb_tags else None,
            dir=str(wb_dir),
            config={
                "output_dir": args.output_dir,
                "dataset_type": args.dataset_type,
                "dataset_len": len(ds),
                "steps_per_epoch": steps_per_epoch,
                "total_optim_steps": total_optim,
                "max_epochs": args.max_epochs,
                "max_steps": args.max_steps,
                "legacy_steps": args.steps,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "warmup_steps": args.warmup_steps,
                "warmup_type": args.warmup_type,
                "max_prompt_len": args.max_prompt_len,
                "max_response_len": args.max_response_len,
                "image_size": args.image_size,
                "dtype": args.dtype,
                "radio_version": args.radio_version,
                "ouro_name": args.ouro_name,
                "projector_hidden_mult": args.projector_hidden_mult,
                "projector_num_intermediate": args.projector_num_intermediate,
                "compile": args.compile,
                "compile_mode": args.compile_mode,
            },
        )
        r = wandb_mod.run
        try:
            if r is not None:
                url = getattr(r, "url", None) or (
                    r.get_url() if hasattr(r, "get_url") else None
                )
                if url:
                    print(f"[wandb] {url}")
                else:
                    print("[wandb] run started (login with ``wandb login`` if not set up).")
            else:
                print("[wandb] run started (no active run).")
        except Exception:
            print("[wandb] run started")

    optim = torch.optim.AdamW(
        model.trainable_parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, build_lr_lambda(args.warmup_steps, total_optim, args.warmup_type)
    )

    step = 0
    micro = 0
    optim.zero_grad(set_to_none=True)
    model_device = args.device
    out = None

    def _forward_batch(batch, pbar=None) -> object:
        nonlocal step, micro, out
        batch = {k: v.to(model_device, non_blocking=True) for k, v in batch.items()}
        if dtype is torch.bfloat16 or dtype is torch.float16:
            batch["pixel_values"] = batch["pixel_values"].to(dtype)
        out = model(**batch)
        loss = out.loss / args.grad_accum
        loss.backward()
        micro += 1

        if micro % args.grad_accum == 0:
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), args.grad_clip)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if pbar is not None and out is not None:
                pbar.set_postfix(
                    loss=f"{out.loss.item():.4f}",
                    step=f"{min(step, total_optim)}/{total_optim}",
                    lr=f"{sched.get_last_lr()[0]:.2e}",
                    refresh=False,
                )
            if step % args.log_every == 0 and out is not None:
                lr = sched.get_last_lr()[0]
                print(f"step {step:>7}/{total_optim} | loss {out.loss.item():.4f} | lr {lr:.2e}")
                if wandb_mod is not None:
                    wandb_mod.log(
                        {
                            "train/loss": float(out.loss.item()),
                            "train/lr": float(lr),
                            "train/epoch": float(step) / max(1, steps_per_epoch),
                        },
                        step=step,
                    )
            if step % args.save_every == 0 or step == total_optim:
                if out is not None:
                    ckpt = Path(args.output_dir) / f"projector_step{step}.pt"
                    torch.save(
                        {"projector": model.projector.state_dict(), "cfg": model.cfg.__dict__},
                        ckpt,
                    )
                    print(f"[save] {ckpt}")
                    if wandb_mod is not None:
                        wandb_mod.log(
                            {
                                "train/checkpoint_step": int(step),
                                "train/checkpoint_path": str(ckpt),
                            },
                            step=step,
                        )

    try:
        full_passes = total_optim // steps_per_epoch
        rem = total_optim - full_passes * steps_per_epoch
        for ep in range(full_passes):
            it = tqdm(
                loader,
                desc=f"train epoch {ep + 1}/{max(full_passes, 1)}",
                total=steps_per_epoch,
                leave=False,
                mininterval=0.3,
            )
            for batch in it:
                _forward_batch(batch, pbar=it)
                if step >= total_optim:
                    break
            it.close()
            if step >= total_optim:
                break
        if step < total_optim and rem > 0:
            tail_bar = tqdm(
                itertools.islice(loader, rem),
                desc="train (tail)",
                total=rem,
                leave=True,
                mininterval=0.3,
            )
            for batch in tail_bar:
                _forward_batch(batch, pbar=tail_bar)
                if step >= total_optim:
                    break
            tail_bar.close()
    finally:
        if wandb_mod is not None:
            wandb_mod.finish()
            print("[wandb] finished.")

    print("done.")


if __name__ == "__main__":
    main()
