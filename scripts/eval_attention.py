"""Evaluate a checkpoint on a manifest and dump attention / encoder diagnostics.

Loads a checkpoint, reports teacher-forced and greedy CER on the manifest, then
for every sample writes the deepest decoder cross-attention heatmap, overlay and
raw matrix plus per-layer encoder norms/cosines. A contact sheet is assembled so
a whole eval set can be inspected at a glance.

Usage:
    python scripts/eval_attention.py \
        --checkpoint artifacts/overfit500/best.pth \
        --config data/overfit500/config.yaml \
        --manifest data/test_manifest.tsv \
        --out-dir artifacts/eval_attention \
        --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deitnetra.config import Config  # noqa: E402
from deitnetra.data.batching import build_dataloader  # noqa: E402
from deitnetra.data.manifest import read_manifest  # noqa: E402
from deitnetra.data.preprocess import preprocess_image  # noqa: E402
from deitnetra.diagnostics.attention import capture_attention  # noqa: E402
from deitnetra.diagnostics.encoder import encoder_stats  # noqa: E402
from deitnetra.model.model import DeiTNetraOCR  # noqa: E402
from deitnetra.train.checkpoint import load_checkpoint  # noqa: E402
from deitnetra.train.evaluate import (  # noqa: E402
    compute_cer,
    evaluate_greedy,
    evaluate_teacher_forced,
)
from deitnetra.cli.tokenizer import SimpleTokenizer  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default="data/overfit500/config.yaml")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", default="artifacts/eval_attention")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=0, help="0 = all samples")
    p.add_argument("--max-steps", type=int, default=32)
    return p.parse_args()


def _label(index: int, target: str, pred: str | None) -> str:
    pred = pred or "<none>"
    return f"#{index}  target={target!r}  pred={pred!r}"


def _contact_sheet(rows: list[dict], sheet_path: Path, title: str) -> None:
    """Assemble original / overlay / heatmap tiles into one image."""
    if not rows:
        return
    tile_w, tile_h = 256, 48
    pad, header = 6, 22
    cols = 3
    width = cols * tile_w + (cols + 1) * pad
    height = header + len(rows) * (tile_h + pad) + pad
    sheet = Image.new("RGB", (width, height), (20, 20, 24))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 4), title, fill=(235, 235, 235))

    for r, row in enumerate(rows):
        y = header + r * (tile_h + pad)
        tiles = []
        for key in ("original", "overlay", "heatmap"):
            path = row.get(key)
            if path and Path(path).exists():
                tiles.append(Image.open(path).convert("RGB").resize((tile_w, tile_h)))
            else:
                tiles.append(Image.new("RGB", (tile_w, tile_h), (40, 40, 40)))
        for c, tile in enumerate(tiles):
            sheet.paste(tile, (pad + c * (tile_w + pad), y))

    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(sheet_path)


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    use_bf16 = device.type == "cuda"

    with open(args.config, "r", encoding="utf-8") as f:
        config = Config.from_dict(yaml.safe_load(f))
    tokenizer = SimpleTokenizer(config.tokenizer.char2idx_json)

    model = DeiTNetraOCR(config.model).to(device)
    load_checkpoint(args.checkpoint, model, device=device)
    model.eval()

    samples = read_manifest(args.manifest)
    if args.limit:
        samples = samples[: args.limit]
    print(f"Loaded {args.checkpoint} | {len(samples)} samples on {device}")

    loader = build_dataloader(
        samples,
        config.train.batch_tokens,
        config.train.max_batch_images,
        config.model.patch_size,
        config.model.max_tokens_per_line,
        tokenizer,
        config.model.max_decode_len,
        num_workers=0,
        shuffle=False,
        seed=config.train.seed,
        max_factor=config.model.max_factor,
        nhead=config.model.nhead,
    )

    tf = evaluate_teacher_forced(model, loader, tokenizer, device, use_bf16)
    greedy = evaluate_greedy(model, loader, tokenizer, device, use_bf16, len(samples))
    print(f"Teacher-forced CER: {tf:.4f}")
    print(f"Greedy CER: {greedy:.4f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_tag = Path(args.checkpoint).parent.name or "checkpoint"
    attn_root = out_dir / f"attention_{checkpoint_tag}"

    rows: list[dict] = []
    records: list[dict] = []
    for i, sample in enumerate(samples):
        with Image.open(sample.image_path) as img:
            image = preprocess_image(img)
            original = img.convert("RGB").resize((256, 48))
        original_path = out_dir / f"sample_{i:03d}_original.png"
        original.save(original_path)

        stats = encoder_stats(model, image.to(device))
        result = capture_attention(
            model,
            image.to(device),
            tokenizer,
            attn_root,
            epoch=0,
            sample_idx=i,
            max_steps=args.max_steps,
        )
        pred = result.get("caption") if "error" not in result else None
        cer = compute_cer([sample.text], [pred or ""]) if pred is not None else None
        record = {
            "index": i,
            "image": str(sample.image_path),
            "target": sample.text,
            "prediction": pred,
            "cer": cer,
            "encoder": stats,
            "attention": result,
        }
        records.append(record)
        rows.append(
            {
                "original": str(original_path),
                "overlay": result.get("overlay") if "error" not in result else None,
                "heatmap": result.get("heatmap") if "error" not in result else None,
            }
        )
        if "error" in result:
            print(f"  [{i}] attention error: {result['error']}")
        else:
            step_cos = stats.get("encoder_layer_cos", [])
            print(
                f"  [{i}] tokens={stats.get('memory_tokens')} "
                f"patch_cos={stats.get('patch_cos', 0):.3f} "
                f"enc_cos={step_cos[-1] if step_cos else float('nan'):.3f} "
                f"cer={0.0 if cer is None else cer:.3f}"
            )

    summary = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "teacher_forced_cer": tf,
        "greedy_cer": greedy,
        "samples": records,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    _contact_sheet(
        rows,
        out_dir / "contact_sheet.png",
        f"{args.checkpoint} | {args.manifest} | tf CER {tf:.4f} | greedy CER {greedy:.4f}",
    )

    layer_cos = [
        r["encoder"]["encoder_layer_cos"]
        for r in records
        if "error" not in r["encoder"] and r["encoder"].get("encoder_layer_cos")
    ]
    if layer_cos:
        n_layers = min(len(c) for c in layer_cos)
        print("Encoder mean pairwise cosine similarity (1.0 = collapsed):")
        for layer in range(n_layers):
            mean_cos = sum(c[layer] for c in layer_cos) / len(layer_cos)
            print(f"  layer {layer + 1}: {mean_cos:.4f}")
        mean_patch = sum(r["encoder"].get("patch_cos", 0.0) for r in records) / len(records)
        mean_norm = sum(
            r["encoder"].get("encoder_layer_norms", [0.0])[-1] for r in records
        ) / len(records)
        print(f"  patch tokens: cos={mean_patch:.4f}, last-layer norm={mean_norm:.3f}")
    print(f"Artifacts: {out_dir} | contact sheet: {out_dir / 'contact_sheet.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
