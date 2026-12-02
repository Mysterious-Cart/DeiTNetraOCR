#!/usr/bin/env python3
"""Quick 2-step training smoke test to verify gate logging."""

import os
import sys
import tempfile
import torch
import yaml

# Set up the environment
os.environ["PYTHONPATH"] = "C:/Users/soeng/Documents/Projects/DeiTNetraOCR/src"
os.environ.pop("PYTHONHOME", None)

# Create a minimal test dataset
def create_test_dataset():
    # Create a temporary directory for test data
    test_dir = tempfile.mkdtemp()
    
    # Create a minimal manifest (20 lines)
    manifest_path = os.path.join(test_dir, "test.tsv")
    with open(manifest_path, "w") as f:
        f.write("path\ttext\n")
        for i in range(20):
            f.write(f"test_{i}.jpg\tខ្ញុំអាចអានភាសាខ្មែរ\n")
    
    # Create a minimal vocab file
    vocab_path = os.path.join(test_dir, "vocab.json")
    chars = "ខ្ញុំអាចអានភាសាខ្មែរ \n"
    vocab = {c: i+4 for i, c in enumerate(chars)}
    vocab["<pad>"] = 0
    vocab["<unk>"] = 1
    vocab["<sos>"] = 2
    vocab["<eos>"] = 3
    
    import json
    with open(vocab_path, "w") as f:
        json.dump(vocab, f)
    
    # Create dummy images
    for i in range(20):
        img_path = os.path.join(test_dir, f"test_{i}.jpg")
        torch.save(torch.randn(1, 64, 512), img_path.replace(".jpg", ".pt"))
    
    return test_dir, manifest_path, vocab_path

# Create test dataset
test_dir, manifest_path, vocab_path = create_test_dataset()

# Create a minimal config
config = {
    "model": {
        "vocab_size": 2101,
        "d_model": 384,
        "nhead": 8,
        "num_encoder_layers": 6,
        "num_decoder_layers": 2,
        "dim_feedforward": 1024,
        "decoder_dim_feedforward": 1536,
        "dropout": 0.1,
        "patch_size": 8,
        "stem_layers": 1,
        "in_channels": 1,
        "max_tokens_per_line": 2048,
        "max_factor": 16,
        "max_decode_len": 512,
        "enc_d_model": 0,
        "enc_layers": 0,
        "mem_proj": True,
        "pos_max_h": 64,
        "pos_max_w": 2048,
        "pos_mode": "table",
        "pos_freqs": 16,
        "qk_norm": False,
        "layer_scale_init": 0.01,
        "pad_id": 0,
        "sos_id": 2,
        "eos_id": 3,
        "unk_id": 1,
    },
    "train": {
        "epochs": 1,
        "batch_tokens": 1024,
        "max_batch_images": 4,
        "base_lr": 5e-4,
        "min_lr": 5e-5,
        "warmup_epochs": 0,
        "scheduler": "constant",
        "grad_clip_norm": 1.0,
        "seed": 42,
    },
    "data": {
        "num_workers": 0,
        "train_manifest": "",
        "dev_manifest": "",
    },
    "tokenizer": {
        "char2idx_json": "",
    },
}

# Save config
config_path = os.path.join(test_dir, "config.yaml")
with open(config_path, "w") as f:
    yaml.dump(config, f)

# Run training with max-steps=2
cmd = f"""cd C:/Users/soeng/Documents/Projects/DeiTNetraOCR && \
C:/Users/soeng/Documents/Projects/CrPuOCR/.venv/Scripts/python.exe -m deitnetra.cli.train \
--config {config_path} \
--train-manifest {manifest_path} \
--dev-manifest {manifest_path} \
--out-dir {test_dir} \
--epochs 1 \
--max-steps 2 \
--device cpu"""

print("Running 2-step training smoke test...")
print(f"Command: {cmd}")

# Execute
import subprocess
result = subprocess.run(cmd, shell=True, capture_output=True, text=True)

print("\n=== Training Output ===")
print(result.stdout)

if result.stderr:
    print("\n=== Errors ===")
    print(result.stderr)

# Look for the gate line
if "gate:" in result.stdout:
    print("\n✅ Gate logging found in output!")
    for line in result.stdout.split("\n"):
        if "gate:" in line:
            print(f"  Gate line: {line}")
else:
    print("\n⚠️ No gate line found in output")

# Cleanup
import shutil
shutil.rmtree(test_dir)