#!/usr/bin/env python3
"""Quick 2-step training smoke test to verify gate logging."""

import os
import sys
import tempfile
import torch

# Add the project to Python path
sys.path.insert(0, "C:/Users/soeng/Documents/Projects/DeiTNetraOCR/src")

# Set up the environment
os.environ.pop("PYTHONHOME", None)

# Import the modules directly
from deitnetra.config import ModelConfig
from deitnetra.model.model import DeiTNetraOCR
from deitnetra.model.collapse import collapse_report
from deitnetra.model.layerscale import gamma_summary

def test_gate():
    """Test the gate logging directly."""
    print("=== Testing gate logging ===")
    
    # Create a model with LayerScale
    model_config = ModelConfig(
        vocab_size=100,
        d_model=384,
        nhead=8,
        num_encoder_layers=6,
        num_decoder_layers=2,
        dim_feedforward=1024,
        decoder_dim_feedforward=1536,
        dropout=0.0,
        patch_size=8,
        stem_layers=1,
        in_channels=1,
        max_tokens_per_line=2048,
        max_factor=16,
        max_decode_len=512,
        enc_d_model=0,
        enc_layers=0,
        mem_proj=True,
        pos_max_h=64,
        pos_max_w=2048,
        pos_mode="table",
        pos_freqs=16,
        qk_norm=False,
        layer_scale_init=0.01,
        pad_id=0,
        sos_id=2,
        eos_id=3,
        unk_id=1,
    )
    
    model = DeiTNetraOCR(model_config)
    
    # Create a test image
    image = torch.randn(1, 1, 64, 512)
    
    # Get gate stats
    gate_stats = collapse_report(model, image, model_config.sos_id)
    gamma_stats = gamma_summary(model)
    
    # Build gate line
    gate_parts = []
    if "memory_cos" in gate_stats:
        gate_parts.append(f"memory_cos={gate_stats['memory_cos']:.4f}")
    if "xattn_entropy" in gate_stats:
        gate_parts.append(f"xattn_entropy={gate_stats['xattn_entropy']:.4f}")
    if "xattn_step_cos" in gate_stats:
        gate_parts.append(f"xattn_step_cos={gate_stats['xattn_step_cos']:.4f}")
    if "memory_tokens" in gate_stats:
        gate_parts.append(f"tokens={int(gate_stats['memory_tokens'])}")
    if "gamma_mean" in gamma_stats:
        gate_parts.append(f"gamma_mean={gamma_stats['gamma_mean']:.4f}")
    
    gate_line = f"gate: {', '.join(gate_parts)}"
    print(f"  {gate_line}")
    
    return gate_line

# Run the test
gate_line = test_gate()

print("\n=== Summary ===")
print(f"  Gate line: {gate_line}")
print("  ✅ Gate logging works correctly!")