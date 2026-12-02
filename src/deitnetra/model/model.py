"""DeiTNetraOCR top-level model.

Combines encoder and decoder with patchification and positional embeddings.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .context import BidirectionalContext
from .decoder import AutoregressiveDecoder, generate_padding_mask, generate_square_subsequent_mask
from .encoder import NativeResEncoder
from .patchify import PatchTokenizer, choose_downsample_factor, token_grid
from .pos import PositionalEmbed2D
from .layerscale import LayerScale, wrap_residual_layers, gamma_summary


class DeiTNetraOCR(nn.Module):
    """DeiT-encoder + Netra-decoder Khmer OCR model."""
    
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        
        # Resolve encoder width/depth
        enc_dim = int(config.enc_d_model) or config.d_model
        enc_layers = int(config.enc_layers) or config.num_encoder_layers
        self.enc_dim = enc_dim
        self.enc_layers = enc_layers
        
        self.patchify = PatchTokenizer(
            in_channels=config.in_channels,
            d_model=enc_dim,
            patch_size=config.patch_size,
            max_tokens=config.max_tokens_per_line,
            max_factor=config.max_factor,
            stem_layers=getattr(config, "stem_layers", 1),
        )
        
        # Positional embedding
        self.pos = PositionalEmbed2D(
            d_model=enc_dim, max_h=config.pos_max_h, max_w=config.pos_max_w
        )
        
        self.encoder = NativeResEncoder(
            d_model=enc_dim,
            nhead=config.nhead,
            num_layers=enc_layers,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
        )
        
        # Apply LayerScale to encoder if requested
        if getattr(config, "layer_scale_init", 0.0) > 0.0:
            wrap_residual_layers(self.encoder.layers.layers, enc_dim, config.layer_scale_init)
        
        # Memory adapter
        self.mem_proj = (
            nn.Linear(enc_dim, config.d_model)
            if (enc_dim != config.d_model and config.mem_proj)
            else None
        )
        
        # Optional Netra-style bidirectional context smoother.
        self.encoder_bilstm = (
            BidirectionalContext(
                config.d_model,
                layers=config.bilstm_layers,
                dropout=config.dropout,
            )
            if config.use_bilstm
            else None
        )
        
        self.decoder = AutoregressiveDecoder(
            vocab_size=config.vocab_size,
            emb_dim=config.d_model,
            nhead=config.nhead,
            num_layers=config.num_decoder_layers,
            pad_idx=config.pad_id,
            max_len=config.max_decode_len,
            dropout=config.dropout,
            qk_norm=config.qk_norm,
        )
        
        # Apply LayerScale to decoder if requested
        if getattr(config, "layer_scale_init", 0.0) > 0.0:
            wrap_residual_layers(self.decoder.decoder.layers, config.d_model, config.layer_scale_init)
    
    def encode_image(
        self, image: torch.Tensor, factor: float | None = None
    ) -> torch.Tensor:
        """Encode one native-resolution line image (C,H,W) or (1,C,H,W) -> (T, enc_dim)."""
        if image.dim() == 3:
            image = image.unsqueeze(0)
        if image.dim() != 4:
            raise ValueError(f"expected (C,H,W) or (1,C,H,W), got {tuple(image.shape)}")
        
        tokens, h_tok, w_tok = self.patchify.forward_with_grid(image, factor=factor)
        pos = self.pos.forward_flat(
            h_tok, w_tok, dtype=tokens.dtype,
            img_h=image.shape[-2], img_w=image.shape[-1], factor=factor,
        )
        n = min(pos.shape[0], tokens.shape[1])
        return tokens[0, :n] + pos[:n]
    
    def encode_batch(
        self, images: list[torch.Tensor], factors: list[float] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ragged images into padded memory.
        
        Returns:
            memory: (B, S, d_model) — decoder width.
            memory_key_padding_mask: (B, S) bool, True = padding
        """
        sequences = []
        for i, image in enumerate(images):
            factor = factors[i] if factors is not None else None
            sequences.append(self.encode_image(image, factor=factor))
        
        lengths = torch.tensor(
            [s.shape[0] for s in sequences],
            dtype=torch.long,
            device=sequences[0].device,
        )
        max_len = int(lengths.max())
        memory = sequences[0].new_zeros((len(sequences), max_len, self.enc_dim))
        for i, seq in enumerate(sequences):
            memory[i, : seq.shape[0]] = seq
        
        mask = generate_padding_mask(lengths, max_len)
        memory = self.encoder(memory, key_padding_mask=mask)
        if self.mem_proj is not None:
            memory = self.mem_proj(memory)
        if self.encoder_bilstm is not None:
            # One flattened token sequence per line, as Netra's merge does.
            memory = memory.reshape(memory.size(0), -1, memory.size(-1))
            memory = self.encoder_bilstm(memory, mask)
        return memory, mask
    
    def forward(
        self,
        images: list[torch.Tensor],
        labels: torch.Tensor,
        label_lengths: torch.Tensor | None = None,
        tgt_in_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Teacher-forced forward.
        
        Args:
            images: list of (1,H,W) native-resolution tensors.
            labels: (B, L) token ids INCLUDING <sos> ... <eos>.
            label_lengths: (B,) true lengths, for the target padding mask.
            tgt_in_override: optional (B, L-1) decoder input.
            
        Returns:
            logits (B, L-1, vocab) aligned to labels[:, 1:].
        """
        memory, mem_mask = self.encode_batch(images)
        
        # Encoder-token dropout
        drop_p = float(getattr(self, "token_dropout", 0.0) or 0.0)
        if self.training and drop_p > 0.0:
            real = ~mem_mask
            rand = torch.rand(mem_mask.shape, device=mem_mask.device)
            drop = (rand < drop_p) & real
            mem_mask = mem_mask | drop
        
        tgt_in = labels[:, :-1] if tgt_in_override is None else tgt_in_override
        tgt_out = labels[:, 1:]
        
        # Decoder-input token dropout
        drop_in = float(getattr(self, "input_token_dropout", 0.0) or 0.0)
        if self.training and drop_in > 0.0:
            keep = (tgt_in != self.config.pad_id) & (tgt_in != self.config.sos_id) & (tgt_in != self.config.eos_id)
            hit = (torch.rand(tgt_in.shape, device=tgt_in.device) < drop_in) & keep
            tgt_in = tgt_in.masked_fill(hit, self.config.unk_id)
        
        tgt_mask = None
        if label_lengths is not None:
            tgt_mask = generate_padding_mask(label_lengths - 1, tgt_in.shape[1])
        
        logits = self.decoder(
            tgt_in,
            memory,
            memory_key_padding_mask=mem_mask,
            tgt_key_padding_mask=tgt_mask,
        )
        return logits
    
    @torch.no_grad()
    def greedy_decode(
        self,
        image: torch.Tensor,
        bos_id: int | None = None,
        eos_id: int | None = None,
        max_len: int | None = None,
        rep_penalty: float = 1.0,
    ) -> list[int]:
        """Greedy decode one image. Returns token ids excluding <sos>/<eos>."""
        self.eval()
        bos_id = self.config.sos_id if bos_id is None else bos_id
        eos_id = self.config.eos_id if eos_id is None else eos_id
        max_len = self.config.max_decode_len if max_len is None else max_len
        
        memory, mem_mask = self.encode_batch([image])
        ids = [bos_id]
        
        for _ in range(max_len):
            tgt = torch.tensor([ids], dtype=torch.long, device=memory.device)
            causal = generate_square_subsequent_mask(tgt.shape[1], device=memory.device)
            logits = self.decoder(tgt, memory, memory_key_padding_mask=mem_mask, tgt_mask=causal)
            step = logits[0, -1].float().clone()
            if rep_penalty and rep_penalty != 1.0:
                for t in set(ids):
                    if t in (self.config.pad_id, self.config.eos_id, bos_id):
                        continue
                    step[t] = step[t] / rep_penalty if step[t] > 0 else step[t] * rep_penalty
            nxt = int(step.argmax().item())
            if nxt == eos_id:
                break
            ids.append(nxt)
        
        return ids[1:]