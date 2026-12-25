"""Lightweight Decoder-only Transformer for Generative Mix-Ranking (GenRec-SFT) with KV-cache."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

KVCache = List[Tuple[torch.Tensor, torch.Tensor]]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        norm = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * norm).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w3(F.silu(self.w1(x)) * self.w2(x)))


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask: Optional[torch.Tensor] = None
        if past_kv is not None:
            pk, pv = past_kv
            past_len = pk.shape[2]
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
            is_causal = False
            if seq_len > 1:
                attn_mask = torch.ones(
                    (seq_len, past_len + seq_len), dtype=torch.bool, device=q.device
                ).tril(diagonal=past_len)
        else:
            is_causal = True

        present = (k, v) if use_cache else None
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.out_proj(y), present

    def forward_split_prefix(
        self,
        x: torch.Tensor,
        prefix_kv: Tuple[torch.Tensor, torch.Tensor],
        gen_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        group_size: int = 1,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Exact two-stage attention over shared read-only prefix_kv (B_u, H, L_p, Dh) with zero KV copy."""
        bsz, seq_len, dim = x.shape
        pk, pv = prefix_kv
        b_u = pk.shape[0]
        m = int(group_size)
        if b_u * m != bsz:
            raise ValueError(f"Expected bsz ({bsz}) == b_u ({b_u}) * group_size ({m})")

        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B_u*M, H, T_q, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if gen_kv is not None:
            gk, gv = gen_kv
            gen_len = gk.shape[2]
            k_loc = torch.cat([gk, k], dim=2)
            v_loc = torch.cat([gv, v], dim=2)
        else:
            gen_len = 0
            k_loc, v_loc = k, v

        scale = 1.0 / math.sqrt(self.head_dim)
        # Stage A: attend (B_u, H, M*T_q, Dh) against un-replicated (B_u, H, L_p, Dh)
        q_grp = q.view(b_u, m, self.n_heads, seq_len, self.head_dim).transpose(1, 2).reshape(
            b_u, self.n_heads, m * seq_len, self.head_dim
        )
        scores_p = (torch.matmul(q_grp, pk.transpose(-2, -1)) * scale).float()  # (B_u, H, M*T_q, L_p)

        # Stage B: attend (B_u*M, H, T_q, Dh) against tiny local gen KV (L_g + T_q <= 6)
        scores_loc = (torch.matmul(q, k_loc.transpose(-2, -1)) * scale).float()
        if seq_len > 1:
            l_loc = k_loc.shape[2]
            causal_mask = torch.ones((seq_len, l_loc), dtype=torch.bool, device=q.device).tril(diagonal=gen_len)
            scores_loc = scores_loc.masked_fill(~causal_mask, float("-inf"))
        scores_loc_grp = scores_loc.view(b_u, m, self.n_heads, seq_len, -1).transpose(1, 2).reshape(
            b_u, self.n_heads, m * seq_len, -1
        )

        # Exact FP32 online Log-Sum-Exp merge across prefix and local keys
        m_p = scores_p.amax(dim=-1, keepdim=True)
        m_loc = scores_loc_grp.amax(dim=-1, keepdim=True)
        m_max = torch.maximum(m_p, m_loc)
        exp_p = torch.exp(scores_p - m_max)
        exp_loc = torch.exp(scores_loc_grp - m_max)
        denom = (exp_p.sum(dim=-1, keepdim=True) + exp_loc.sum(dim=-1, keepdim=True)).clamp_min(1e-12)
        w_p = exp_p / denom
        w_loc_grp = exp_loc / denom
        if self.training and self.dropout > 0.0:
            w_p = F.dropout(w_p, p=self.dropout, training=True)
            w_loc_grp = F.dropout(w_loc_grp, p=self.dropout, training=True)

        out_p = torch.matmul(w_p.to(pv.dtype), pv).float()  # (B_u, H, M*T_q, Dh)
        out_p = out_p.view(b_u, self.n_heads, m, seq_len, self.head_dim).transpose(1, 2).reshape(
            bsz, self.n_heads, seq_len, self.head_dim
        )
        w_loc = w_loc_grp.view(b_u, self.n_heads, m, seq_len, -1).transpose(1, 2).reshape(
            bsz, self.n_heads, seq_len, -1
        )
        out_loc = torch.matmul(w_loc.to(v_loc.dtype), v_loc).float()
        y = (out_p + out_loc).to(q.dtype).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        present_gen = (k_loc, v_loc) if use_cache else None
        return self.out_proj(y), present_gen


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, present = self.attn(self.norm1(x), past_kv=past_kv, use_cache=use_cache)
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x, present

    def forward_split_prefix(
        self,
        x: torch.Tensor,
        prefix_kv: Tuple[torch.Tensor, torch.Tensor],
        gen_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        group_size: int = 1,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, present_gen = self.attn.forward_split_prefix(
            self.norm1(x), prefix_kv=prefix_kv, gen_kv=gen_kv, group_size=group_size, use_cache=use_cache
        )
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x, present_gen


class PEPNetGateNU(nn.Module):
    """Lightweight POSO/PEPNet Gate NU: 2 * sigmoid(MLP(sg(user_feat))), initialized to ~1.0."""

    def __init__(self, user_feat_dim: int, d_model: int, hidden_dim: Optional[int] = None) -> None:
        super().__init__()
        h_dim = int(hidden_dim) if hidden_dim is not None else min(64, max(16, int(d_model) // 6))
        self.net = nn.Sequential(
            nn.LayerNorm(int(user_feat_dim)),
            nn.Linear(int(user_feat_dim), h_dim),
            nn.SiLU(),
            nn.Linear(h_dim, 2 * int(d_model)),
        )
        self.reset_gate_identity()

    def reset_gate_identity(self) -> None:
        """Zero-init final projection so 2 * sigmoid(0) == 1.0 for smooth warm-start."""
        final = self.net[-1]
        assert isinstance(final, nn.Linear)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(self, user_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Stop-gradient on user prior input (PEPNet ch24 §24.3) to protect shared backbone gradients
        raw = self.net(user_features.detach())
        gates = 2.0 * torch.sigmoid(raw)
        return gates.chunk(2, dim=-1)


class GenRecDecoder(nn.Module):
    """Scalable Decoder-only Transformer for Semantic ID sequence generation."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 128,
        max_seq_len: int = 128,
        dropout: float = 0.1,
        pad_token_id: int = 0,
        user_feat_dim: int = 0,
        use_pepnet_gate: bool = False,
        use_dual_feedback_tokens: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.user_feat_dim = max(0, int(user_feat_dim))
        self.use_pepnet_gate = bool(use_pepnet_gate) and self.user_feat_dim > 0
        self.use_dual_feedback_tokens = bool(use_dual_feedback_tokens)

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.user_proj = (
            nn.Linear(self.user_feat_dim, d_model) if self.user_feat_dim > 0 else None
        )
        self.pepnet_gate = (
            PEPNetGateNU(self.user_feat_dim, d_model) if self.use_pepnet_gate else None
        )
        # 0: neutral/BOS/PAD/generated, 1: positive feedback, 2: negative/hate feedback
        self.feedback_emb = (
            nn.Embedding(3, d_model, padding_idx=0) if self.use_dual_feedback_tokens else None
        )
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)
        if self.pepnet_gate is not None:
            self.pepnet_gate.reset_gate_identity()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _prepare_user_features(
        self, x: torch.Tensor, user_features: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        if user_features is None or self.user_feat_dim <= 0:
            return None
        uf = user_features.to(device=x.device, dtype=x.dtype)
        if uf.ndim == 1:
            uf = uf.unsqueeze(0)
        if uf.shape[-1] > self.user_feat_dim:
            uf = uf[:, : self.user_feat_dim]
        if uf.shape[0] == 1 and x.shape[0] > 1:
            uf = uf.expand(x.shape[0], -1)
        return uf

    def _inject_user_bias(
        self,
        x: torch.Tensor,
        uf: Optional[torch.Tensor],
        past_len: int = 0,
    ) -> torch.Tensor:
        """Project user side-features as conditional bias on token 0 (prefill only)."""
        if self.user_proj is None or uf is None or past_len != 0:
            return x
        u_bias = self.user_proj(uf).unsqueeze(1)  # (B, 1, D)
        prefix = x[:, :1, :] + u_bias
        return torch.cat([prefix, x[:, 1:, :]], dim=1) if x.shape[1] > 1 else prefix

    def _inject_feedback_emb(
        self, x: torch.Tensor, feedback_ids: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if self.feedback_emb is None or feedback_ids is None:
            return x
        fb = feedback_ids.to(device=x.device, dtype=torch.long).clamp(0, 2)
        return x + self.feedback_emb(fb).to(dtype=x.dtype)

    def _compute_pepnet_gates(
        self, uf: Optional[torch.Tensor]
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.pepnet_gate is None or uf is None:
            return None, None
        return self.pepnet_gate(uf)

    def forward_with_cache(
        self,
        input_ids: torch.Tensor,
        past_kvs: Optional[KVCache] = None,
        user_features: Optional[torch.Tensor] = None,
        feedback_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, KVCache]:
        """Incremental forward pass with KV-cache for fast autoregressive beam decoding."""
        bsz, seq_len = input_ids.shape
        past_len = past_kvs[0][0].shape[2] if past_kvs is not None else 0
        if past_len + seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {past_len + seq_len} exceeds max_seq_len={self.max_seq_len}"
            )

        pos = torch.arange(past_len, past_len + seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.token_emb(input_ids) + self.pos_emb(pos)
        x = self._inject_feedback_emb(x, feedback_ids)
        uf = self._prepare_user_features(x, user_features)
        gate_in, gate_out = self._compute_pepnet_gates(uf)
        x = self._inject_user_bias(x, uf, past_len=past_len)
        if gate_in is not None:
            x = x * gate_in.unsqueeze(1)
        x = self.drop(x)
        new_kvs: KVCache = []
        for idx, block in enumerate(self.blocks):
            pkv = past_kvs[idx] if past_kvs is not None else None
            x, present = block(x, past_kv=pkv, use_cache=True)
            assert present is not None
            new_kvs.append(present)
        h = self.norm(x)
        if gate_out is not None:
            h = h * gate_out.unsqueeze(1)
        logits = self.lm_head(h)
        return logits, new_kvs

    def forward_split_prefix(
        self,
        input_ids: torch.Tensor,
        prefix_kvs: KVCache,
        gen_kvs: Optional[KVCache] = None,
        group_size: int = 1,
        user_features: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KVCache]]:
        """Zero-copy shared-prefix forward pass: prefix_kvs stays (B_u, H, L_p, Dh) while input_ids is (B_u*M, T_q)."""
        bsz, seq_len = input_ids.shape
        prefix_len = prefix_kvs[0][0].shape[2]
        gen_len = gen_kvs[0][0].shape[2] if gen_kvs is not None else 0
        past_len = prefix_len + gen_len
        if past_len + seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {past_len + seq_len} exceeds max_seq_len={self.max_seq_len}"
            )

        pos = torch.arange(past_len, past_len + seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.token_emb(input_ids) + self.pos_emb(pos)
        b_u = prefix_kvs[0][0].shape[0]
        m = int(group_size)
        gate_in: Optional[torch.Tensor] = None
        gate_out: Optional[torch.Tensor] = None
        if self.pepnet_gate is not None and user_features is not None and self.user_feat_dim > 0:
            uf_raw = user_features.to(device=x.device, dtype=x.dtype)
            if uf_raw.ndim == 1:
                uf_raw = uf_raw.unsqueeze(0)
            uf_raw = uf_raw[:, : self.user_feat_dim]
            if uf_raw.shape[0] == b_u and m > 1:
                g_in_u, g_out_u = self.pepnet_gate(uf_raw)
                gate_in = g_in_u.repeat_interleave(m, dim=0)
                gate_out = g_out_u.repeat_interleave(m, dim=0)
            else:
                if uf_raw.shape[0] == 1 and bsz > 1:
                    uf_raw = uf_raw.expand(bsz, -1)
                gate_in, gate_out = self.pepnet_gate(uf_raw)
        if gate_in is not None:
            x = x * gate_in.unsqueeze(1)
        x = self.drop(x)
        new_gen_kvs: Optional[KVCache] = [] if use_cache else None
        for idx, block in enumerate(self.blocks):
            gkv = gen_kvs[idx] if gen_kvs is not None else None
            x, present_g = block.forward_split_prefix(
                x, prefix_kv=prefix_kvs[idx], gen_kv=gkv, group_size=m, use_cache=use_cache
            )
            if new_gen_kvs is not None:
                assert present_g is not None
                new_gen_kvs.append(present_g)
        h = self.norm(x)
        if gate_out is not None:
            h = h * gate_out.unsqueeze(1)
        logits = self.lm_head(h)
        return logits, new_gen_kvs

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        user_features: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
        feedback_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seq_len = input_ids.shape
        if seq_len > self.max_seq_len:
            input_ids = input_ids[:, -self.max_seq_len :]
            if targets is not None:
                targets = targets[:, -self.max_seq_len :]
            if feedback_ids is not None:
                feedback_ids = feedback_ids[:, -self.max_seq_len :]
            seq_len = self.max_seq_len

        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.token_emb(input_ids) + self.pos_emb(pos)
        x = self._inject_feedback_emb(x, feedback_ids)
        uf = self._prepare_user_features(x, user_features)
        gate_in, gate_out = self._compute_pepnet_gates(uf)
        x = self._inject_user_bias(x, uf, past_len=0)
        if gate_in is not None:
            x = x * gate_in.unsqueeze(1)
        x = self.drop(x)
        for block in self.blocks:
            x, _ = block(x, past_kv=None, use_cache=False)
        h = self.norm(x)
        if gate_out is not None:
            h = h * gate_out.unsqueeze(1)
        logits = self.lm_head(h)

        loss = None
        if targets is not None:
            if sample_weights is None:
                loss = F.cross_entropy(
                    logits.reshape(-1, self.vocab_size),
                    targets.reshape(-1),
                    ignore_index=self.pad_token_id,
                )
            else:
                per_tok = F.cross_entropy(
                    logits.reshape(-1, self.vocab_size),
                    targets.reshape(-1),
                    ignore_index=self.pad_token_id,
                    reduction="none",
                ).view(bsz, seq_len)
                valid_mask = (targets != self.pad_token_id).float()
                per_sample = (per_tok * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp_min(1.0)
                w = sample_weights.to(device=logits.device, dtype=per_sample.dtype)
                loss = (per_sample * w).sum() / w.sum().clamp_min(1e-6)
        return logits, loss
