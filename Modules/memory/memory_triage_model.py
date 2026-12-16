"""Modelo da fatia v1: encoder barato + blocos + cabecas de acao/ponteiro.

E a estrutura do plano com o encoder trocado por hashing de tokens:
embedding do bucket + tipo (trecho/memoria) + item + posicao (so nos
trechos), N blocos de TransformerEncoder (self-attention + FFN), pooling
por atencao proprio de cada cabeca, projecao e produto escalar escalado
para o ponteiro. Quando o LFM2.5-Encoder-350M entrar, ele substitui o
embedding de bucket; collate, blocos e cabecas nao mudam.

Requer torch (venv de treino, requirements-train.txt). Nao importar do
servico em producao.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from memory_triage_seq import ACTION_CLASSES, DEFAULT_MAX_POSITION
except ImportError:  # import como pacote (Modules.memory.*)
    from Modules.memory.memory_triage_seq import (  # type: ignore
        ACTION_CLASSES, DEFAULT_MAX_POSITION,
    )

N_ACTIONS = len(ACTION_CLASSES)


class AttentionPooling(nn.Module):
    """Pooling aprendido por item: softmax sobre os tokens do item."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D); mask: (B, L) bool -> (B, D)
        weights = self.score(x).squeeze(-1).masked_fill(~mask, float("-inf"))
        weights = torch.softmax(weights, dim=1)
        weights = torch.nan_to_num(weights, nan=0.0)
        return (x * weights.unsqueeze(-1)).sum(dim=1)


class TriageSeqModel(nn.Module):
    def __init__(self, vocab_size: int = 8192, d_model: int = 128,
                 n_blocks: int = 2, n_heads: int = 4, dropout: float = 0.1,
                 max_items: int = 64, max_position: int = DEFAULT_MAX_POSITION,
                 encoder_dim: int | None = None) -> None:
        super().__init__()
        self.d_model = d_model
        # encoder_dim -> embeddings reais do LFM (cache), projetados para
        # d_model; sem ele, embedding de bucket de hash (fatia barata).
        self.encoder_dim = encoder_dim
        if encoder_dim is not None:
            self.input_proj = nn.Linear(encoder_dim, d_model)
            self.token_emb = None
        else:
            self.input_proj = None
            self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.type_emb = nn.Embedding(2, d_model)
        self.item_emb = nn.Embedding(max_items, d_model)
        self.pos_emb = nn.Embedding(max_position + 1, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, activation="gelu", batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_blocks)
        self.norm = nn.LayerNorm(d_model)

        self.seg_pool = AttentionPooling(d_model)
        self.cand_pool = AttentionPooling(d_model)
        self.action_head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model, N_ACTIONS),
        )
        self.ptr_seg = nn.Linear(d_model, d_model)
        self.ptr_cand = nn.Linear(d_model, d_model)
        self._init()

    def _init(self) -> None:
        embs = [e for e in (self.token_emb, self.type_emb, self.item_emb,
                            self.pos_emb) if e is not None]
        for emb in embs:
            nn.init.normal_(emb.weight, std=0.02)
            if emb.padding_idx is not None:
                with torch.no_grad():
                    emb.weight[emb.padding_idx].zero_()

    def encode(self, batch: dict) -> torch.Tensor:
        if self.encoder_dim is not None:
            base = self.input_proj(batch["input_embs"].float())
        else:
            base = self.token_emb(batch["input_ids"])
        x = (base
             + self.type_emb(batch["type_ids"])
             + self.item_emb(batch["item_slot"].clamp(max=self.item_emb.num_embeddings - 1))
             + self.pos_emb(batch["pos_ids"].clamp(max=self.pos_emb.num_embeddings - 1)))
        x = self.blocks(x, src_key_padding_mask=~batch["attn_mask"])
        return self.norm(x)

    def forward(self, batch: dict) -> dict:
        h = self.encode(batch)                       # (B, L, D)
        seg_vec = _pool_items(h, batch, "seg_pool_mask", self.seg_pool)
        cand_vec = _pool_items(h, batch, "cand_pool_mask", self.cand_pool)
        action_logits = self.action_head(seg_vec)    # (B, S, 3)
        seg_proj = self.ptr_seg(seg_vec)
        cand_proj = self.ptr_cand(cand_vec)
        ptr_logits = torch.matmul(seg_proj, cand_proj.transpose(1, 2)) / (self.d_model ** 0.5)
        return {"action_logits": action_logits, "ptr_logits": ptr_logits,
                "seg_vec": seg_vec, "cand_vec": cand_vec}


def _pool_items(h: torch.Tensor, batch: dict, key: str,
                pooling: AttentionPooling) -> torch.Tensor:
    """Pool por item via mascaras (B, I, L)bool -> (B, I, D)."""
    mask = batch[key]                                # (B, I, L)
    scores = pooling.score(h).squeeze(-1)            # (B, L)
    scores = scores.unsqueeze(1).expand(-1, mask.size(1), -1)
    scores = scores.masked_fill(~mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    weights = torch.nan_to_num(weights, nan=0.0)
    return torch.matmul(weights, h)


def collate(encoded: Sequence[dict], device: str = "cpu") -> dict:
    """Episodios codificados -> tensores padronizados (batch de turnos)."""
    if not encoded:
        raise ValueError("collate precisa de ao menos um episodio")
    B = len(encoded)
    L = max(1, max(len(e["token_ids"]) for e in encoded))
    S = max(1, max(e["n_segments"] for e in encoded))
    C = max(1, max(e["n_candidates"] for e in encoded))

    input_ids = torch.zeros(B, L, dtype=torch.long)
    type_ids = torch.zeros(B, L, dtype=torch.long)
    item_slot = torch.zeros(B, L, dtype=torch.long)
    pos_ids = torch.zeros(B, L, dtype=torch.long)
    attn_mask = torch.zeros(B, L, dtype=torch.bool)
    seg_pool_mask = torch.zeros(B, S, L, dtype=torch.bool)
    cand_pool_mask = torch.zeros(B, C, L, dtype=torch.bool)
    action_labels = torch.full((B, S), -1, dtype=torch.long)
    action_weights = torch.zeros(B, S, dtype=torch.float32)
    seg_mask = torch.zeros(B, S, dtype=torch.bool)
    cand_mask = torch.zeros(B, C, dtype=torch.bool)
    ptr_targets = torch.zeros(B, S, C, dtype=torch.float32)

    for b, e in enumerate(encoded):
        n = len(e["token_ids"])
        if n:
            input_ids[b, :n] = torch.tensor(e["token_ids"], dtype=torch.long)
            type_ids[b, :n] = torch.tensor(e["type_ids"], dtype=torch.long)
            item_slot[b, :n] = torch.tensor(e["item_slot"], dtype=torch.long)
            pos_ids[b, :n] = torch.tensor(e["pos_ids"], dtype=torch.long)
            attn_mask[b, :n] = True
        for si in range(e["n_segments"]):
            start, end = e["spans"][si]
            if end > start:
                seg_pool_mask[b, si, start:end] = True
            seg_mask[b, si] = True
            action_labels[b, si] = e["action_labels"][si]
            action_weights[b, si] = e["action_weights"][si]
            for ci in e["pointer_targets"][si]:
                if 0 <= ci < C:
                    ptr_targets[b, si, ci] = 1.0
        for cj in range(e["n_candidates"]):
            start, end = e["spans"][e["n_segments"] + cj]
            if end > start:
                cand_pool_mask[b, cj, start:end] = True
            cand_mask[b, cj] = True

    def _t(x: torch.Tensor) -> torch.Tensor:
        return x.to(device)

    return {
        "input_ids": _t(input_ids), "type_ids": _t(type_ids),
        "item_slot": _t(item_slot), "pos_ids": _t(pos_ids),
        "attn_mask": _t(attn_mask),
        "seg_pool_mask": _t(seg_pool_mask), "cand_pool_mask": _t(cand_pool_mask),
        "action_labels": _t(action_labels), "action_weights": _t(action_weights),
        "seg_mask": _t(seg_mask), "cand_mask": _t(cand_mask),
        "ptr_targets": _t(ptr_targets),
    }


def triage_loss(out: dict, batch: dict, class_weights: torch.Tensor | None = None,
                ptr_weight: float = 1.0, binary_action: bool = False) -> dict:
    labels = batch["action_labels"]
    valid = labels >= 0
    if valid.any():
        # Binaria: MERGE sai da cabeca de acao (vira ADD na CE); a ligacao
        # com memorias continua supervisionada pelo ponteiro abaixo.
        ce_labels = torch.where(labels == ACTION_CLASSES.index("MERGE"),
                                torch.zeros_like(labels), labels) \
            if binary_action else labels
        ce = F.cross_entropy(
            out["action_logits"][valid], ce_labels[valid],
            weight=class_weights, reduction="none")
        w = batch["action_weights"][valid]
        action_loss = (ce * w).sum() / w.sum().clamp(min=1e-9)
    else:
        action_loss = out["action_logits"].sum() * 0.0

    merge_idx = (labels == ACTION_CLASSES.index("MERGE")) & valid
    if merge_idx.any():
        rows_idx = merge_idx.nonzero(as_tuple=True)[0]
        logits = out["ptr_logits"][merge_idx]        # (M, C)
        targets = batch["ptr_targets"][merge_idx]    # (M, C) multi-hot
        cand_valid = batch["cand_mask"][rows_idx]    # (M, C) por turno
        # CE sobre CANDIDATOS (softmax), nao BCE independente por candidato.
        # A BCE tratava cada candidato como decisao binaria isolada e produzia
        # probabilidades difusas que marcavam quase tudo como MERGE; o que a
        # tarefa pede e escolher entre candidatos (ranking), que e softmax.
        # Alvos multiplos viram distribuicao uniforme sobre os alvos.
        masked = logits.masked_fill(~cand_valid, float("-inf"))
        logp = torch.log_softmax(masked, dim=-1)
        logp = torch.nan_to_num(logp, nan=0.0, neginf=0.0)
        tgt = targets * cand_valid.float()
        denom = tgt.sum(dim=-1, keepdim=True)
        has_target = denom.squeeze(-1) > 0
        if has_target.any():
            tgt_norm = tgt[has_target] / denom[has_target]
            ptr_loss = -(tgt_norm * logp[has_target]).sum(dim=-1).mean()
        else:
            ptr_loss = out["ptr_logits"].sum() * 0.0
    else:
        ptr_loss = out["ptr_logits"].sum() * 0.0

    total = action_loss + ptr_weight * ptr_loss
    return {"loss": total, "action_loss": action_loss, "ptr_loss": ptr_loss}


def collate_cached(encoded: Sequence[dict], device: str = "cpu") -> dict:
    """Episodios com embeddings em cache -> tensores (mesmas mascaras)."""
    if not encoded:
        raise ValueError("collate_cached precisa de ao menos um episodio")
    B = len(encoded)
    lengths = [[int(a.shape[0]) for a in e["embs"]] for e in encoded]
    L = max(1, max(sum(ls) for ls in lengths))
    S = max(1, max(e["n_segments"] for e in encoded))
    C = max(1, max(e["n_candidates"] for e in encoded))
    dim = int(encoded[0]["embs"][0].shape[1]) if encoded[0]["embs"] else 0

    input_embs = torch.zeros(B, L, dim, dtype=torch.float32)
    type_ids = torch.zeros(B, L, dtype=torch.long)
    item_slot = torch.zeros(B, L, dtype=torch.long)
    pos_ids = torch.zeros(B, L, dtype=torch.long)
    attn_mask = torch.zeros(B, L, dtype=torch.bool)
    seg_pool_mask = torch.zeros(B, S, L, dtype=torch.bool)
    cand_pool_mask = torch.zeros(B, C, L, dtype=torch.bool)
    action_labels = torch.full((B, S), -1, dtype=torch.long)
    action_weights = torch.zeros(B, S, dtype=torch.float32)
    seg_mask = torch.zeros(B, S, dtype=torch.bool)
    cand_mask = torch.zeros(B, C, dtype=torch.bool)
    ptr_targets = torch.zeros(B, S, C, dtype=torch.float32)

    for b, e in enumerate(encoded):
        cursor = 0
        for slot, arr in enumerate(e["embs"]):
            n = int(arr.shape[0])
            if n == 0:
                continue
            is_seg = slot < e["n_segments"]
            # Conversao direta na atribuicao: astype antes criava um
            # temporario float32 e copiava duas vezes.
            input_embs[b, cursor:cursor + n] = torch.as_tensor(
                arr, dtype=torch.float32)
            type_ids[b, cursor:cursor + n] = 0 if is_seg else 1
            item_slot[b, cursor:cursor + n] = slot
            if is_seg:
                pos_ids[b, cursor:cursor + n] = torch.arange(
                    1, n + 1, dtype=torch.long).clamp(
                        max=DEFAULT_MAX_POSITION)
                seg_pool_mask[b, slot, cursor:cursor + n] = True
            else:
                cand_pool_mask[b, slot - e["n_segments"], cursor:cursor + n] = True
            attn_mask[b, cursor:cursor + n] = True
            cursor += n
        for si in range(e["n_segments"]):
            seg_mask[b, si] = True
            action_labels[b, si] = e["action_labels"][si]
            action_weights[b, si] = e["action_weights"][si]
            for ci in e["pointer_targets"][si]:
                if 0 <= ci < C:
                    ptr_targets[b, si, ci] = 1.0
        for cj in range(e["n_candidates"]):
            cand_mask[b, cj] = True

    def _t(x: torch.Tensor) -> torch.Tensor:
        return x.to(device)

    return {
        "input_embs": _t(input_embs), "type_ids": _t(type_ids),
        "item_slot": _t(item_slot), "pos_ids": _t(pos_ids),
        "attn_mask": _t(attn_mask),
        "seg_pool_mask": _t(seg_pool_mask), "cand_pool_mask": _t(cand_pool_mask),
        "action_labels": _t(action_labels), "action_weights": _t(action_weights),
        "seg_mask": _t(seg_mask), "cand_mask": _t(cand_mask),
        "ptr_targets": _t(ptr_targets),
    }


@torch.no_grad()
def predict(model: nn.Module, encoded: Sequence[dict],
            batch_size: int = 32, encoder: str = "hash") -> list[dict]:
    model.eval()
    results: list[dict] = []
    for i in range(0, len(encoded), batch_size):
        chunk = encoded[i:i + batch_size]
        batch = collate_cached(chunk) if encoder == "cached" else collate(chunk)
        out = model(batch)
        probs = torch.softmax(out["action_logits"], dim=-1)
        # Ponteiro = distribuicao sobre CANDIDATOS (mesma familia da perda).
        # Sigmoid por candidato nao e comparavel entre turnos com 3 e com 24
        # candidatos; softmax e, e e o que as metricas de ranking esperam.
        ptr_all = torch.softmax(out["ptr_logits"], dim=-1)
        for b, e in enumerate(chunk):
            n_seg = e["n_segments"]
            n_cand = e["n_candidates"]
            ptr = ptr_all[b, :n_seg, :n_cand]
            results.append({
                "action_probs": probs[b, :n_seg].tolist(),
                "ptr_probs": ptr.tolist(),
            })
    return results


__all__ = ["TriageSeqModel", "AttentionPooling", "collate", "collate_cached",
           "triage_loss", "predict"]
