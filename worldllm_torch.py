"""Optional PyTorch/CUDA backend for worldllm.

The NumPy/autograd backend is still the canonical checkpoint format.  This
module mirrors the tiny transformer in PyTorch, trains on CUDA/MPS when
available, and copies the weights back into the NumPy parameter dictionary so
the dashboard, Atlas, sampling and checkpoints keep working unchanged.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F


class TorchWorldModel:
    def __init__(self, config, device: str, dtype: str = "float32"):
        self.config = config
        self.device = torch.device(device)
        self.dtype = torch.float64 if dtype == "float64" else torch.float32
        self.p: Dict[str, torch.nn.Parameter] = {}

    def _make(self, name: str, value, dtype=None):
        array = np.asarray(value)
        tensor = torch.as_tensor(array, dtype=dtype or self.dtype, device=self.device).clone()
        self.p[name] = torch.nn.Parameter(tensor)

    def load_numpy(self, params: Dict[str, np.ndarray]) -> None:
        with torch.no_grad():
            for name, value in params.items():
                tensor = torch.as_tensor(np.asarray(value), dtype=self.dtype, device=self.device)
                if name in self.p:
                    self.p[name].copy_(tensor)
                else:
                    self._make(name, tensor)

    def forward(self, idx: torch.Tensor, train: bool = False) -> torch.Tensor:
        config = self.config
        B, T = idx.shape
        C = config.n_embd
        H = config.n_head
        D = C // H
        x = self.p["token_embedding"][idx] + self.p["position_embedding"][:T].unsqueeze(0)
        dropout = float(getattr(config, "dropout", 0.0))
        if train and dropout > 0:
            x = F.dropout(x, p=dropout, training=True)
        for i in range(config.n_layer):
            prefix = f"blocks.{i}"
            ln1 = F.layer_norm(
                x, (C,), weight=self.p.get(f"{prefix}.ln1.g"), bias=self.p.get(f"{prefix}.ln1.b")
            )
            qkv = ln1 @ self.p[f"{prefix}.attn.wqkv"]
            if config.bias:
                qkv = qkv + self.p[f"{prefix}.attn.bqkv"]
            q, k, v = qkv[..., :C], qkv[..., C : 2 * C], qkv[..., 2 * C :]
            q = q.reshape(B, T, H, D).transpose(1, 2)
            k = k.reshape(B, T, H, D).transpose(1, 2)
            v = v.reshape(B, T, H, D).transpose(1, 2)
            scores = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(D))
            mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=idx.device))
            scores = scores.masked_fill(~mask, -1e9)
            att = torch.softmax(scores, dim=-1)
            if train and dropout > 0:
                att = F.dropout(att, p=dropout, training=True)
            y = (att @ v).transpose(1, 2).reshape(B, T, C)
            y = y @ self.p[f"{prefix}.attn.wproj"]
            if config.bias:
                y = y + self.p[f"{prefix}.attn.bproj"]
            x = x + y
            ln2 = F.layer_norm(
                x, (C,), weight=self.p.get(f"{prefix}.ln2.g"), bias=self.p.get(f"{prefix}.ln2.b")
            )
            h = ln2 @ self.p[f"{prefix}.mlp.w1"]
            if config.bias:
                h = h + self.p[f"{prefix}.mlp.b1"]
            h = F.gelu(h, approximate="tanh")
            h = h @ self.p[f"{prefix}.mlp.w2"]
            if config.bias:
                h = h + self.p[f"{prefix}.mlp.b2"]
            if train and dropout > 0:
                h = F.dropout(h, p=dropout, training=True)
            x = x + h
        x = F.layer_norm(
            x, (C,), weight=self.p.get("lnf.g"), bias=self.p.get("lnf.b")
        )
        if config.tie_weights:
            return x @ self.p["token_embedding"].T
        return x @ self.p["lm_head"]


class TorchTrainer:
    def __init__(self, params: Dict[str, np.ndarray], model_config, train_config, device: str):
        self.config = model_config
        self.train_config = train_config
        self.device = torch.device(device)
        self.model = TorchWorldModel(
            model_config, device, dtype=getattr(train_config, "dtype", "float32")
        )
        self.model.load_numpy(params)
        self.grad_accum = max(1, int(train_config.grad_accum))
        self.optimizer = torch.optim.AdamW(
            list(self.model.p.values()),
            lr=float(train_config.lr),
            betas=(float(train_config.beta1), float(train_config.beta2)),
            eps=1e-8,
            weight_decay=float(train_config.weight_decay),
        )
        self.last_loss = 0.0
        self._loss_sum = 0.0
        if self.device.type == "cuda":
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            except Exception:
                pass

    def begin_step(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        self._loss_sum = 0.0

    def accumulate(self, x: np.ndarray, y: np.ndarray, token_weights=None) -> None:
        xb = torch.as_tensor(x, dtype=torch.long, device=self.device)
        yb = torch.as_tensor(y, dtype=torch.long, device=self.device)
        logits = self.model.forward(xb, train=True)
        flat_logits = logits.reshape(-1, self.config.vocab_size)
        target = yb.reshape(-1)
        loss = F.cross_entropy(flat_logits, target, reduction="none")
        if token_weights is not None:
            weight_tensor = torch.as_tensor(
                np.asarray(token_weights), dtype=loss.dtype, device=self.device
            )
            weights = weight_tensor[target]
            loss = (loss * weights).sum() / torch.clamp(weights.sum(), min=1e-8)
        else:
            loss = loss.mean()
        if self.train_config.l1_lambda:
            for parameter in self.model.p.values():
                if parameter.ndim >= 2:
                    loss = loss + float(self.train_config.l1_lambda) * torch.abs(parameter).sum()
        if self.train_config.l2_lambda:
            for parameter in self.model.p.values():
                if parameter.ndim >= 2:
                    loss = loss + float(self.train_config.l2_lambda) * (parameter * parameter).sum()
        self._loss_sum += float(loss.detach())
        (loss / self.grad_accum).backward()

    def finish_step(self, lr: float, grad_clip: float) -> float:
        for group in self.optimizer.param_groups:
            group["lr"] = float(lr)
        parameters = [p for p in self.model.p.values() if p.grad is not None]
        if parameters:
            total_norm = torch.sqrt(
                torch.sum(torch.stack([p.grad.detach().norm(2) ** 2 for p in parameters]))
            )
            torch.nn.utils.clip_grad_norm_(parameters, float(grad_clip))
        else:
            total_norm = torch.tensor(0.0, device=self.device)
        self.optimizer.step()
        self.last_loss = self._loss_sum / self.grad_accum
        return float(total_norm)

    def sync_to_numpy(self, params: Dict[str, np.ndarray]) -> None:
        with torch.no_grad():
            for name, parameter in self.model.p.items():
                if name not in params:
                    continue
                target = np.asarray(params[name])
                source = parameter.detach().to("cpu").numpy()
                if target.shape != source.shape:
                    continue
                target[...] = source.astype(target.dtype, copy=False)
