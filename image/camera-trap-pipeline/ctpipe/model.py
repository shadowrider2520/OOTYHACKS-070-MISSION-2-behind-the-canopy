"""Classifier = backbone (fine-tuned) + cosine head. Shared by layers 3, 4 and 5."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import load_backbone
from .common import load_json


class CosineHead(nn.Module):
    """logits = s * cos(f, w_c). Cosine heads give better-calibrated max-softmax
    scores than a plain linear layer, which matters for the MSP gate in layer 4."""

    def __init__(self, dim: int, n_classes: int, scale: float = 30.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_classes, dim) * 0.01)
        self.log_scale = nn.Parameter(torch.tensor(float(np.log(scale))))

    def init_from(self, prototypes: torch.Tensor):
        with torch.no_grad():
            self.weight.copy_(F.normalize(prototypes, dim=-1))

    def forward(self, f):
        return self.log_scale.exp() * F.normalize(f, dim=-1) @ F.normalize(self.weight, dim=-1).T


class Classifier(nn.Module):
    def __init__(self, backbone_name: str, classes: list[str], dropout: float = 0.1):
        super().__init__()
        self.backbone = load_backbone(backbone_name)
        self.classes = list(classes)
        self.dropout = nn.Dropout(dropout)
        self.head = CosineHead(self.backbone.embed_dim, len(classes))

    def forward(self, x, return_features: bool = False):
        f = self.backbone(x)
        logits = self.head(self.dropout(f))
        return (logits, f) if return_features else logits


@torch.no_grad()
def run_model(model: Classifier, loader, device, temperature: float = 1.0):
    """-> logits (N,C), features (N,D, L2-normalised), labels (N,)"""
    model.eval()
    L, Fs, Y = [], [], []
    for x, y, _ in loader:
        x = x.to(device)
        logits, f = model(x, return_features=True)
        L.append((logits / temperature).float().cpu())
        Fs.append(F.normalize(f.float(), dim=-1).cpu())
        Y.append(y)
    return torch.cat(L).numpy(), torch.cat(Fs).numpy(), torch.cat(Y).numpy()


def softmax_np(logits):
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def energy_np(logits):
    m = logits.max(1)
    return m + np.log(np.exp(logits - m[:, None]).sum(1))  # higher = more "known"


def load_trained(model_dir: str | Path, device: str):
    model_dir = Path(model_dir)
    meta = load_json(model_dir / "meta.json")
    model = Classifier(meta["backbone"], meta["classes"])
    state = torch.load(model_dir / "best.pt", map_location="cpu")
    model.load_state_dict(state)
    model.to(device).eval()
    return model, meta
