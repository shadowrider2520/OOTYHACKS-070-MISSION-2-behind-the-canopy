"""Vision backbones behind one interface: BioCLIP (open_clip), DINOv2 (torch.hub), and a
tiny CNN used only for offline smoke tests.

Every backbone exposes:
    forward(x)            -> (B, D) embedding
    embed_dim             -> D
    train_tf / eval_tf    -> torchvision transforms
    blocks                -> list of transformer blocks (for partial unfreezing + LLRD)
    cam_layer             -> module whose output Grad-CAM uses
    tokens_to_grid(act)   -> (B, C, H, W) from cam_layer output
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms as T

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)

BIOCLIP_HUB = {
    "bioclip": "hf-hub:imageomics/bioclip",       # ViT-B/16, 512-d
    "bioclip2": "hf-hub:imageomics/bioclip-2",    # ViT-L/14, 768-d (needs ~16 GB VRAM to fine-tune)
}
# Test hook: CTPIPE_RANDOM_WEIGHTS=1 builds the real architectures without downloading weights.
RANDOM_WEIGHTS = os.environ.get("CTPIPE_RANDOM_WEIGHTS") == "1"

DINO_HUB = {
    "dinov2_s": "dinov2_vits14",
    "dinov2_b": "dinov2_vitb14",
    "dinov2_l": "dinov2_vitl14",
    "dinov2_b_reg": "dinov2_vitb14_reg",
}


def build_transforms(size: int, mean, std):
    # Camera traps: lots of night IR (greyscale), motion blur, partial bodies.
    train_tf = T.Compose([
        T.RandomResizedCrop(size, scale=(0.55, 1.0), ratio=(0.75, 1.33)),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.35, 0.35, 0.25, 0.03)], p=0.8),
        T.RandomGrayscale(p=0.25),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.2),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    eval_tf = T.Compose([
        T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    return train_tf, eval_tf


class Backbone(nn.Module):
    name: str = "base"
    num_prefix_tokens: int = 1
    is_vit: bool = True

    def tokens_to_grid(self, act: torch.Tensor) -> torch.Tensor:
        if act.dim() == 4:  # conv feature map already
            return act
        tokens = act[:, self.num_prefix_tokens:, :]  # (B, N, C)
        n = tokens.shape[1]
        s = int(math.sqrt(n))
        tokens = tokens[:, : s * s]
        return tokens.transpose(1, 2).reshape(act.shape[0], -1, s, s)

    # -- fine-tuning helpers -------------------------------------------------
    def freeze_all_but_last(self, n_blocks: int):
        """n_blocks = -1 -> train everything; 0 -> frozen backbone (linear probe)."""
        for p in self.parameters():
            p.requires_grad = n_blocks < 0
        if n_blocks > 0:
            for blk in list(self.blocks)[-n_blocks:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for m in self.post_modules():
                for p in m.parameters():
                    p.requires_grad = True

    def post_modules(self):
        return []

    def llrd_param_groups(self, base_lr: float, decay: float = 0.75, weight_decay: float = 0.05):
        """Layer-wise learning-rate decay: deeper blocks get bigger LRs.
        This is the standard recipe for fine-tuning ViTs without wrecking the
        pre-trained features (what "don't freeze, fine-tune" needs to work on
        a few hundred images per class)."""
        blocks = list(self.blocks)
        nb = len(blocks)
        block_of = {}
        for i, blk in enumerate(blocks):
            for p in blk.parameters():
                block_of[id(p)] = i
        post = {id(p) for m in self.post_modules() for p in m.parameters()}
        groups = {}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if id(p) in post:
                depth = nb
            elif id(p) in block_of:
                depth = block_of[id(p)] + 1
            else:  # patch embed, pos embed, cls token
                depth = 0
            lr = base_lr * (decay ** (nb - depth))
            wd = 0.0 if p.ndim == 1 or name.endswith(".bias") or "token" in name or "pos" in name else weight_decay
            groups.setdefault((lr, wd), []).append(p)
        return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]


class DinoV2Backbone(Backbone):
    def __init__(self, variant: str = "dinov2_b", size: int = 224, pool: str = "cls+mean"):
        super().__init__()
        self.name = variant
        # CTPIPE_DINOV2_REPO=/path/to/dinov2 clone -> load offline (handy on hackathon wifi)
        local = os.environ.get("CTPIPE_DINOV2_REPO")
        self.model = torch.hub.load(local or "facebookresearch/dinov2", DINO_HUB[variant],
                                    source="local" if local else "github", pretrained=not RANDOM_WEIGHTS)
        self.pool = pool
        d = self.model.embed_dim
        self.embed_dim = d * 2 if pool == "cls+mean" else d
        self.num_prefix_tokens = 1 + getattr(self.model, "num_register_tokens", 0)
        self.blocks = self.model.blocks
        self.cam_layer = self.model.blocks[-1]
        self.train_tf, self.eval_tf = build_transforms(size, IMAGENET_MEAN, IMAGENET_STD)

    def post_modules(self):
        return [self.model.norm]

    def forward(self, x):
        out = self.model.forward_features(x)
        cls = out["x_norm_clstoken"]
        if self.pool == "cls":
            return cls
        return torch.cat([cls, out["x_norm_patchtokens"].mean(1)], dim=-1)


class BioClipBackbone(Backbone):
    def __init__(self, variant: str = "bioclip"):
        super().__init__()
        import open_clip

        self.name = variant
        hub = BIOCLIP_HUB[variant]
        if RANDOM_WEIGHTS:
            hub = "ViT-B-16" if variant == "bioclip" else "ViT-L-14"
        clip, _, _ = open_clip.create_model_and_transforms(hub)
        self.tokenizer = open_clip.get_tokenizer(hub)
        self.clip = clip  # keep text tower for zero-shot + text-initialised head
        self.visual = clip.visual
        size = self.visual.image_size
        size = size[0] if isinstance(size, (tuple, list)) else size
        self.embed_dim = clip.text_projection.shape[1] if clip.text_projection is not None else self.visual.output_dim
        self.blocks = self.visual.transformer.resblocks
        self.cam_layer = self.blocks[-1]
        self.batch_first = getattr(self.visual.transformer, "batch_first", True)
        self.train_tf, self.eval_tf = build_transforms(size, CLIP_MEAN, CLIP_STD)
        for p in self.clip.transformer.parameters():  # text tower never trains
            p.requires_grad = False

    def post_modules(self):
        mods = [self.visual.ln_post]
        return mods

    def tokens_to_grid(self, act):
        if not self.batch_first and act.dim() == 3:
            act = act.permute(1, 0, 2)
        return super().tokens_to_grid(act)

    def freeze_all_but_last(self, n_blocks: int):
        super().freeze_all_but_last(n_blocks)
        if n_blocks != 0 and isinstance(self.visual.proj, nn.Parameter):
            self.visual.proj.requires_grad = True
        for p in self.clip.transformer.parameters():
            p.requires_grad = False

    def named_parameters(self, *a, **k):  # only the vision tower is "the backbone"
        for n, p in self.visual.named_parameters(*a, **k):
            yield "visual." + n, p

    def forward(self, x):
        return self.visual(x)

    @torch.no_grad()
    def encode_text(self, texts: list[str], device) -> torch.Tensor:
        tok = self.tokenizer(texts).to(device)
        return F.normalize(self.clip.encode_text(tok), dim=-1)


class DebugBackbone(Backbone):
    """Tiny CNN, random init. Lets the whole pipeline run on CPU with no downloads."""

    is_vit = False

    def __init__(self, size: int = 64):
        super().__init__()
        self.name = "debug"
        ch = [3, 16, 32, 64]
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(ch[i], ch[i + 1], 3, padding=1), nn.BatchNorm2d(ch[i + 1]), nn.ReLU(), nn.MaxPool2d(2))
            for i in range(3)
        ])
        self.embed_dim = 64
        self.cam_layer = self.blocks[-1]
        self.train_tf, self.eval_tf = build_transforms(size, IMAGENET_MEAN, IMAGENET_STD)

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x.mean((2, 3))


def load_backbone(name: str) -> Backbone:
    if name in BIOCLIP_HUB:
        return BioClipBackbone(name)
    if name in DINO_HUB:
        return DinoV2Backbone(name)
    if name == "debug":
        return DebugBackbone()
    raise ValueError(f"Unknown backbone {name}. Choose from {list(BIOCLIP_HUB) + list(DINO_HUB) + ['debug']}")
