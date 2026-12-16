import argparse
import contextlib
import copy
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ssl_data import CropConfig, MultiCropDataset, SSLIndex, build_index, worker_seed

HF_NAME = "facebook/dinov2-large"
KOLEO_EPS = 1e-4


class DINOHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 2048, bottleneck: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, bottleneck))
        last = nn.Linear(bottleneck, out_dim, bias=False)
        for module in list(self.mlp) + [last]:
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.last_layer = nn.utils.parametrizations.weight_norm(last)
        with torch.no_grad():
            self.last_layer.parametrizations.weight.original0.fill_(1.0)
        self.last_layer.parametrizations.weight.original0.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(x)
        with torch.autocast("cuda", enabled=False):
            return self.last_layer(F.normalize(x.float(), dim=-1, eps=1e-6))


class SSLModel(nn.Module):
    def __init__(self, backbone: nn.Module, prototypes: int):
        super().__init__()
        self.backbone = backbone
        width = backbone.config.hidden_size
        self.dino_head = DINOHead(width, prototypes)
        self.ibot_head = DINOHead(width, prototypes)

    def tokens(self, images: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.backbone(pixel_values=images, bool_masked_pos=mask).last_hidden_state


@torch.no_grad()
def sinkhorn(logits: torch.Tensor, temp: float, iterations: int = 3) -> torch.Tensor:
    q = torch.exp(logits.float() / temp).t()
    k, n = q.shape
    q /= q.sum()
    for _ in range(iterations):
        q /= q.sum(dim=1, keepdim=True)
        q /= k
        q /= q.sum(dim=0, keepdim=True)
        q /= n
    return (q * n).t()


def dino_loss(student_logits: list[torch.Tensor], teacher_probs: list[torch.Tensor], temp: float) -> torch.Tensor:
    total, terms = 0.0, 0
    for t_index, t_probs in enumerate(teacher_probs):
        for s_index, s_logits in enumerate(student_logits):
            if s_index != t_index:
                total = total - torch.sum(t_probs * F.log_softmax(s_logits.float() / temp, dim=-1), dim=-1).mean()
                terms += 1
    return total / terms


def ibot_loss(student_logits: torch.Tensor, teacher_probs: torch.Tensor, weights: torch.Tensor, temp: float,
              n_images: int) -> torch.Tensor:
    if student_logits.shape[0] == 0:
        return student_logits.new_zeros(())
    per_patch = -torch.sum(teacher_probs * F.log_softmax(student_logits.float() / temp, dim=-1), dim=-1)
    return (per_patch * weights).sum() / n_images


def koleo_loss(features: torch.Tensor) -> torch.Tensor:
    x = F.normalize(features.float(), dim=-1, eps=1e-8)
    dots = x @ x.t()
    dots.fill_diagonal_(-1.0)
    distances = (x - x[dots.argmax(dim=1)]).norm(dim=1)
    return -torch.log(distances + KOLEO_EPS).mean()


class BlockMasks:
    def __init__(self, grid: int, min_patches: int = 4, min_aspect: float = 0.3):
        self.grid, self.min_patches = grid, min_patches
        self.max_patches = int(0.5 * grid * grid)
        self.log_aspect = (math.log(min_aspect), math.log(1 / min_aspect))

    def _block(self, mask: np.ndarray, budget: int) -> int:
        for _ in range(10):
            area = random.uniform(self.min_patches, budget)
            aspect = math.exp(random.uniform(*self.log_aspect))
            h, w = int(round(math.sqrt(area * aspect))), int(round(math.sqrt(area / aspect)))
            if 0 < w < self.grid and 0 < h < self.grid:
                top, left = random.randint(0, self.grid - h), random.randint(0, self.grid - w)
                fresh = h * w - int(mask[top:top + h, left:left + w].sum())
                if 0 < fresh <= budget:
                    mask[top:top + h, left:left + w] = True
                    return fresh
        return 0

    def one(self, target: int) -> np.ndarray:
        mask = np.zeros((self.grid, self.grid), dtype=bool)
        count = 0
        while count < target:
            added = self._block(mask, min(target - count, self.max_patches))
            if added == 0:
                break
            count += added
        return mask.reshape(-1)

    def batch(self, n_images: int, sample_prob: float, ratio_range: tuple, device: torch.device) -> torch.Tensor:
        n_masked = int(n_images * sample_prob)
        edges = np.linspace(ratio_range[0], ratio_range[1], n_masked + 1)
        patches = self.grid * self.grid
        masks = [self.one(int(patches * random.uniform(edges[i], edges[i + 1]))) for i in range(n_masked)]
        masks += [np.zeros(patches, dtype=bool) for _ in range(n_images - n_masked)]
        random.shuffle(masks)
        return torch.from_numpy(np.stack(masks)).to(device)


def warm_cosine(step: int, total: int, start_at: int, warmup: int, floor_ratio: float) -> float:
    if step < start_at:
        return 0.0
    if step < start_at + warmup:
        return (step - start_at + 1) / warmup
    progress = min((step - start_at - warmup) / max(total - start_at - warmup, 1), 1.0)
    return floor_ratio + 0.5 * (1.0 - floor_ratio) * (1 + math.cos(math.pi * progress))


def param_groups(model: SSLModel, layer_decay: float, patch_embed_lr_mult: float) -> list[dict]:
    n_layers = model.backbone.config.num_hidden_layers
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = not name.startswith("backbone.")
        mult = 1.0
        if not is_head:
            if name.startswith("backbone.embeddings"):
                layer = 0
            elif name.startswith("backbone.encoder.layer."):
                layer = int(name.split(".")[3]) + 1
            else:
                layer = n_layers + 1
            mult = layer_decay ** (n_layers + 1 - layer)
            if name.startswith("backbone.embeddings.patch_embeddings"):
                mult *= patch_embed_lr_mult
        decay = param.ndim > 1 and not any(
            key in name for key in ("norm", "bias", "mask_token", "cls_token", "position_embeddings"))
        key = (round(mult, 10), decay, is_head)
        group = groups.setdefault(key, {"params": [], "lr_mult": mult, "wd_apply": decay, "is_head": is_head,
                                        "lr": 0.0})
        group["params"].append(param)
    return list(groups.values())


def build_backbone(name: str) -> nn.Module:
    from transformers import AutoModel
    backbone = AutoModel.from_pretrained(name, dtype=torch.float32)
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return backbone


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Continued DINOv2 pretraining on unlabelled embryo frames.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--out_root", default="models/ssl")
    parser.add_argument("--index", default="data/ssl_index.json")
    parser.add_argument("--video_lists", default="data/ssl_video_lists.json")
    parser.add_argument("--gomez_root", default=os.environ.get("GOMEZ_ROOT", "data/gomez"))
    parser.add_argument("--sfhe_zip", default=os.environ.get("SFHE_ZIP", ""))
    parser.add_argument("--sources", nargs="+", default=["gomez", "sfhe"], choices=["gomez", "sfhe"])
    parser.add_argument("--planes", nargs="+", default=["F-15", "F0", "F15"])
    parser.add_argument("--frame_stride", type=int, default=2)
    parser.add_argument("--hf_name", default=HF_NAME)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--total_steps", type=int, default=60000)
    parser.add_argument("--head_warmup_steps", type=int, default=2000)
    parser.add_argument("--warmup_steps", type=int, default=6000)
    parser.add_argument("--head_lr_warmup_steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=3.5e-5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--layer_decay", type=float, default=0.95)
    parser.add_argument("--patch_embed_lr_mult", type=float, default=0.2)
    parser.add_argument("--weight_decay", type=float, default=0.04)
    parser.add_argument("--momentum", type=float, default=0.994)
    parser.add_argument("--momentum_end", type=float, default=1.0)
    parser.add_argument("--teacher_temp", type=float, default=0.04)
    parser.add_argument("--teacher_temp_end", type=float, default=0.07)
    parser.add_argument("--teacher_temp_warmup_steps", type=int, default=18000)
    parser.add_argument("--student_temp", type=float, default=0.1)
    parser.add_argument("--prototypes", type=int, default=65536)
    parser.add_argument("--freeze_last_layer_steps", type=int, default=1500)
    parser.add_argument("--ibot_weight", type=float, default=1.0)
    parser.add_argument("--koleo_weight", type=float, default=0.1)
    parser.add_argument("--mask_ratio", type=float, nargs=2, default=[0.1, 0.5])
    parser.add_argument("--mask_prob", type=float, default=0.5)
    parser.add_argument("--max_masked_tokens", type=int, default=4096)
    parser.add_argument("--n_local", type=int, default=6)
    parser.add_argument("--local_size", type=int, default=98)
    parser.add_argument("--plane_partner_prob", type=float, default=0.5)
    parser.add_argument("--clip_grad", type=float, default=3.0)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--save_every", type=int, default=2500)
    parser.add_argument("--export_every", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args(argv)


class Trainer:
    def __init__(self, args: argparse.Namespace, device: torch.device):
        self.args, self.device = args, device
        self.out_dir = os.path.join(args.out_root, args.run)
        self.state_path = os.path.join(self.out_dir, "state_latest.pt")
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        self.student = SSLModel(build_backbone(args.hf_name), args.prototypes).to(device)
        self.teacher = copy.deepcopy(self.student).to(device)
        self.teacher.backbone.gradient_checkpointing_disable()
        for p in self.teacher.parameters():
            p.requires_grad = False
        self.teacher.eval()
        self.student.train()
        self.optimizer = torch.optim.AdamW(param_groups(self.student, args.layer_decay, args.patch_embed_lr_mult),
                                           lr=0.0, betas=(0.9, 0.999), weight_decay=0.0)
        self.grid = 224 // self.student.backbone.config.patch_size
        self.masker = BlockMasks(self.grid)
        self.step, self.hours_before, self.started = 0, 0.0, time.time()
        if os.path.isfile(self.state_path):
            state = torch.load(self.state_path, map_location="cpu", weights_only=False)
            self.student.load_state_dict(state["student"])
            self.teacher.load_state_dict(state["teacher"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.step, self.hours_before = state["step"], state["hours"]
            print(f"resumed at step {self.step}", flush=True)
        random.seed(args.seed + self.step)
        np.random.seed((args.seed + self.step) % 2**32)
        torch.manual_seed(args.seed + self.step)

    def hours(self) -> float:
        return self.hours_before + (time.time() - self.started) / 3600

    def save_state(self) -> None:
        state = {"student": self.student.state_dict(), "teacher": self.teacher.state_dict(),
                 "optimizer": self.optimizer.state_dict(), "step": self.step, "hours": self.hours()}
        torch.save(state, self.state_path + ".tmp")
        os.replace(self.state_path + ".tmp", self.state_path)

    def export_teacher(self) -> None:
        folder = os.path.join(self.out_dir, f"teacher_step{self.step}")
        if not os.path.isdir(folder):
            self.teacher.backbone.save_pretrained(folder)
            print(f"exported the teacher backbone to {folder}", flush=True)

    def schedules(self) -> tuple[float, float, float, float]:
        a, step = self.args, self.step
        floor = a.min_lr / a.lr
        backbone_scale = warm_cosine(step, a.total_steps, a.head_warmup_steps, a.warmup_steps, floor)
        head_scale = warm_cosine(step, a.total_steps, 0, a.head_lr_warmup_steps, floor)
        momentum = a.momentum
        if step >= a.head_warmup_steps:
            progress = (step - a.head_warmup_steps) / max(a.total_steps - a.head_warmup_steps, 1)
            momentum = a.momentum_end - 0.5 * (a.momentum_end - a.momentum) * (1 + math.cos(math.pi * progress))
        ramp = min(step / max(a.teacher_temp_warmup_steps, 1), 1.0)
        t_temp = a.teacher_temp + (a.teacher_temp_end - a.teacher_temp) * ramp
        return backbone_scale, head_scale, momentum, t_temp

    def train_step(self, globals_: torch.Tensor, locals_: torch.Tensor) -> dict:
        a, device = self.args, self.device
        backbone_scale, head_scale, momentum, t_temp = self.schedules()
        for group in self.optimizer.param_groups:
            group["lr"] = a.lr * group["lr_mult"] * (head_scale if group["is_head"] else backbone_scale)
            group["weight_decay"] = a.weight_decay if group["wd_apply"] else 0.0
        b, n_global, patches = globals_.shape[0], 2, self.grid * self.grid
        globals_ = globals_.to(device, non_blocking=True)
        locals_ = locals_.to(device, non_blocking=True)
        g_flat = globals_.transpose(0, 1).reshape(n_global * b, *globals_.shape[2:])
        mask = self.masker.batch(n_global * b, a.mask_prob, tuple(a.mask_ratio), device)
        masked_index = mask.flatten().nonzero(as_tuple=True)[0]
        if masked_index.numel() > a.max_masked_tokens:
            keep = torch.randperm(masked_index.numel(), device=device)[:a.max_masked_tokens]
            masked_index = masked_index[keep].sort().values
        image_of = masked_index // patches
        per_image = torch.bincount(image_of, minlength=n_global * b).float()
        ibot_weights = 1.0 / per_image[image_of]

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            t_tokens = self.teacher.tokens(g_flat)
            t_cls_logits = self.teacher.dino_head(t_tokens[:, 0])
            t_masked_logits = self.teacher.ibot_head(t_tokens[:, 1:].reshape(-1, t_tokens.shape[-1])[masked_index])
        t_cls_probs = sinkhorn(t_cls_logits, t_temp)
        t_masked_probs = sinkhorn(t_masked_logits, t_temp) if masked_index.numel() else t_masked_logits.float()

        frozen = torch.no_grad() if self.step < a.head_warmup_steps else contextlib.nullcontext()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with frozen:
                s_tokens = self.student.tokens(g_flat, mask)
            s_cls_logits = self.student.dino_head(s_tokens[:, 0])
            s_masked_logits = self.student.ibot_head(s_tokens[:, 1:].reshape(-1, s_tokens.shape[-1])[masked_index])
            s_local_logits = []
            if locals_.numel():
                l_flat = locals_.transpose(0, 1).reshape(a.n_local * b, *locals_.shape[2:])
                with frozen:
                    l_cls = self.student.tokens(l_flat)[:, 0]
                s_local_logits = list(self.student.dino_head(l_cls).view(a.n_local, b, -1))
        student_views = list(s_cls_logits.view(n_global, b, -1)) + s_local_logits
        loss_dino = dino_loss(student_views, list(t_cls_probs.view(n_global, b, -1)), a.student_temp)
        loss_ibot = ibot_loss(s_masked_logits, t_masked_probs, ibot_weights, a.student_temp, n_global * b)
        s_cls = s_tokens[:, 0].view(n_global, b, -1)
        loss_koleo = koleo_loss(s_cls[0]) + koleo_loss(s_cls[1])
        loss = loss_dino + a.ibot_weight * loss_ibot + a.koleo_weight * loss_koleo

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.step < a.freeze_last_layer_steps:
            for head in (self.student.dino_head, self.student.ibot_head):
                for p in head.last_layer.parameters():
                    p.grad = None
        norms = [float(torch.nn.utils.clip_grad_norm_(module.parameters(), a.clip_grad))
                 for module in (self.student.backbone, self.student.dino_head, self.student.ibot_head)
                 if any(p.grad is not None for p in module.parameters())]
        grad_norm = max(norms) if norms else 0.0
        if not math.isfinite(loss.item()) or not math.isfinite(grad_norm):
            raise FloatingPointError(f"non-finite loss or gradient at step {self.step}")
        self.optimizer.step()
        with torch.no_grad():
            for ps, pt in zip(self.student.parameters(), self.teacher.parameters()):
                pt.mul_(momentum).add_(ps.detach(), alpha=1 - momentum)
        self.step += 1
        return {"step": self.step, "loss": loss.item(), "dino": loss_dino.item(), "ibot": loss_ibot.item(),
                "koleo": loss_koleo.item(), "grad_norm": grad_norm, "lr_backbone": a.lr * backbone_scale,
                "momentum": momentum, "teacher_temp": t_temp, "hours": self.hours()}


def make_loader(args: argparse.Namespace, step: int) -> DataLoader:
    if not os.path.isfile(args.index):
        build_index(args.video_lists, args.gomez_root, args.sfhe_zip, args.index)
    index = SSLIndex.load(args.index)
    anchors = index.anchors(args.frame_stride, args.planes, tuple(args.sources))
    if args.limit:
        random.Random(args.seed).shuffle(anchors)
        anchors = anchors[:args.limit]
    config = CropConfig(n_local=args.n_local, local_size=args.local_size, plane_partner_prob=args.plane_partner_prob)
    print(f"{len(anchors)} anchor images", flush=True)
    return DataLoader(MultiCropDataset(index, anchors, config), batch_size=args.batch_size, shuffle=True,
                      num_workers=args.num_workers, drop_last=True, worker_init_fn=worker_seed,
                      persistent_workers=args.num_workers > 0, prefetch_factor=4 if args.num_workers else None,
                      pin_memory=True, generator=torch.Generator().manual_seed(args.seed + step))


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    trainer = Trainer(args, torch.device("cuda"))
    os.makedirs(trainer.out_dir, exist_ok=True)
    with open(os.path.join(trainer.out_dir, "config.json"), "w") as handle:
        json.dump(vars(args), handle, indent=2)
    loader = make_loader(args, trainer.step)
    with open(os.path.join(trainer.out_dir, "log.jsonl"), "a") as log:
        while trainer.step < args.total_steps:
            for globals_, locals_, _ in loader:
                if trainer.step >= args.total_steps:
                    break
                record = trainer.train_step(globals_, locals_)
                if trainer.step % args.log_every == 0 or trainer.step == 1:
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    print(json.dumps({k: float(f"{v:.4g}") for k, v in record.items()}), flush=True)
                if trainer.step % args.save_every == 0:
                    trainer.save_state()
                if args.export_every and trainer.step % args.export_every == 0:
                    trainer.export_teacher()
    trainer.save_state()
    trainer.export_teacher()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
