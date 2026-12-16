import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import gomez

HF_NAME = "facebook/dinov2-large"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class Frames(Dataset):
    def __init__(self, paths: list[str], size: int):
        self.paths = paths
        self.transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                             transforms.Normalize(MEAN, STD)])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


class Encoder(nn.Module):
    def __init__(self, weights: str):
        super().__init__()
        from transformers import AutoModel
        self.body = AutoModel.from_pretrained(weights)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.body(pixel_values=images).last_hidden_state
        return torch.cat([tokens[:, 0], tokens[:, 1:].mean(dim=1)], dim=1)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Per-frame features of a frozen encoder.")
    parser.add_argument("--weights", default=HF_NAME, help="a Hugging Face name or a folder exported by pretrain.py")
    parser.add_argument("--out", required=True)
    parser.add_argument("--root", default=gomez.ROOT)
    parser.add_argument("--plane", default="F0")
    parser.add_argument("--lookup", default="position", choices=["position", "run"])
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args(argv)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    net = Encoder(args.weights).eval().to(device).half()
    os.makedirs(args.out, exist_ok=True)
    todo = [v for v in gomez.video_names(args.root) if not os.path.exists(os.path.join(args.out, f"{v}.npy"))]
    paths = {v: [f.path for f in gomez.labelled_frames(v, args.plane, args.lookup, args.root)] for v in todo}
    flat = [p for v in todo for p in paths[v]]
    loader = DataLoader(Frames(flat, args.size), batch_size=args.batch_size, num_workers=args.num_workers,
                        pin_memory=True)
    rows, done = [], 0
    with torch.inference_mode():
        for batch in loader:
            rows.append(net(batch.to(device, non_blocking=True).half()).float().cpu().numpy())
            pending = np.concatenate(rows)
            while done < len(todo) and len(pending) >= len(paths[todo[done]]):
                video, n = todo[done], len(paths[todo[done]])
                features, pending = pending[:n], pending[n:]
                if not np.isfinite(features).all():
                    raise FloatingPointError(f"{video}: non-finite features")
                np.save(os.path.join(args.out, f"{video}.npy"), features)
                print(f"{video}: {features.shape}", flush=True)
                done += 1
            rows = [pending]
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
