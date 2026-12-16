import argparse
import os
import sys

import numpy as np

import gomez


def train_statistics(feature_dir: str, root: str) -> tuple[np.ndarray, np.ndarray]:
    total = squares = count = 0
    for video in gomez.split_videos("train", root):
        block = np.load(os.path.join(feature_dir, f"{video}.npy")).astype(np.float64)
        total = total + block.sum(0)
        squares = squares + (block ** 2).sum(0)
        count += block.shape[0]
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 0.0))
    std[std < 1e-6] = 1.0
    return mean, std


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Standardised features in the MS-TCN data layout.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--root", default=gomez.ROOT)
    parser.add_argument("--plane", default="F0")
    parser.add_argument("--lookup", default="position", choices=["position", "run"])
    args = parser.parse_args(argv)

    for sub in ("features", "groundTruth", "splits"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    with open(os.path.join(args.out, "mapping.txt"), "w") as handle:
        handle.writelines(f"{i} {name}\n" for i, name in enumerate(gomez.STAGES))
    mean, std = train_statistics(args.features, args.root)
    np.savez(os.path.join(args.out, "standardisation.npz"), mean=mean.astype(np.float32), std=std.astype(np.float32))
    for split in ("train", "val", "test"):
        for video in gomez.split_videos(split, args.root):
            frames = gomez.labelled_frames(video, args.plane, args.lookup, args.root)
            features = np.load(os.path.join(args.features, f"{video}.npy"))
            if features.shape[0] != len(frames) or not np.isfinite(features).all():
                raise ValueError(f"{video}: features {features.shape} for {len(frames)} frames")
            features = ((features - mean) / std).astype(np.float32)
            np.save(os.path.join(args.out, "features", f"{video}.npy"), np.ascontiguousarray(features.T))
            with open(os.path.join(args.out, "groundTruth", f"{video}.txt"), "w") as handle:
                handle.writelines(f"{gomez.STAGES[f.label]}\n" for f in frames)
    lists = {split: [f"{v}.txt\n" for v in gomez.split_videos(split, args.root)] for split in gomez.SPLITS}
    bundles = {"train.split1.bundle": lists["train"], "test.split1.bundle": lists["val"],
               "train.split2.bundle": lists["train"], "test.split2.bundle": lists["test"]}
    for name, lines in bundles.items():
        with open(os.path.join(args.out, "splits", name), "w") as handle:
            handle.writelines(lines)
    print(f"layout written to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
