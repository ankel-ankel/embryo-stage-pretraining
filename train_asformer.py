import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import optim

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "asformer"))

import model as asformer
from batch_gen import BatchGenerator

EPOCHS, LR, NUM_LAYERS, NUM_F_MAPS, BATCH, CHANNEL_MASK_RATE, SAMPLE_RATE = 120, 0.0005, 10, 64, 1, 0.3, 1
CHECKPOINTS = {"p40": 48, "p60": 72, "p80": 96, "p100": 120}


class Trainer(asformer.Trainer):
    def train_with_checkpoints(self, model_dir: str, batch_gen: BatchGenerator, batch_gen_val: BatchGenerator) -> None:
        device = asformer.device
        self.model.train()
        self.model.to(device)
        optimizer = optim.Adam(self.model.parameters(), lr=LR, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
        for epoch in range(EPOCHS):
            epoch_loss, correct, total = 0.0, 0.0, 0.0
            while batch_gen.has_next():
                batch_input, batch_target, mask, _ = batch_gen.next_batch(BATCH, False)
                batch_input, batch_target, mask = batch_input.to(device), batch_target.to(device), mask.to(device)
                optimizer.zero_grad()
                ps = self.model(batch_input, mask)
                loss = 0
                for p in ps:
                    loss += self.ce(p.transpose(2, 1).contiguous().view(-1, self.num_classes), batch_target.view(-1))
                    loss += 0.15 * torch.mean(torch.clamp(
                        self.mse(F.log_softmax(p[:, :, 1:], dim=1), F.log_softmax(p.detach()[:, :, :-1], dim=1)),
                        min=0, max=16) * mask[:, :, 1:])
                epoch_loss += loss.item()
                loss.backward()
                optimizer.step()
                _, predicted = torch.max(ps.data[-1], 1)
                correct += ((predicted == batch_target).float() * mask[:, 0, :].squeeze(1)).sum().item()
                total += torch.sum(mask[:, 0, :]).item()
            scheduler.step(epoch_loss)
            batch_gen.reset()
            print(f"[epoch {epoch + 1}] loss {epoch_loss / len(batch_gen.list_of_examples):.4f} "
                  f"acc {correct / total:.4f}", flush=True)
            if (epoch + 1) % 10 == 0:
                self.test(batch_gen_val, epoch)
            for tag, at in CHECKPOINTS.items():
                if epoch + 1 == at:
                    torch.save(self.model.state_dict(), os.path.join(model_dir, f"{tag}.pt"))


def read_split(layout: str, split: str) -> list[str]:
    with open(os.path.join(layout, "splits", f"test.split{split}.bundle")) as handle:
        return [line.strip().replace(".txt", "") for line in handle if line.strip()]


def predict(net: torch.nn.Module, layout: str, videos: list[str], actions: dict) -> dict:
    out = {"videos": [], "lengths": [], "labels": [], "pred": []}
    with torch.no_grad():
        for video in videos:
            x = torch.tensor(np.load(os.path.join(layout, "features", f"{video}.npy"))[None], dtype=torch.float,
                             device=asformer.device)
            pred = net(x, torch.ones(x.size(), device=asformer.device))[-1].argmax(1)[0].cpu().numpy()
            with open(os.path.join(layout, "groundTruth", f"{video}.txt")) as handle:
                labels = np.array([actions[line.strip()] for line in handle if line.strip()])
            out["videos"].append(video)
            out["lengths"].append(len(labels))
            out["labels"].append(labels)
            out["pred"].append(pred[:len(labels)])
    return {"videos": np.array(out["videos"]), "lengths": np.array(out["lengths"]),
            "labels": np.concatenate(out["labels"]), "pred": np.concatenate(out["pred"])}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="ASFormer on frozen features, checkpoint chosen on validation.")
    parser.add_argument("--layout", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", default="models/asformer")
    parser.add_argument("--predictions", default="predictions")
    args = parser.parse_args(argv)

    model_dir = os.path.join(args.models, args.name, f"seed{args.seed}")
    out_dir = os.path.join(args.predictions, args.name, f"seed{args.seed}")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(args.layout, "mapping.txt")) as handle:
        actions = {line.split()[1]: int(line.split()[0]) for line in handle if line.strip()}
    feature_dim = np.load(os.path.join(args.layout, "features", f"{read_split(args.layout, '1')[0]}.npy")).shape[0]

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    trainer = Trainer(NUM_LAYERS, 2, 2, NUM_F_MAPS, feature_dim, len(actions), CHANNEL_MASK_RATE)
    gt_path, features_path = os.path.join(args.layout, "groundTruth/"), os.path.join(args.layout, "features/")
    batch_gen = BatchGenerator(len(actions), actions, gt_path, features_path, SAMPLE_RATE)
    batch_gen.read_data(os.path.join(args.layout, "splits", "train.split1.bundle"))
    batch_gen_val = BatchGenerator(len(actions), actions, gt_path, features_path, SAMPLE_RATE)
    batch_gen_val.read_data(os.path.join(args.layout, "splits", "test.split1.bundle"))
    if not all(os.path.isfile(os.path.join(model_dir, f"{tag}.pt")) for tag in CHECKPOINTS):
        trainer.train_with_checkpoints(model_dir, batch_gen, batch_gen_val)

    net = asformer.MyTransformer(3, NUM_LAYERS, 2, 2, NUM_F_MAPS, feature_dim, len(actions), CHANNEL_MASK_RATE)
    net = net.to(asformer.device).eval()
    val_videos, scores = read_split(args.layout, "1"), {}
    for tag in CHECKPOINTS:
        net.load_state_dict(torch.load(os.path.join(model_dir, f"{tag}.pt"), map_location=asformer.device))
        val = predict(net, args.layout, val_videos, actions)
        scores[tag] = float(100.0 * (val["pred"] == val["labels"]).mean())
    best = max(CHECKPOINTS, key=lambda tag: scores[tag])
    net.load_state_dict(torch.load(os.path.join(model_dir, f"{best}.pt"), map_location=asformer.device))
    np.savez(os.path.join(out_dir, "val.npz"), **predict(net, args.layout, val_videos, actions))
    np.savez(os.path.join(out_dir, "test.npz"), **predict(net, args.layout, read_split(args.layout, "2"), actions))
    with open(os.path.join(out_dir, "selection.json"), "w") as handle:
        json.dump({"val_accuracy": scores, "selected": best}, handle, indent=2)
    print(f"selected {best} (validation accuracy {scores[best]:.2f})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
