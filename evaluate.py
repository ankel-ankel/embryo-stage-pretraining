import argparse
import json
import sys

import numpy as np

import gomez

OVERLAPS = (0.1, 0.25, 0.5)
NUM_CLASSES = len(gomez.STAGES)


def load(path: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    data = np.load(path)
    cuts = np.cumsum(data["lengths"])[:-1]
    return list(zip(data["videos"].tolist(), np.split(data["labels"], cuts), np.split(data["pred"], cuts)))


def segments(sequence: list) -> tuple[list, list, list]:
    labels, starts, ends = [sequence[0]], [0], []
    for i in range(1, len(sequence)):
        if sequence[i] != sequence[i - 1]:
            labels.append(sequence[i])
            starts.append(i)
            ends.append(i)
    ends.append(len(sequence) - 1)
    return labels, starts, ends


def edit_score(pred: list, true: list) -> float:
    p, y = segments(pred)[0], segments(true)[0]
    d = np.zeros((len(p) + 1, len(y) + 1))
    d[:, 0], d[0, :] = np.arange(len(p) + 1), np.arange(len(y) + 1)
    for i in range(1, len(p) + 1):
        for j in range(1, len(y) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (p[i - 1] != y[j - 1]))
    return (1 - d[-1, -1] / max(len(p), len(y))) * 100


def segment_counts(pred: list, true: list, overlap: float) -> tuple[float, float, float]:
    p_label, p_start, p_end = segments(pred)
    y_label, y_start, y_end = (np.array(x) for x in segments(true))
    tp, fp, hits = 0.0, 0.0, np.zeros(len(y_label))
    for label, start, end in zip(p_label, p_start, p_end):
        intersection = np.minimum(end, y_end) - np.maximum(start, y_start)
        union = np.maximum(end, y_end) - np.minimum(start, y_start)
        iou = intersection / union * (y_label == label)
        best = int(iou.argmax())
        if iou[best] >= overlap and not hits[best]:
            tp += 1
            hits[best] = 1
        else:
            fp += 1
    return tp, fp, float(len(y_label) - hits.sum())


def video_totals(labels: np.ndarray, pred: np.ndarray) -> np.ndarray:
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES))
    np.add.at(confusion, (labels, pred), 1)
    p, y = pred.tolist(), labels.tolist()
    seg = np.array([segment_counts(p, y, k) for k in OVERLAPS])
    return np.concatenate([confusion.ravel(), [edit_score(p, y), 1.0], seg.ravel()])


def metrics(totals: np.ndarray) -> dict[str, np.ndarray]:
    c = NUM_CLASSES * NUM_CLASSES
    confusion = totals[..., :c].reshape(totals.shape[:-1] + (NUM_CLASSES, NUM_CLASSES))
    edit, n_videos = totals[..., c], totals[..., c + 1]
    seg = totals[..., c + 2:].reshape(totals.shape[:-1] + (len(OVERLAPS), 3))
    tp, ntrue, npred = np.diagonal(confusion, axis1=-2, axis2=-1), confusion.sum(-1), confusion.sum(-2)
    precision = np.divide(tp, npred, out=np.zeros_like(tp), where=npred > 0)
    recall = np.divide(tp, ntrue, out=np.zeros_like(tp), where=ntrue > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=precision + recall > 0)
    present = ntrue > 0
    out = {"accuracy": 100 * tp.sum(-1) / ntrue.sum(-1),
           "macro_f1": 100 * (f1 * present).sum(-1) / np.maximum(present.sum(-1), 1),
           "edit": edit / n_videos}
    s_tp, s_fp, s_fn = seg[..., 0], seg[..., 1], seg[..., 2]
    seg_f1 = np.divide(200 * s_tp, 2 * s_tp + s_fp + s_fn, out=np.zeros_like(s_tp), where=2 * s_tp + s_fp + s_fn > 0)
    for i, k in enumerate(OVERLAPS):
        out[f"f1@{int(round(100 * k))}"] = seg_f1[..., i]
    out["f1_by_stage"] = 100 * f1
    return out


def onset_errors(video: str, labels: np.ndarray, pred: np.ndarray, root: str) -> tuple[list[float], int]:
    times = gomez.hours(video, gomez.annotated_numbers(video, root), root)
    running = np.maximum.accumulate(pred)
    errors, missed = [], 0
    for k in range(1, NUM_CLASSES):
        first = np.flatnonzero(labels == k)
        if len(first) == 0 or first[0] == 0:
            continue
        reached = np.flatnonzero(running >= k)
        if len(reached):
            errors.append(float(times[reached[0]] - times[first[0]]))
        else:
            missed += 1
    return errors, missed


def rounded(m: dict) -> dict:
    out = {key: round(float(value), 2) for key, value in m.items() if key != "f1_by_stage"}
    out["f1_by_stage"] = dict(zip(gomez.STAGES, np.round(m["f1_by_stage"], 2).tolist()))
    return out


def onset_summary(errors: list[float], missed: int) -> dict:
    a = np.abs(np.array(errors))
    return {"reached": len(a), "missed": missed, "mae_h": round(float(a.mean()), 3),
            "median_h": round(float(np.median(a)), 3), "p90_h": round(float(np.percentile(a, 90)), 3),
            "within_1h": round(float(100 * (a <= 1).mean()), 1), "within_2h": round(float(100 * (a <= 2).mean()), 1)}


def report(path: str, root: str) -> dict:
    videos = load(path)
    totals = sum(video_totals(labels, pred) for _, labels, pred in videos)
    errors, missed = [], 0
    for video, labels, pred in videos:
        e, n = onset_errors(video, labels, pred, root)
        errors += e
        missed += n
    return {**rounded(metrics(totals)), "onsets": onset_summary(errors, missed)}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Frame, segment and onset metrics of saved predictions.")
    parser.add_argument("predictions", nargs="+", help="one .npz per training seed")
    parser.add_argument("--root", default=gomez.ROOT)
    args = parser.parse_args(argv)
    reports = {path: report(path, args.root) for path in args.predictions}
    if len(reports) > 1:
        keys = ("accuracy", "macro_f1", "edit", "f1@10", "f1@25", "f1@50")
        reports["seed_mean"] = {k: round(float(np.mean([r[k] for r in reports.values()])), 2) for k in keys}
    print(json.dumps(reports, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
