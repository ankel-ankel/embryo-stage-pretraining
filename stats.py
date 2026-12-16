import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy import stats as st

import gomez
from evaluate import load, metrics, video_totals

ROUNDS, PATIENT_SEED, HIER_SEED, SLOTS, ALPHA = 10000, 0, 1, 3, 0.05
METRICS = ("accuracy", "macro_f1")


def seed_files(folder: str, split: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(folder, "seed*", f"{split}.npz")))
    if not files:
        raise FileNotFoundError(f"no seed*/{split}.npz under {folder}")
    return files


def patient_totals(path: str, patients: list[str]) -> np.ndarray:
    rows = {video: video_totals(labels, pred) for video, labels, pred in load(path)}
    by_patient = np.zeros((len(patients), len(next(iter(rows.values())))))
    for video, row in rows.items():
        by_patient[patients.index(gomez.patient_of(video))] += row
    return by_patient


def patient_weights(n_patients: int) -> np.ndarray:
    rng = np.random.default_rng(PATIENT_SEED)
    picked = rng.integers(0, n_patients, size=(ROUNDS, n_patients))
    weights = np.zeros((ROUNDS, n_patients))
    np.add.at(weights, (np.repeat(np.arange(ROUNDS), n_patients), picked.ravel()), 1.0)
    return weights


def p_two_sided(draws: np.ndarray) -> float:
    tail = min(1 + int((draws <= 0).sum()), 1 + int((draws >= 0).sum())) / (len(draws) + 1)
    return min(1.0, 2 * tail)


def interval(draws: np.ndarray, level: float) -> list[float]:
    return [float(x) for x in np.percentile(draws, [100 * (1 - level) / 2, 100 * (1 + level) / 2])]


def between_runs(d_r: list[float], level: float) -> list[float]:
    values = np.asarray(d_r)
    half = st.t.ppf((1 + level) / 2, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return [float(values.mean() - half), float(values.mean() + half)]


def holm(observed: dict, draws: dict, d_r: dict | None = None) -> dict:
    order = sorted(METRICS, key=lambda m: p_two_sided(draws[m]))
    out, still = {}, True
    for rank, m in enumerate(order):
        level = 1 - ALPHA / (len(order) - rank)
        ci = interval(draws[m], level)
        entry = {"difference": observed[m], "level": level, "ci": ci, "p": p_two_sided(draws[m])}
        excludes = ci[0] > 0 or ci[1] < 0
        if d_r is not None:
            entry["between_runs"] = between_runs(d_r[m], level)
            entry["runs"] = d_r[m]
            excludes = excludes and (entry["between_runs"][0] > 0 or entry["between_runs"][1] < 0)
        still = still and excludes
        entry["established"] = still
        out[m] = entry
    return out


def paired(a: list[np.ndarray], b: list[np.ndarray], weights: np.ndarray) -> dict:
    pooled_a, pooled_b = sum(a), sum(b)
    ma, mb = metrics(pooled_a.sum(0)), metrics(pooled_b.sum(0))
    da, db = metrics(weights @ pooled_a), metrics(weights @ pooled_b)
    observed = {m: float(ma[m] - mb[m]) for m in METRICS}
    return holm(observed, {m: da[m] - db[m] for m in METRICS})


def seed_counts(u: np.ndarray, n: int) -> np.ndarray:
    positions = np.floor(u[:, :n] * n).astype(np.int64)
    out = np.zeros((len(u), n))
    np.add.at(out, (np.repeat(np.arange(len(u)), n), positions.ravel()), 1.0)
    return out


def hierarchical(runs: list[list[np.ndarray]], base: list[np.ndarray], weights: np.ndarray) -> dict:
    k = len(runs)
    rng = np.random.default_rng(HIER_SEED)
    run_idx = rng.integers(0, k, size=(ROUNDS, k))
    u_runs = rng.random(size=(ROUNDS, k, SLOTS))
    u_base = rng.random(size=(ROUNDS, SLOTS))
    weighted = [np.einsum("rp,spf->srf", weights, np.stack(seeds)) for seeds in runs]
    base_w = np.einsum("rp,spf->srf", weights, np.stack(base))
    m_base = metrics(np.einsum("rs,srf->rf", seed_counts(u_base, len(base)), base_w))
    draws = {m: np.zeros(ROUNDS) for m in METRICS}
    for j in range(k):
        slot = np.zeros((ROUNDS, base_w.shape[-1]))
        for r, w in enumerate(weighted):
            rows = np.flatnonzero(run_idx[:, j] == r)
            slot[rows] = np.einsum("ms,smf->mf", seed_counts(u_runs[rows, j], w.shape[0]), w[:, rows])
        m_slot = metrics(slot)
        for m in METRICS:
            draws[m] += (m_slot[m] - m_base[m]) / k
    mb = metrics(sum(base).sum(0))
    d_r = {m: [float(metrics(sum(seeds).sum(0))[m] - mb[m]) for seeds in runs] for m in METRICS}
    observed = {m: float(np.mean(d_r[m])) for m in METRICS}
    return holm(observed, draws, d_r)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Patient-clustered bootstrap comparisons of saved predictions.")
    parser.add_argument("--a", nargs="+", required=True,
                        help="prediction folders of side A (several = pretraining runs)")
    parser.add_argument("--b", required=True, help="prediction folder of side B")
    parser.add_argument("--split", default="test")
    args = parser.parse_args(argv)
    files_b = seed_files(args.b, args.split)
    videos = [video for video, _, _ in load(files_b[0])]
    patients = sorted({gomez.patient_of(v) for v in videos})
    weights = patient_weights(len(patients))
    base = [patient_totals(f, patients) for f in files_b]
    runs = [[patient_totals(f, patients) for f in seed_files(folder, args.split)] for folder in args.a]
    if len(runs) == 1:
        result = paired(runs[0], base, weights)
    else:
        result = hierarchical(runs, base, weights)
    print(json.dumps({"a": args.a, "b": args.b, "split": args.split, "patients": len(patients), **result}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
