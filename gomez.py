import csv
import os
import re
from bisect import bisect_right
from dataclasses import dataclass

import numpy as np

ROOT = os.environ.get("GOMEZ_ROOT", "data/gomez")
ANNOTATIONS = "embryo_dataset_annotations_revise"
TIMES = "embryo_dataset_time_elapsed"
PLANES = ["F-45", "F-30", "F-15", "F0", "F15", "F30", "F45"]
STAGES = ["tPB2", "tPNa", "tPNf", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9+", "tM", "tSB", "tB", "tEB"]
SPLITS = {"train": (1, 324), "val": (325, 424), "test": (425, 524)}
RUN_PATTERN = re.compile(r"RUN(\d+)(?=\.[^.]+$)")


@dataclass(frozen=True)
class Frame:
    number: int
    label: int
    path: str


def video_names(root: str = ROOT) -> list[str]:
    names = sorted(os.listdir(os.path.join(root, ANNOTATIONS)))
    return [name.replace("_phases.csv", "") for name in names if name.endswith("_phases.csv")]


def split_videos(split: str, root: str = ROOT) -> list[str]:
    first, last = SPLITS[split]
    return video_names(root)[first - 1:last]


def patient_of(video: str) -> str:
    return video.split("-")[0]


def run_number(name: str) -> int:
    return int(RUN_PATTERN.search(name).group(1))


def frame_files(folder: str) -> tuple[list[str], list[int]]:
    files = sorted((name for name in os.listdir(folder) if RUN_PATTERN.search(name)), key=run_number)
    return files, [run_number(name) for name in files]


def frame_file(files: list[str], runs: list[int], number: int, lookup: str) -> str:
    if lookup == "position":
        return files[min(number - 1, len(files) - 1)]
    if lookup == "run":
        return files[max(bisect_right(runs, number) - 1, 0)]
    raise ValueError(f"unknown lookup {lookup}")


def labelled_frames(video: str, plane: str = "F0", lookup: str = "position", root: str = ROOT) -> list[Frame]:
    folder = os.path.join(root, f"embryo_dataset_{plane}", video)
    files, runs = frame_files(folder)
    frames = []
    with open(os.path.join(root, ANNOTATIONS, f"{video}_phases.csv")) as handle:
        for row in csv.reader(handle):
            if not row or row[0] == "tHB":
                continue
            for number in range(int(row[1]), int(row[2]) + 1):
                path = os.path.join(folder, frame_file(files, runs, number, lookup))
                frames.append(Frame(number, STAGES.index(row[0]), path))
    return frames


def annotated_numbers(video: str, root: str = ROOT) -> np.ndarray:
    numbers = []
    with open(os.path.join(root, ANNOTATIONS, f"{video}_phases.csv")) as handle:
        for row in csv.reader(handle):
            if row and row[0] != "tHB":
                numbers.extend(range(int(row[1]), int(row[2]) + 1))
    return np.array(numbers)


def hours(video: str, numbers: np.ndarray, root: str = ROOT) -> np.ndarray:
    with open(os.path.join(root, TIMES, f"{video}_timeElapsed.csv")) as handle:
        rows = [line.strip().split(",") for line in handle.read().splitlines()[1:] if line.strip()]
    keys = np.array([int(a) for a, _ in rows])
    values = np.array([float(b) for _, b in rows])
    order = np.argsort(keys)
    return np.interp(numbers, keys[order], values[order])
