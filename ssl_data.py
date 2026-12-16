import io
import json
import os
import random
import zipfile
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageFile, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

import gomez

ImageFile.LOAD_TRUNCATED_IMAGES = True
IMAGE_EXT = (".jpeg", ".jpg", ".png")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


@dataclass(frozen=True)
class Anchor:
    source: str
    video: str
    plane: str
    run: int
    partners: tuple


@dataclass(frozen=True)
class CropConfig:
    global_size: int = 224
    local_size: int = 98
    n_local: int = 6
    global_scale: tuple = (0.32, 1.0)
    local_scale: tuple = (0.10, 0.32)
    plane_partner_prob: float = 0.5
    brightness: float = 0.3
    contrast: float = 0.3
    blur_prob_global: tuple = (0.2, 0.1)
    blur_prob_local: float = 0.1
    blur_max_radius: float = 1.0


def split_name(name: str) -> tuple[str, int, str]:
    match = gomez.RUN_PATTERN.search(name)
    return name[:match.start()], int(match.group(1)), name[match.end():]


def gomez_planes(root: str, video: str) -> dict:
    planes = {}
    for plane in gomez.PLANES:
        folder = os.path.join(root, f"embryo_dataset_{plane}", video)
        names = [n for n in os.listdir(folder) if n.lower().endswith(IMAGE_EXT)] if os.path.isdir(folder) else []
        if not names:
            continue
        parts = [split_name(n) for n in names]
        if len({(p, s) for p, _, s in parts}) != 1:
            raise ValueError(f"{video}/{plane}: mixed file names")
        planes[plane] = {"prefix": parts[0][0], "suffix": parts[0][2], "runs": sorted(r for _, r, _ in parts)}
    return planes


def sfhe_members(zip_path: str, wanted: set) -> dict:
    members = {}
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            parts = name.split("/")
            if name.lower().endswith(IMAGE_EXT) and "__MACOSX" not in name and len(parts) > 2 and parts[1] in wanted:
                members.setdefault(parts[1], []).append(name)
    missing = wanted - set(members)
    if missing:
        raise RuntimeError(f"{len(missing)} videos of the second dataset have no images in {zip_path}")
    return {video: sorted(names) for video, names in members.items()}


def build_index(lists_path: str, gomez_root: str, sfhe_zip: str, out: str) -> dict:
    with open(lists_path) as handle:
        lists = json.load(handle)
    videos = lists["gomez_1_424"] + lists["gomez_dropped_ok"]
    index = {"root": gomez_root, "zip": sfhe_zip, "gomez": {v: gomez_planes(gomez_root, v) for v in videos}}
    index["sfhe"] = sfhe_members(sfhe_zip, set(lists["sfhe_train_val"])) if sfhe_zip else {}
    with open(out, "w") as handle:
        json.dump(index, handle)
    return index


class SSLIndex:
    def __init__(self, data: dict):
        self.data = data
        self.root, self.zip_path = data["root"], data["zip"]

    @classmethod
    def load(cls, path: str) -> "SSLIndex":
        with open(path) as handle:
            return cls(json.load(handle))

    def anchors(self, frame_stride: int, planes: list[str], sources: tuple, partner_max_steps: int = 2) -> list[Anchor]:
        out = []
        if "gomez" in sources:
            for video, per_plane in self.data["gomez"].items():
                run_sets = {plane: set(entry["runs"]) for plane, entry in per_plane.items()}
                for plane in planes:
                    if plane not in per_plane:
                        continue
                    level = gomez.PLANES.index(plane)
                    near = [p for p in run_sets
                            if p != plane and abs(gomez.PLANES.index(p) - level) <= partner_max_steps]
                    for run in per_plane[plane]["runs"][::frame_stride]:
                        out.append(Anchor("gomez", video, plane, run, tuple(p for p in near if run in run_sets[p])))
        if "sfhe" in sources:
            for video, members in self.data["sfhe"].items():
                out.extend(Anchor("sfhe", video, "", position, ()) for position in range(0, len(members), frame_stride))
        return out

    def path(self, anchor: Anchor, plane: str | None = None) -> str:
        if anchor.source == "sfhe":
            return self.data["sfhe"][anchor.video][anchor.run]
        plane = plane or anchor.plane
        entry = self.data["gomez"][anchor.video][plane]
        name = f"{entry['prefix']}RUN{anchor.run}{entry['suffix']}"
        return os.path.join(self.root, f"embryo_dataset_{plane}", anchor.video, name)


class MultiCropDataset(Dataset):
    def __init__(self, index: SSLIndex, anchors: list[Anchor], config: CropConfig):
        self.index, self.anchors, self.config = index, anchors, config
        self.archive = None
        self.decode_size = 2 * config.global_size
        self.normalize = transforms.Normalize(MEAN, STD)
        bicubic = transforms.InterpolationMode.BICUBIC
        self.global_crop = transforms.RandomResizedCrop(config.global_size, scale=config.global_scale,
                                                        interpolation=bicubic)
        self.local_crop = transforms.RandomResizedCrop(config.local_size, scale=config.local_scale,
                                                       interpolation=bicubic)
        self.jitter = transforms.ColorJitter(brightness=config.brightness, contrast=config.contrast)

    def __len__(self) -> int:
        return len(self.anchors)

    def _open(self, anchor: Anchor, plane: str | None = None) -> Image.Image:
        if anchor.source == "sfhe":
            if self.archive is None:
                self.archive = zipfile.ZipFile(self.index.zip_path)
            source = io.BytesIO(self.archive.read(self.index.path(anchor)))
        else:
            source = self.index.path(anchor, plane)
        with Image.open(source) as image:
            image.draft("L", (self.decode_size, self.decode_size))
            return image.convert("L")

    @staticmethod
    def _geometry(image: Image.Image) -> Image.Image:
        if random.random() < 0.5:
            image = TF.hflip(image)
        if random.random() < 0.5:
            image = TF.vflip(image)
        k = random.randrange(4)
        if k:
            image = image.transpose({1: Image.ROTATE_90, 2: Image.ROTATE_180, 3: Image.ROTATE_270}[k])
        return image

    def _photometry(self, image: Image.Image, blur_prob: float) -> Image.Image:
        image = self.jitter(image)
        if random.random() < blur_prob:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, self.config.blur_max_radius)))
        return image

    def _tensor(self, image: Image.Image) -> torch.Tensor:
        return self.normalize(TF.to_tensor(image).expand(3, -1, -1))

    def __getitem__(self, position: int):
        anchor, c = self.anchors[position], self.config
        image = self._open(anchor)
        partner = image
        if anchor.partners and random.random() < c.plane_partner_prob:
            partner = self._open(anchor, random.choice(anchor.partners))
        g1 = self._tensor(self._photometry(self.global_crop(self._geometry(image)), c.blur_prob_global[0]))
        g2 = self._tensor(self._photometry(self.global_crop(self._geometry(partner)), c.blur_prob_global[1]))
        local = [self._tensor(self._photometry(self.local_crop(self._geometry(image)), c.blur_prob_local))
                 for _ in range(c.n_local)]
        return torch.stack([g1, g2]), torch.stack(local) if local else torch.zeros(0), position


def worker_seed(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed + worker_id)
    np.random.seed((seed + worker_id) % 2**32)
