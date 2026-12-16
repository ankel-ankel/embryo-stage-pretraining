# Continued Self-Supervised Pretraining for Embryo Stage Recognition

Code for the paper "Continued Self-Supervised Pretraining for Embryo Morphokinetic Stage
Recognition: A Twelve-Method Benchmark Under One Protocol" (under review).

The pipeline continues the self-supervised pretraining of DINOv2-L (DINO, iBOT and KoLeo
objectives) on unlabelled frames of human embryo time-lapse videos, extracts one frozen feature
per frame, and trains the temporal segmentation model ASFormer to assign each frame one of 15
developmental stages. The repository also contains the evaluation and the patient-clustered
bootstrap used for the comparisons in the paper.

## Setup

Requirements: Python 3.13 and one GPU with 32 GB of memory.

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Data

- The human embryo time-lapse dataset of Gomez et al. ([Zenodo](https://doi.org/10.5281/zenodo.7912264)):
  extract the focal-plane folders `embryo_dataset_F-45` to `embryo_dataset_F45` and
  `embryo_dataset_time_elapsed` into `data/gomez/`.
- The revised annotations of [EMFiT](https://github.com/LiangzunFu/EMFiT): copy
  `embryo_dataset_annotations_revise` into `data/gomez/`. Videos are split by name order into
  training (1-324), validation (325-424) and test (425-524) videos, as in EMFiT.
- The second dataset, released with [EmbryosFormer](https://github.com/UARK-AICV/Embryos), is
  used for pretraining only: place its image archive at `data/sfhe/data.zip`.

`data/ssl_video_lists.json` lists the videos whose unlabelled frames form the pretraining pool:
videos 1-424, the usable videos outside the EMFiT split and the training and validation videos
of the second dataset. No test video is in the pool. The environment variables `GOMEZ_ROOT` and
`SFHE_ZIP` change the data locations.

## Usage

```bash
# continued pretraining (60,000 steps, about 11 h on one RTX 5090); the paper uses seeds 0, 1 and 2
python pretrain.py --run run1 --seed 0

# frozen features of the central focal plane, for the pretrained and the generic encoder
python extract_features.py --weights models/ssl/run1/teacher_step60000 --out features/run1
python extract_features.py --out features/dinov2l

# standardised features in the MS-TCN layout, then ASFormer with training seeds 0, 1 and 2
python make_layout.py --features features/run1 --out layouts/run1
python train_asformer.py --layout layouts/run1 --name run1 --seed 0

# metrics and comparisons on the test videos
python evaluate.py predictions/run1/seed0/test.npz predictions/run1/seed1/test.npz predictions/run1/seed2/test.npz
python stats.py --a predictions/run1 --b predictions/dinov2l
python stats.py --a predictions/run1 predictions/run2 predictions/run3 --b predictions/dinov2l
```

The defaults of every script are the settings of the paper. `train_asformer.py` saves
checkpoints at 40, 60, 80 and 100% of the schedule, keeps the one with the highest validation
accuracy and writes its predictions for the validation and test videos. `evaluate.py` reports
accuracy, macro-F1, per-stage F1, Edit, F1@{10,25,50} and stage-onset errors in hours.
`stats.py` resamples the test patients 10,000 times: with one folder on side A it gives the
paired difference with Holm adjustment over accuracy and macro-F1; with several pretraining runs
it gives the hierarchical bootstrap over runs, seeds and patients and the between-run t interval.

Frames are read with the lookup of EMFiT (the n-th image file of a video for annotated frame n);
`--lookup run` in `extract_features.py` and `make_layout.py` reads the file whose RUN number
equals the frame number instead.

## Repository layout

| File | Content |
|---|---|
| `gomez.py` | videos, split, annotated frames, stage onsets in hours |
| `ssl_data.py` | pretraining pool and multi-crop views, with a neighbouring focal plane as second view |
| `pretrain.py` | continued DINOv2 pretraining |
| `extract_features.py` | per-frame features of a frozen encoder |
| `make_layout.py` | standardised features and labels in the MS-TCN data layout |
| `train_asformer.py` | ASFormer training, checkpoint selection and predictions |
| `evaluate.py` | frame, segment and onset metrics |
| `stats.py` | patient-clustered and hierarchical bootstrap |
| `third_party/asformer/` | the authors' ASFormer code |

## Licence

MIT (`LICENSE`). The ASFormer code keeps its own MIT licence; see `THIRD_PARTY.md`.
