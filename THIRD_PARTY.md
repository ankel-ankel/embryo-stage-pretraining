# Third-party code, data and models

The repository code is released under the MIT licence (`LICENSE`). The code listed below comes
from other projects and keeps the licence of its source. Data sets and model weights are not
redistributed.

## Vendored code

### ASFormer (`third_party/asformer/`)

- Source: [ChinaYi/ASFormer](https://github.com/ChinaYi/ASFormer) at commit
  `e1bbe4f3ed083748f91467c51a63ac2a8b9277ad`: `model.py`, `batch_gen.py`, `grid_sampler.py`,
  `eval.py` and `LICENSE`.
- Copyright (c) 2021 ChinaYi. MIT licence (`third_party/asformer/LICENSE`).
- Change: `verbose=True` is removed from the `ReduceLROnPlateau` call in `model.py`, because
  PyTorch 2.4 and later no longer accept it.
- `train_asformer.py` repeats the authors' `Trainer.train` with a training seed and checkpoints
  at 40, 60, 80 and 100% of the schedule; the model, the loss and the hyper-parameters are the
  authors'.

### MS-TCN evaluation

`evaluate.py` ports `edit_score` and `f_score` of the MS-TCN evaluation code, as included in
`third_party/asformer/eval.py`, so that Edit and F1@k are computed as in the published
action-segmentation methods.

## Models

- [facebook/dinov2-large](https://huggingface.co/facebook/dinov2-large), Apache 2.0, downloaded
  from the Hugging Face Hub at run time.

## Data

- Gomez et al. human embryo time-lapse dataset, [Zenodo 7912264](https://doi.org/10.5281/zenodo.7912264).
- Revised annotations and split of [EMFiT](https://github.com/LiangzunFu/EMFiT).
- Second dataset released with [EmbryosFormer](https://github.com/UARK-AICV/Embryos).

Each is used under the terms of its source.
