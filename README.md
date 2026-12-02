# Multimodal Machine Learning for Automotive Hood Performance

This repository contains the code and sample data for a multimodal machine-learning (MMML) model that predicts structural performance metrics for automotive hood frames. The work explores combining image, geometric, and parametric representations to support faster design iteration alongside simulation-based engineering workflows.

## What the model does

The model combines five inputs describing a hood-frame geometry:

- 128 × 128 top-view and side-view images
- Rib-depth data
- Cross-section data at the 25% and 75% locations

The network combines image and numerical feature branches and predicts three targets: von Mises (vM) stress in MPa, geometry mass in kg, and directional deflection in mm. The training code uses mean absolute error (MAE) as its loss.

## Results reported in the paper

The paper compares the multimodal model with an image-only, multiview-CNN baseline. It reports the following average prediction errors:

| Evaluation data | Model | Stress error | Mass error | Deflection error |
| --- | --- | ---: | ---: | ---: |
| CarHoods10k | Image-only | 8.2% | 8.1% | 15.2% |
| CarHoods10k | Multimodal | 3.6% | 4.7% | 10.5% |
| New hood-frame models | Image-only | 50.3% | 9.6% | 48.0% |
| New hood-frame models | Multimodal | 19.4% | 32.9% | 28.7% |

These are results reported in the paper, not a guarantee that running the current scripts will reproduce them. See the [manuscript](manuscript.tex) for the full methods, evaluation, and discussion.

## Repository contents

- `train.py` — builds and trains the multimodal Keras regression model.
- `dataset.py` — assembles image, performance, depth, and cross-section inputs into training and validation `.npz` archives. Update its source-directory paths for your data before use.
- `stl2image.py` — renders top and side views from STL files as 128 × 128 grayscale images.
- `save_data.py` — exports arrays from an `.npz` archive into image, CSV, or NumPy files.
- `loadnpz.py` — prints the arrays in `data/validation_dataset.npz`.
- `data/` — sample geometry, CSV/NumPy data, images, and a validation archive. The training archive expected by `train.py` is not included.
- `output/` — example generated images.
- `manuscript.tex` — paper source.

## Setup and training

The checked-in `requirements.txt` is a Conda environment specification (named `tf_gpu`), rather than a pip requirements list. It specifies Python 3.10, TensorFlow/Keras 2.10, and CUDA-related packages; the package builds are Windows-oriented.

Create and activate the environment with Conda:

```bash
conda env create --file requirements.txt
conda activate tf_gpu
```

`train.py` expects a compatible `training_dataset.npz` at the repository root, with these arrays:

- `top_view_images`
- `side_view_images`
- `depth_data`
- `cross_section_25`
- `cross_section_75`
- `performance_data` — columns ordered as vM stress, geometry mass, and directional deflection

The script currently uses a Windows-style relative path for this archive. Before training, provide the archive and update `npz_file` in `train.py` to its path if needed. The checked-in `data/validation_dataset.npz` is not used by `train.py`; the script splits the training archive into training and validation subsets (80/20). Run:

```bash
python train.py
```

Training saves the model as `all_inputs_more_layers4.h5` in the working directory and displays training/validation loss curves. The training script is configured for up to 250 epochs with a batch size of 16.

To prepare data from STL files, `stl2image.py` reads STL files from `data/ch10k/` and writes rendered views to `output/`. The `dataset.py` preparation script uses external source directories configured in its main block; change those paths to match your local image and CSV data before running it.

## Paper

Abhishek Indupally and Satchit Ramnath, “[Developing Multi-Modal Machine Learning Model for Predicting Performance of Automotive Hood Frames](https://arxiv.org/abs/2508.20358),” *Proceedings of the ASME 2025 International Design Engineering Technical Conferences and Computers and Information in Engineering Conference (IDETC/CIE2025)*, DETC2025-168841, August 17–20, 2025, Anaheim, California. [arXiv:2508.20358 PDF](https://arxiv.org/pdf/2508.20358); see also the [manuscript source](manuscript.tex).
