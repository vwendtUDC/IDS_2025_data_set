# IDS 2025 ReLU-MLP Multi-Label Sequence Classifier

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vwendtUDC/IDS_2025_data_set/blob/main/IDS2025_Colab.ipynb)

PyTorch **ReLU-MLP** sequence classifier for consecutive network flow evaluation windows from the **IDS 2025** dataset. Given sliding windows of consecutive records, the model outputs a 7-dimensional probability vector across the 7 IDS 2025 classes—supporting multi-label windows where the number of co-occurring labels ($N$) is unknown or varies per window.

## Running in Google Colab (`IDS2025_Colab.ipynb`)
You do not need Python or PyTorch installed locally to run this repository. Click the **Open In Colab** badge above (or open `IDS2025_Colab.ipynb` directly in Google Colab) to run the end-to-end cloud pipeline:

1. **Clone & Install Dependencies:** Automatically clones `vwendtUDC/IDS_2025_data_set` into your Colab runtime and installs `kneed`, `pyyaml`, and `openpyxl`.
2. **Mount Google Drive:** Connects to your Google Drive (`/content/drive/MyDrive/...`) so you can load your full IDS 2025 `.csv` or `.xlsx` dataset without uploading large files to GitHub.
3. **Sliding-Window Sequence Construction:** Cleans `Inf`/`NaN` values, removes duplicate columns, standardizes features, and converts consecutive records into multi-hot encoded sequence windows (`window_size` consecutive flows).
4. **Train ReLU-MLP:** Trains a PyTorch ReLU-MLP (`Linear -> BatchNorm1d -> ReLU -> Dropout`) using `BCEWithLogitsLoss` (or `CrossEntropyLoss` for single-label mode) on Colab's GPU/CPU.
5. **7-Class Probability Vectors & Thresholding:** Generates `(num_windows, 7)` probability vectors via `Sigmoid` for downstream multi-label thresholding experiments (**Top-$k$**, **Top-$p$**, and **Knee/curvature** methods evaluated with Precision, Recall, False Omission Rate, and Markedness).

## Repository Contents
- `IDS2025_Colab.ipynb` — Interactive Google Colab notebook for Drive mounting, training, and 7-class probability vector generation
- `config.yaml` — Model and data hyperparameters (`window_size`, `stride`, `hidden_dims`, `multilabel`, and class names)
- `src/dataset.py` — Data preprocessing, feature scaling, and sliding-window dataset builder
- `src/model.py` — PyTorch ReLU-MLP network definition
- `src/train.py` — Training loop and checkpoint saver
- `src/predict.py` — Inference script outputting 7-element probability vectors per sequence
