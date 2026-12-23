# Concrete Crack Detection with Deep Learning

Final project of the Deep Learning course, Epsilon AI.
Main Epsilon AI repository: <ADD LINK>

**Live app:** <ADD LINK>  |  **Video:** <ADD LINK>

## Problem
Visual inspection of concrete is slow and subjective. This project classifies a photo patch of
a concrete surface as **cracked** or **non-cracked**, to help inspectors prioritise areas.

## Dataset
[SDNET2018](https://doi.org/10.15142/T3TD19): S. Dorafshan, R. Thomas, M. Maguire, Utah State University.
More than 56,000 patches of bridge decks, walls and pavements. It is imbalanced (mostly non-cracked).
The notebook downloads it from a Kaggle mirror.

## Method
* Duplicate and corrupted file removal; resize to 128x128
* Train / validation / test split **grouped by source photo** to prevent data leakage
* Four architectures: ANN, basic CNN, deep CNN, MobileNetV2 transfer learning
* One-setting-at-a-time experiments: learning rate, optimizer, batch size, epochs, filters, depth,
  activation, dropout, augmentation
* Model and threshold selected on validation; reported on the test set

Results: see [`reports/results.md`](reports/results.md).

## Files
| File | Content |
|---|---|
| `crack_detection.ipynb` | all the work |
| `app.py` | Streamlit web app |
| `artifacts/` | saved model and preprocessing object |
| `reports/` | figures and result tables |
| `examples/` | test images for the app |

## Run
    pip install torch            # see pytorch.org for the GPU build
    pip install -r requirements-train.txt
    jupyter notebook crack_detection.ipynb   # Run All
    streamlit run app.py

GPU training may give slightly different numbers from run to run, even with a fixed seed.
