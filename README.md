# Concrete Crack Detection with Deep Learning

Final project of the Deep Learning course, Epsilon AI.
Main Epsilon AI repository: <ADD LINK>

**Live app:** https://concrete-crack-detection-hzvbjhnappppq3pnukcuct2a.streamlit.app/  |  **Video:** <ADD LINK>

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

## Results (test set, photos never seen in training)

| model | accuracy | precision | recall | f1 | roc_auc | pr_auc | params |
|---|---|---|---|---|---|---|---|
| ANN | 0.154 | 0.154 | 1.000 | 0.266 | 0.500 | 0.154 | 3,162,497 |
| Basic CNN | 0.746 | 0.274 | 0.394 | 0.323 | 0.691 | 0.290 | 1,072,289 |
| Deep CNN | 0.903 | 0.695 | 0.658 | 0.676 | 0.893 | 0.746 | 980,961 |
| MobileNetV2 | 0.930 | 0.828 | 0.686 | 0.751 | 0.901 | 0.808 | 2,259,265 |

**MobileNetV2** was selected on validation PR-AUC (0.810). It finds 68.6% of cracked patches and
82.8% of its crack alarms are correct. Always answering "non-cracked" would reach about 85% accuracy
but find no cracks. The ANN did not learn: ROC-AUC 0.5, the same output level for every image.

More: [`reports/`](reports/).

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
