# Results

Selected model (validation PR-AUC): **MobileNetV2**, threshold 0.886

## Test set

| model | accuracy | precision | recall | f1 | roc_auc | pr_auc | params |
|---|---|---|---|---|---|---|---|
| ANN | 0.154 | 0.154 | 1.000 | 0.266 | 0.500 | 0.154 | 3,162,497 |
| Basic CNN | 0.746 | 0.274 | 0.394 | 0.323 | 0.691 | 0.290 | 1,072,289 |
| Deep CNN | 0.903 | 0.695 | 0.658 | 0.676 | 0.893 | 0.746 | 980,961 |
| MobileNetV2 | 0.930 | 0.828 | 0.686 | 0.751 | 0.901 | 0.808 | 2,259,265 |

## Test set per surface (MobileNetV2)

| model | accuracy | precision | recall | f1 | roc_auc | pr_auc |
|---|---|---|---|---|---|---|
| deck | 0.929 | 0.833 | 0.607 | 0.702 | 0.879 | 0.755 |
| pavement | 0.954 | 0.773 | 0.742 | 0.757 | 0.939 | 0.815 |
| wall | 0.914 | 0.846 | 0.700 | 0.766 | 0.887 | 0.829 |
