# Social Network Ads Classification: Kernel SVM vs Random Forest

Predicting whether a social-network user purchases an advertised product from
just two features — `Age` and `EstimatedSalary` — and comparing two
classifiers head-to-head: a **Kernel SVM (RBF)** and a **Random Forest**.

This project merges two earlier notebooks by the author that shared the same
template on the same dataset (one per model) into a single fair comparison on
one shared stratified split. Merge decisions and every fix are documented in
[`CHANGES.md`](CHANGES.md).

## Notebook

| Notebook | What it does |
|---|---|
| [`notebooks/social_network_ads_classification.ipynb`](notebooks/social_network_ads_classification.ipynb) | Stratified 75/25 split, train-only scaling for the SVM (Random Forest on raw features), both models with the author's original hyperparameters, example prediction, confusion matrices, full metrics table with a majority-class baseline, decision-boundary plots, and a 5-fold cross-validation comparison |

## Dataset

| File | Shape | Contents |
|---|---|---|
| `data/Social_Network_Ads.csv` | 400 × 3 | `Age`, `EstimatedSalary`, and the binary target `Purchased` (143 purchased / 257 not, ~36% positive). No missing values; 33 rows are exact duplicates |

> **Dataset source/licence:** this is the well-known Social Network Ads
> dataset, widely distributed with machine-learning courses and on Kaggle.
> The file was provided with the project; confirm the exact source and
> licence terms before redistributing the data publicly. If redistribution
> is not permitted, replace `data/` with a download link and keep the same
> filename.
>
> **The dataset is not included in this repository** (source/licence
> unconfirmed, so it is not redistributed). To run the notebook(s), obtain
> the dataset from its original source and place it under `data/` with the
> filename(s) shown above.

## Methods

- **Split:** one shared stratified 75/25 train/test split
  (`random_state=0`): 300 train / 100 test samples, class proportions
  preserved. The original notebooks used the same seed and test size without
  stratification.
- **Scaling:** `StandardScaler` fitted on the training set only, applied to
  the test set — for the Kernel SVM, whose RBF kernel is distance-based and
  would otherwise be dominated by `EstimatedSalary`. The Random Forest is
  trained on the raw features, since tree splits do not need scaling.
- **Models (author's original hyperparameters, no tuning):**
  `SVC(kernel='rbf', random_state=0)` and
  `RandomForestClassifier(n_estimators=10, criterion='entropy', random_state=0)`.
- **Evaluation:** confusion matrices plus accuracy, precision, recall, F1 and
  ROC-AUC for both models against a majority-class baseline, decision-boundary
  plots, and a stratified 5-fold cross-validation comparison (the SVM wrapped
  in a pipeline so the scaler is refitted inside each fold).

## Results

Test set (100 users, 36 purchasers):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority baseline | 0.640 | 0.000 | 0.000 | 0.000 | 0.500 |
| **Kernel SVM (RBF)** | **0.890** | **0.805** | **0.917** | **0.857** | **0.961** |
| Random Forest | 0.860 | 0.790 | 0.833 | 0.811 | 0.911 |

Confusion matrices: Kernel SVM `[[56, 8], [3, 33]]`,
Random Forest `[[56, 8], [6, 30]]`.

Stratified 5-fold cross-validation (mean ± std, all 400 rows):

| Metric | Kernel SVM (RBF) | Random Forest |
|---|---|---|
| Accuracy | 0.9075 ± 0.0400 | 0.8950 ± 0.0245 |
| Precision | 0.8475 ± 0.0734 | 0.8433 ± 0.0342 |
| Recall | 0.9089 ± 0.0423 | 0.8667 ± 0.0478 |
| F1 | 0.8760 ± 0.0531 | 0.8544 ± 0.0369 |
| ROC-AUC | 0.9524 ± 0.0271 | 0.9413 ± 0.0177 |

The Kernel SVM wins on every metric, on both the test set and
cross-validation. Its smooth RBF boundary matches the problem — purchasing
rises gradually with age and salary — while the forest's axis-aligned steps
approximate the same region less efficiently, and 10 trees make for a coarse
vote. The gap is modest and fold-to-fold variance is large, so read it as
"the SVM is the better of these two configurations", not a decisive verdict.

## Limitations

- **Small dataset:** 400 rows and 2 features, with 33 duplicated rows. A
  100-row test set means two users changing sides move accuracy by 2 points;
  the cross-validation numbers are the more trustworthy comparison.
- **No hyperparameter tuning:** both models keep the original notebooks'
  settings (default SVM `C`/`gamma`; 10 trees). The comparison is
  as-configured, not best-possible.
- Only age and salary are available; real ad targeting would use far richer
  features, and this model should not be used for actual targeting decisions.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/social_network_ads_classification.ipynb
```

Run all cells top to bottom; the notebook reads
`../data/Social_Network_Ads.csv` relative to the `notebooks/` folder and is
fully deterministic (`random_state=0` throughout).
