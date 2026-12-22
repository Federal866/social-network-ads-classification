# Changes: merging the Kernel SVM and Random Forest notebooks

The originals — `kernel_svm.ipynb` and `random_forest_classification.ipynb` —
were two copies of one template on the Social Network Ads dataset, differing
only in the model, the plot title, and one extra training-set plot in the SVM
notebook. They are merged here into one notebook,
`notebooks/social_network_ads_classification.ipynb`, that compares the two
models fairly. The original files are untouched.

## Merge decisions

- One shared dataset load, split and evaluation; the two models
  (`SVC(kernel='rbf', random_state=0)` and
  `RandomForestClassifier(n_estimators=10, criterion='entropy', random_state=0)`,
  exactly as in the originals) become two sections of the merged notebook,
  renamed `svm_classifier` / `rf_classifier` so both can live side by side.
- Headings keep the author's wording ("Importing the libraries", "Splitting
  the dataset into the Training set and Test set", "Predicting a new result",
  "Making the Confusion Matrix", "Visualising the … set results", …), and the
  example prediction for a 30-year-old earning 87,000 is kept for both models
  (both predict 0, as in the originals).
- The decision-boundary plotting code, previously copy-pasted per notebook,
  is written once as a `plot_decision_boundary()` helper in the author's style
  (same `ListedColormap(['#FA8072', '#1E90FF'])`, meshgrid, Age / Estimated
  Salary axes) and reused for the SVM training set, SVM test set and Random
  Forest test set plots.
- Added, clearly marked where they go beyond the originals: dataset shape and
  class-balance reporting, a majority-class baseline, a full metrics table
  (accuracy, precision, recall, F1, ROC-AUC), a stratified 5-fold
  cross-validation comparison, and a narrative introduction/conclusion
  including the small-dataset caveat.

## Fixes

- **Relative data path:** `Social_Network_Ads.csv` (assumed next to the
  notebook) → `../data/Social_Network_Ads.csv`, matching the repo layout.
- **Stratified split:** `stratify=y` added to the author's 75/25 split
  (`random_state=0` kept). The original unstratified test set contained only
  32% purchasers versus 35.75% overall, which flattered both models; the
  stratified test set has 36%.
- **Scaling only where it is needed:** the originals scaled the features for
  both models. The scaler is still fitted on the training set only (that part
  was already correct) and is still applied for the distance-based Kernel
  SVM, but the Random Forest now trains on the raw features — tree splits are
  scale-invariant, so scaling it was unnecessary, and raw features keep its
  boundary plot in original units. The notebook explains this explicitly.
- **Decision-boundary grid step:** the original test-set plots used a salary
  grid step of 0.25, i.e. hundreds of thousands of grid columns; the salary
  step is now 500 (age step 0.25 kept), which renders the same boundary at a
  sensible grid size.
- **Debug output trimmed:** the originals printed the full train/test arrays
  before and after scaling; the merged notebook prints shapes and class shares
  instead, and the first 10 test predictions side by side
  (SVM | Random Forest | actual).

## Results vs the originals

The originals' stored outputs reproduce exactly under their original
(unstratified) split: Kernel SVM accuracy 0.93, confusion matrix
`[[64, 4], [3, 29]]`; Random Forest accuracy 0.91, `[[63, 5], [4, 28]]`.

Under the merged notebook's stratified split the scores are lower for both
models — Kernel SVM accuracy 0.890 / F1 0.857 / ROC-AUC 0.961, Random Forest
0.860 / 0.811 / 0.911, against a 0.640 majority baseline — because the test
set now contains its fair share of purchasers (36 instead of 32), not because
either model got worse. The ranking is unchanged: the SVM beats the forest,
and 5-fold cross-validation (SVM accuracy 0.9075 ± 0.0400, Random Forest
0.8950 ± 0.0245) confirms it with less split luck involved.
