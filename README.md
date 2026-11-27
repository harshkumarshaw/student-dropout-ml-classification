# Student Dropout and Academic Success — Multi-class Classification

M.Tech (AIML / DSE) — Machine Learning Assignment

## a. Problem statement

Predict whether a higher-education student will **Drop out**, remain **Enrolled**, or **Graduate** at the end of the normal course duration. The prediction uses information available at enrolment (demographic, socio-economic and academic background) and academic performance in the first two semesters. Early identification of at-risk students allows institutions to target academic and financial support. Five classification models are trained on the same dataset and compared on six evaluation metrics.

## b. Dataset description

| Item | Detail |
|---|---|
| Source | UCI Machine Learning Repository — *Predict Students' Dropout and Academic Success* (ID 697): https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success |
| Instances | 4,424 |
| Input features | 36 (17 integer-coded categorical/binary, 19 numeric) |
| Target variable | `Target` — 3 classes |
| Missing values | None found; median / most-frequent imputers are still included in the pipeline so unseen data with gaps is handled |
| Duplicates | Checked; 0 duplicate records found |

**Why this dataset:** it is a real, multi-class institutional dataset that exceeds the minimum size (12 features, 1,000 instances). Its mix of categorical and numeric features requires encoding and scaling, and its classes are imbalanced, so every preprocessing step in the assignment applies.

**Feature types**

- *Categorical / binary (17):* Marital status, Application mode, Course, Daytime/evening attendance, Previous qualification, Nacionality, Mother's and Father's qualification, Mother's and Father's occupation, Displaced, Educational special needs, Debtor, Tuition fees up to date, Gender, Scholarship holder, International.
- *Numeric (19):* Application order, Previous qualification grade, Admission grade, Age at enrollment, curricular units (credited, enrolled, evaluations, approved, grade, without evaluations) for the 1st and 2nd semester, Unemployment rate, Inflation rate, GDP.

**Class distribution (imbalanced)**

| Class | Count | Share |
|---|---|---|
| Graduate | 2,209 | 49.93% |
| Dropout | 1,421 | 32.12% |
| Enrolled | 794 | 17.95% |

Imbalance is handled with a stratified split, class-balanced weights (Logistic Regression, Decision Tree, Random Forest) and weighted-average metrics plus MCC.

## c. GitHub repository link

**Repository:** https://github.com/harshkumarshaw/student-dropout-ml-classification

```
project-folder/
│-- README.md
│-- requirements.txt
│-- data.csv                     # full dataset (UCI, semicolon-delimited)
│-- test_data.csv                # 20% held-out test set used in the experiments
│-- model/
│   │-- Student_Dropout_ML_Assignment.ipynb   # complete source code
│   └-- saved_models/            # trained pipelines (*.joblib) for all 5 models
└-- outputs/                     # metrics (csv/json), comparison graph, confusion matrices, feature importance
```

### Execution instructions

```bash
git clone https://github.com/harshkumarshaw/student-dropout-ml-classification.git
cd student-dropout-ml-classification
pip install -r requirements.txt
jupyter notebook model/Student_Dropout_ML_Assignment.ipynb   # then Run All
```

The notebook finds `data.csv` whether it is started from the repository root or from `model/`. In Google Colab, upload `data.csv` to `/content/`. Running it regenerates `test_data.csv`, everything in `outputs/`, and the saved models.

To reuse a saved model:

```python
import joblib, pandas as pd
model = joblib.load("model/saved_models/random_forest.joblib")
test = pd.read_csv("test_data.csv")
print(model.predict(test.drop(columns=["Target"]))[:10])
```

### Preprocessing

1. **Missing values:** checked (none present); `SimpleImputer` (median for numeric, most-frequent for categorical) is part of the pipeline.
2. **Duplicates:** checked and removed with `drop_duplicates()` (0 found).
3. **Encoding:** `OneHotEncoder(handle_unknown="ignore")` for the 17 categorical features.
4. **Scaling:** `StandardScaler` for the 19 numeric features.
5. **Split:** 80:20 train-test split (3,539 / 885 rows), stratified on `Target`.
6. **Fixed seed:** `random_state = 5098` for the split and all models.
7. **No leakage:** all preprocessing sits inside a scikit-learn `Pipeline` / `ColumnTransformer`, so it is fitted on training data only.

### Model configurations

| Model | Configuration |
|---|---|
| Logistic Regression | `max_iter=3000`, `class_weight="balanced"` |
| Decision Tree | `max_depth=8`, `min_samples_leaf=8`, `class_weight="balanced"` |
| kNN | `n_neighbors=11`, `weights="distance"`, Euclidean distance (`p=2`) |
| Naive Bayes | `GaussianNB`, `var_smoothing` tuned by 5-fold CV on training data over 1e-9 … 1 (selected: 0.1) |
| Random Forest (Ensemble) | `n_estimators=300`, `max_features="sqrt"`, `min_samples_leaf=2`, `class_weight="balanced_subsample"` |

## d. Models used

All metrics are on the 885-row held-out test set. Precision, Recall and F1 are weighted averages across the three classes; AUC is one-vs-rest, weighted.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.7390 | 0.9007 | 0.7702 | 0.7390 | 0.7502 | 0.5918 |
| Decision Tree | 0.6712 | 0.8592 | 0.7650 | 0.6712 | 0.6972 | 0.5245 |
| kNN | 0.7119 | 0.8381 | 0.7012 | 0.7119 | 0.6878 | 0.5198 |
| Naive Bayes | 0.6847 | 0.8265 | 0.6934 | 0.6847 | 0.6813 | 0.4824 |
| Random Forest (Ensemble) | **0.7763** | **0.9007** | **0.7747** | **0.7763** | **0.7741** | **0.6334** |

### Metrics visualisation

![Comparison of classification models](outputs/model_metric_comparison.png)

Confusion matrices for every model and the permutation feature importance of the best model are in [`outputs/`](outputs/).

### Observations on model performance

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Accuracy 73.90%, AUC 0.9007, F1 0.7502, MCC 0.5918. Second-best model overall and tied with Random Forest on AUC, so its class-probability ranking is as good as the ensemble's. With class-balanced weights it recalls 72.5% of dropouts. Its strong result shows that much of the signal (approved units, grades, fee status) is close to linearly separable after one-hot encoding and scaling. |
| Decision Tree | Accuracy 67.12%, AUC 0.8592, F1 0.6972, MCC 0.5245. Lowest accuracy of the five, but the highest weighted precision after the two leaders (0.7650): the balanced class weights push more students into the minority Enrolled class, which costs accuracy. A single tree (max depth 8) is interpretable but has higher variance than the ensemble. |
| kNN | Accuracy 71.19%, AUC 0.8381, F1 0.6878, MCC 0.5198. Competitive accuracy, but the lowest Dropout recall of the distance-based and tree models (63.0%) and a lower AUC. With 36 features expanded to many one-hot columns, Euclidean distance becomes less informative, and kNN has no class weighting, so it favours the majority Graduate class. |
| Naive Bayes | Accuracy 68.47%, AUC 0.8265, F1 0.6813, MCC 0.4824. Lowest MCC and AUC. With default settings it scored only 21.6% accuracy, because one-hot columns for rare categories have near-zero variance and distort the Gaussian likelihoods; tuning var_smoothing by 5-fold cross-validation on the training data (selected value 0.1) corrected this. The feature-independence assumption is still violated (e.g. 1st- and 2nd-semester results are strongly correlated), which limits its performance. |
| Random Forest (Ensemble) | Accuracy 77.63%, AUC 0.9007, F1 0.7741, MCC 0.6334. Best on accuracy, precision, recall, F1 and MCC, and joint-best on AUC. Averaging 300 trees reduces the variance seen in the single Decision Tree and captures non-linear interactions. It also has the highest Dropout recall (73.6%) and Dropout F1 (0.7770), the most relevant measure for an early-warning use case. |
| Overall Winner for your dataset? | **Random Forest.** It leads on five of the six metrics and ties Logistic Regression on AUC. Permutation importance shows its predictions rely mainly on 2nd-semester approved units, tuition fees being up to date, and 1st/2nd-semester grades and approvals. Logistic Regression is a close, more interpretable runner-up. The Enrolled class remains the hardest to predict for every model. |
"# student-dropout-ml-classification" 
