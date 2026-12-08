# Engineering Notes & Decisions

## Key Decisions

1. **Separate evaluation models vs. final deployment models:**
   `src/train.py` tunes hyperparameters via 5-fold stratified CV on the 80% training split (614 rows), selects decision thresholds strictly from out-of-fold training probabilities (`cross_val_predict`), and evaluates once on the 20% test split (154 rows). After evaluation, each model's best hyperparameters are refit on the full 768-row cleaned dataset and saved to `artifacts/<model_slug>.joblib` for inference.

2. **Leak-free preprocessing inside `Pipeline`:**
   `SimpleImputer(strategy="median")` and `StandardScaler` (for Logistic Regression, KNN, and Naive Bayes) are encapsulated inside each `sklearn.pipeline.Pipeline` so fold medians and scaling parameters are never computed on test or validation data.

3. **Zero-as-missing handling:**
   Zeros in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` are converted to `NaN` by `clean_zeros()`. Zeros in `Pregnancies` are preserved as valid counts.

4. **scikit-learn 1.9.1 compatibility:**
   Removed the explicit `"clf__penalty": ["l2"]` grid key from `LogisticRegression` (L2 is the default; `penalty` is deprecated/removed in newer scikit-learn versions). No other grid changes were made.

5. **Streamlit UI & verification:**
   - Used Plotly for all interactive charts and `width="stretch"` / `width="content"` (avoiding deprecated `use_container_width`).
   - Added a missing-artifacts gate on startup with a `"Train models now"` button that invokes `train_all()`, clears Streamlit caches, and reruns.
   - Because Google Chrome remote debugging (`DevToolsActivePort`) was unavailable in this environment, UI verification was performed using Streamlit's headless `st.testing.v1.AppTest` across all 6 pages, preset buttons, "not measured" checkboxes, model switching, and Data Explorer toggles (0 exceptions, disclaimer verified on every page).

## Final Test-Set Metrics (n = 154)

Dataset: 768 rows (500 non-diabetic / 268 diabetic), stratified 614 train / 154 test.

### Default Threshold (0.50)

| Model | CV ROC-AUC | Test ROC-AUC | Accuracy | Precision | Recall | F1 | Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.844 | 0.810 | 0.688 | 0.565 | 0.481 | 0.520 | 0.800 |
| KNN | 0.834 | 0.812 | 0.753 | 0.682 | 0.556 | 0.612 | 0.860 |
| Naive Bayes | 0.828 | 0.765 | 0.701 | 0.567 | 0.630 | 0.596 | 0.740 |
| Decision Tree | 0.791 | 0.823 | 0.721 | 0.617 | 0.537 | 0.574 | 0.820 |
| Random Forest | 0.842 | 0.807 | 0.734 | 0.667 | 0.481 | 0.559 | 0.870 |

### Tuned Threshold (OOF Training Recall >= 0.75)

| Model | Threshold | Accuracy | Precision | Recall | F1 | Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.32 | 0.721 | 0.577 | 0.759 | 0.656 | 0.700 |
| KNN | 0.38 | 0.753 | 0.625 | 0.741 | 0.678 | 0.760 |
| Naive Bayes | 0.20 | 0.682 | 0.532 | 0.759 | 0.626 | 0.640 |
| Decision Tree | 0.32 | 0.779 | 0.647 | 0.815 | 0.721 | 0.760 |
| Random Forest | 0.35 | 0.734 | 0.592 | 0.778 | 0.672 | 0.710 |

