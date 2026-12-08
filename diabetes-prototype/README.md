# Diabetes Prediction System (Prototype)

Educational ML prototype predicting diabetes risk on the Pima Indians Diabetes dataset using leak-free scikit-learn pipelines and a 6-page Streamlit interface.

> **Disclaimer:** Educational prototype. Not a medical device. Do not use for diagnosis or treatment decisions. Trained on women of Pima Indian heritage aged 21+, so results may not generalise.

## Project Structure

```text
diabetes-prototype/
  data/pima-indians-diabetes.csv
  src/
    __init__.py
    config.py          # feature metadata, valid ranges, seeds, paths
    data.py            # load_data(), clean_zeros(), validate_input()
    pipeline.py        # build_pipeline(model_name), hyperparameter grids
    train.py           # CV tuning, OOF threshold selection, test eval, artifact export
    predict.py         # model loading, predict_one(), predict_batch()
    explain.py         # explain_one(), what_if(), global importance loader
  app.py               # Streamlit entrypoint
  artifacts/           # trained .joblib pipelines and JSON metrics
  tests/
    test_pipeline.py
    test_predict.py
  requirements.txt
  README.md
  NOTES.md
```

## Setup & Commands

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train & evaluate all models (creates artifacts/)
python -m src.train

# 4. Run unit tests
pytest -q

# 5. Launch the Streamlit app
streamlit run app.py
```

## App Pages

1. **Predict:** Enter 8 patient measurements (with "not measured" checkboxes for clinical fields), load 3 preset profiles, view probability/risk band, per-feature contributions, and interactive what-if curves.
2. **Compare Models:** Side-by-side test-set metrics at both 0.50 and tuned thresholds, grouped metric bar chart, ROC curves, and confusion matrix.
3. **Feature Importance:** Random Forest Gini impurity, Random Forest test-set permutation importance, and standardised Logistic Regression coefficients with a data-driven takeaway.
4. **Data Explorer:** Dataset preview, class balance, zero-coded missingness counts, outcome-grouped histograms, and correlation heatmap with a zero-as-missing toggle.
5. **Batch Prediction:** Downloadable CSV template, CSV upload with row-level validation, risk band counts, and downloadable predictions CSV.
6. **About:** Pipeline summary, hyperparameter table, methodology notes, and limitations.

