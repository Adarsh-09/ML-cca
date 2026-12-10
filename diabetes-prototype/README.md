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
  app.py               # Streamlit entrypoint (pages + wiring to src/)
  ui/
    theme.py           # colour tokens, Plotly template, CSS injection, reduced motion
    styles.css         # colourful clinical theme (ivory, forest green + five accents), cards, animations, responsive rules
    components.py      # HTML building blocks: gauge, contribution bars, cards, icons, reference ranges
    hero.py            # Predict-page hero: textbook-style anatomical SVG plate + real cohort statistics
  .streamlit/config.toml  # light theme base colours (teal accent for widgets)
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

## User Interface

The UI is a presentation layer only: every number comes from the real models and artifacts in `src/` and `artifacts/`.
The visual style is a colourful clinical look: a warm ivory background (`#F7F5EF`), white cards, a forest-green anchor
(`#263C35`) and five accents that each have one job: teal (interaction), emerald (healthy / low risk), amber (glucose,
moderate risk), coral (blood pressure, elevated risk) and lavender (BMI and analytics). Each page and each measurement
has its own identity colour. Chart colours are derived from the same hues and checked for colour-blind separation.
The Predict page opens with a textbook-style anatomical illustration in natural colours, with a golden-orange pancreas.
Animations respect the operating system's reduced-motion setting, and the sidebar has a **Reduce motion** switch.
Risk is always shown with text and icons, not colour alone. Reference ranges on the measurement cards are general
adult guidelines (ADA, ACC/AHA, WHO) or the cohort's own quartiles, shown for context only.

## App Pages

1. **Predict:** Enter 8 patient measurements (with "not measured" switches for clinical fields), load 3 preset profiles, view probability/risk band, per-feature contributions, and interactive what-if curves.
2. **Compare Models:** Side-by-side test-set metrics at both 0.50 and tuned thresholds, grouped metric bar chart, ROC curves, and confusion matrix.
3. **Feature Importance:** Random Forest Gini impurity, Random Forest test-set permutation importance, and standardised Logistic Regression coefficients with a data-driven takeaway.
4. **Data Explorer:** Dataset preview, class balance, zero-coded missingness counts, outcome-grouped histograms, and correlation heatmap with a zero-as-missing toggle.
5. **Batch Prediction:** Downloadable CSV template, CSV upload with row-level validation, risk band counts, and downloadable predictions CSV.
6. **About:** Pipeline summary, hyperparameter table, methodology notes, and limitations.

