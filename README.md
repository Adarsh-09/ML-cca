# Diabetes Prediction System

Workspace containing the original exploratory analysis scripts and the runnable **Diabetes Prediction System** prototype in `diabetes-prototype/`.

> **Disclaimer:** Educational prototype. Not a medical device. Do not use for diagnosis or treatment decisions. Trained on women of Pima Indian heritage aged 21+, so results may not generalise.

## Contents

- `diabetes-prototype/` — Complete ML pipeline, training script, tests, and 6-page Streamlit app (see [diabetes-prototype/README.md](diabetes-prototype/README.md) and [diabetes-prototype/NOTES.md](diabetes-prototype/NOTES.md)).
- `diabetes-prototype/data/pima-indians-diabetes.csv` — The dataset (768 rows, 8 features + `Outcome`). This is the only copy; the root scripts read it from here.
- `diabetes_case_study.py`, `nested_cv.py` — Earlier analysis scripts. They write `figs/`, `results.json` and `nested.json` to the current folder (git-ignored).
- `requirements.txt` — Prototype dependencies plus `seaborn` for the root analysis scripts.

## Quick Start

```powershell
cd diabetes-prototype
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Train models and generate artifacts
python -m src.train

# Run tests
pytest -q

# Launch the Streamlit app
streamlit run app.py
```

> **Retrain on your machine first.** The committed models in `artifacts/` were trained with Python 3.14 and scikit-learn 1.9.1. With other versions they may fail to load or give warnings, so run `python -m src.train` after installing. If the app can't load them, it shows a **Train models now** button instead of crashing.

## Running the root analysis scripts

```powershell
# From the repo root, with the prototype venv active
pip install -r requirements.txt
python diabetes_case_study.py
python nested_cv.py
```

