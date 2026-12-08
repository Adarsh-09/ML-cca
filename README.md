# Diabetes Prediction System

Workspace containing the original exploratory analysis scripts and the runnable **Diabetes Prediction System** prototype in `diabetes-prototype/`.

> **Disclaimer:** Educational prototype. Not a medical device. Do not use for diagnosis or treatment decisions. Trained on women of Pima Indian heritage aged 21+, so results may not generalise.

## Contents

- `diabetes-prototype/` — Complete ML pipeline, training script, tests, and 6-page Streamlit app (see [diabetes-prototype/README.md](diabetes-prototype/README.md) and [diabetes-prototype/NOTES.md](diabetes-prototype/NOTES.md)).
- `pima-indians-diabetes.csv` — Original dataset (768 rows, 8 features + `Outcome`).
- `diabetes_case_study.py`, `nested_cv.py` — Earlier analysis scripts (unmodified).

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

