# Can My Habits Forecast Tomorrow’s Anxiety?

I use my daily journal to study whether sleep, exercise and social contact improve next-day anxiety forecasts beyond recent anxiety. The notebook includes data preparation, temporal validation, baselines, ridge regression, random forests and uncertainty analysis, with scratch implementations and library comparisons.

## Files

- `anxiety_analysis_report.pdf`: start here for a two-page summary of the research question, methods, main results and model checks.
- `anxiety_pipeline.ipynb`: the complete analysis, code, equations, figures and saved results.
- `data/raw/mariams_anxiety_raw.csv`: translated journal data read by the notebook.
- `data/processed/anxiety_clean.csv`: cleaned data exported by the notebook; running it regenerates this file.
- `images/`: some samples from my original Arabic journal photographs. They are also embedded in the saved notebook.
- `requirements.txt`: pinned Python packages for reproduction.
- `build_notebook.py` and `interpretations.py`: source files used to maintain the notebook text and code.

## Open or run

Extract the full project folder first. Open `anxiety_pipeline.ipynb` using Jupyter Notebook, JupyterLab or the VS Code Jupyter extension. The saved notebook already contains the results, so running it is optional when reading.

To reproduce the analysis with Python 3.11, open a terminal in this folder:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Select this environment as the notebook kernel and run the cells from top to bottom. The notebook must run with this project folder as its working directory so its relative data paths resolve.

`build_notebook.py` creates the notebook source with empty outputs. It overwrites the notebook, so it is not the command for viewing or reproducing the saved results. Use the notebook itself for that.
