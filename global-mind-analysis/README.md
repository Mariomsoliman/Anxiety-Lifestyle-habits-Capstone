# Everyday habits and anxiety symptoms: a Global Mind Project analysis

**Start with the report.** For a quick look at everything, read [`report/GMP_report.pdf`](report/GMP_report.pdf) first. It is short and covers the question, the data, the models, the main results and where each topic sits in the notebook. The full analysis, with all the code, math and outputs, is in [`GMP_lifestyle_and_anxiety.ipynb`](GMP_lifestyle_and_anxiety.ipynb).

## Research questions

> **How are perceived sleep adequacy, sleep quality, exercise frequency, and in-person socializing frequency each associated with concurrent GAD-7 severity, how accurately do they jointly estimate severity in unseen respondents, and what additional predictive information does each provide beyond the other three?**

The question has three parts:

1. **Association.** The direction and shape of each habit's relationship with GAD-7 (section 7).
2. **Joint accuracy.** How well the four habits together estimate GAD-7 for people the model has never seen (sections 8 and 19).
3. **Added value.** What each habit adds beyond the other three (section 10.4).

Four smaller questions push these further:

1. How do the two sleep measures interact? (section 11)
2. Which of the seven symptoms do the four habits predict best, and does each habit matter differently across symptoms? (section 15.2)
3. Can the wording of the questions improve a model of the symptoms? (section 15.3)
4. How much uncertainty is left for one person, even with a good model? (section 16)

## Data

I used the Global Mind Project's 2022 survey from Sapien Labs. I requested access for noncommercial academic research, and Sapien Labs approved it. The raw export is not shared here. `PROVENANCE.md` records the source, the access terms and the SHA-256 fingerprints of the files.

To rerun the notebook, put these two files in a `data/` folder inside this folder:

- `gmp_data_2026-09-28_17-28-57.csv.zip`, the survey export
- `Global_Mind_Data_Dictionary.xlsx`, Sapien Labs' data dictionary

The first cell checks both files against the fingerprints in `PROVENANCE.md` and stops if either differs, so the notebook runs only on the same export I used.

## How to rerun

I built the notebook with Python 3.11.9. From this folder:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt   # or requirements-lock.txt for the exact environment

# download the three pretrained language models once (about 2 GB, needs a network connection)
.venv/bin/python tools/fetch_models.py

# run the whole notebook top to bottom, saving outputs in place
.venv/bin/python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=6000 GMP_lifestyle_and_anxiety.ipynb
```

In VS Code you can instead open the notebook, choose the `.venv` interpreter as the kernel and click **Run All**.

- Always run from this folder, because the notebook uses paths relative to it.
- The first run computes every slow step and saves it in `cache/`, which takes long: section 15 alone takes about a day in parallel, and single cells can pass the timeout above, so raise it. Later runs reuse the cache and take minutes.
- After the model download, nothing needs a network connection.
- Every random draw comes from one global seed (156), so a rerun on the same data and software gives the same numbers, apart from tiny floating-point differences on another system.
- `tools/independent_check.py` recomputes key results from the raw export with separate code.
