# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Flu nowcasting from social media text: predict whether there will be an influenza outbreak in the next period from weekly Twitter data across US states. Built from the Cookiecutter Data Science (CCDS) v2 template; the package is `flu_nowcasting_from_social_media_text`.

**Current state:** scaffold only. Every pipeline module (`dataset.py`, `features.py`, `plots.py`, `modeling/train.py`, `modeling/predict.py`) is still the CCDS placeholder (a tqdm loop between `# ---- REPLACE ... ----` markers), and `tests/test_data.py` contains a placeholder `assert False` that always fails. Replace these rather than building around them.

## Environment & commands

Windows / PowerShell. Python is pinned to exactly 3.11.9 (`requires-python = "==3.11.9"`); a uv venv lives in `.venv`. The package is installed editable via `-e .` in `requirements.txt`. `make` may not be available on Windows, so the direct equivalents are listed:

```powershell
.\.venv\Scripts\activate
uv pip install -r requirements.txt          # make requirements
python -m pytest tests                      # make test
python -m pytest tests/test_data.py::test_name   # single test
ruff format --check; ruff check             # make lint
ruff check --fix; ruff format               # make format
python flu_nowcasting_from_social_media_text/dataset.py   # make data
```

Ruff: line length 99, isort enabled with `force-sort-within-sections`, and it only lints files under the package directory (not `tests/` or `notebooks/`).

## Architecture

The pipeline is a chain of independent Typer CLI scripts that hand off through files on disk, with default paths taken from `config.py`:

`data/raw/dataset.csv` → `dataset.py` → `data/processed/dataset.csv` → `features.py` → `data/processed/features.csv` → `modeling/train.py` (+ `labels.csv`) → `models/model.pkl` → `modeling/predict.py` → `data/processed/test_predictions.csv`. `plots.py` writes to `reports/figures/`.

- `config.py` is the single source for paths (`PROJ_ROOT`, `RAW_DATA_DIR`, `PROCESSED_DATA_DIR`, `MODELS_DIR`, `FIGURES_DIR`, ...). Importing the package triggers it: it loads `.env` and sends loguru output through `tqdm.write`, and it logs `PROJ_ROOT` on every import.
- Each script exposes `app = typer.Typer()` with a `main` command. Keep the work in importable functions that `main` calls, so tests can run them on in-memory DataFrames without touching `data/`.
- `/data/` and `.env` are git-ignored. `models/` is **not** ignored, so don't commit large model files by accident.
- Notebooks are for exploration (`notebooks/data_scrub.ipynb` is currently empty). Per the CCDS convention, name them `<number>-<initials>-<description>.ipynb` and move reusable logic into the package.
