from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import typer

from flu_nowcasting_from_social_media_text.config import PROCESSED_DATA_DIR, REPORTS_DIR
from flu_nowcasting_from_social_media_text.features import (
    AGGREGATE_COLUMNS,
    CATEGORY_COLUMNS,
    LAGS,
    Z_WINDOW,
    keyword_columns,
)

app = typer.Typer()

TARGET = "outbreak"

# Columns that are keys or metadata and are never fed to a model. `n_days` is excluded
# deliberately: it would let a model correct for the three partial weeks per state, but
# that is metadata about the split edges rather than social-media signal.
NON_FEATURES = ("state", "split", "week", "n_days", TARGET)

# Each block names the columns it covers, given a frame. Composed into feature sets below.
FEATURE_BLOCKS = {
    "keywords": keyword_columns,
    "unnamed": lambda df: [c for c in df.columns if c.startswith("unnamed_")],
    "categories": lambda df: list(CATEGORY_COLUMNS),
    "lags": lambda df: [f"{c}_lag_{k}" for c in AGGREGATE_COLUMNS for k in LAGS],
    "zscores": lambda df: [f"{c}_z" for c in AGGREGATE_COLUMNS],
    "trailing_z": lambda df: [f"{c}_z{Z_WINDOW}" for c in AGGREGATE_COLUMNS],
    "diversity": lambda df: ["n_keywords"],
    "totals": lambda df: ["kw_total", "u_total"],
}

# The ladder: the documented input on its own, the categories on their own, the categories
# plus each derived group separately, then everything. Comparing these is what shows
# whether the lags and z-scores earn their place. `cat+tz` and `cat+z+tz` exist to answer
# one question specifically: whether a trailing baseline beats an expanding one, which the
# onset diagnostics predict it should.
FEATURE_SETS = {
    "unnamed": ("unnamed",),
    "kw_raw": ("keywords",),
    "cat": ("categories",),
    "cat+div": ("categories", "diversity"),
    "cat+lag": ("categories", "lags"),
    "cat+z": ("categories", "zscores"),
    "cat+tz": ("categories", "trailing_z"),
    "cat+z+tz": ("categories", "zscores", "trailing_z"),
    "derived": ("categories", "lags", "zscores", "trailing_z", "diversity", "totals"),
    "all": tuple(FEATURE_BLOCKS),
}

SCORE_FIELDS = ("base_rate", "pr_auc", "roc_auc", "precision", "recall", "f1", "threshold")


def columns_for(df: pd.DataFrame, name: str) -> list[str]:
    """Expand a named feature set into the columns of `df` it covers, in block order.

    Columns a block names but the frame does not hold are skipped, so a set can be asked
    for on any subset of the weekly table. Raises KeyError on an unknown set name.
    """
    present = set(df.columns)
    columns: list[str] = []
    for block in FEATURE_SETS[name]:
        for column in FEATURE_BLOCKS[block](df):
            if column in present and column not in columns and column not in NON_FEATURES:
                columns.append(column)
    return columns


def week_folds(weeks, n_blocks: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds whose boundaries are calendar weeks, across every state.

    The sorted distinct weeks are cut into `n_blocks` contiguous blocks. Block i is the
    validation set and every week strictly before it is the training set, which gives
    `n_blocks - 1` folds. Because whole weeks are selected, a fold boundary is one calendar
    week applied to all states at once, time order is respected, and a (state, week) is
    never split across folds. Returns positional index arrays into `weeks`.
    """
    values = np.asarray(weeks)
    unique = np.unique(values)
    if n_blocks < 2:
        raise ValueError(f"n_blocks must be >= 2 to leave a validation block, got {n_blocks}")
    if len(unique) < n_blocks:
        raise ValueError(f"{len(unique)} distinct weeks cannot be cut into {n_blocks} blocks")

    edges = np.linspace(0, len(unique), n_blocks + 1).astype(int)
    folds = []
    for i in range(1, n_blocks):
        train_weeks = unique[: edges[i]]
        val_weeks = unique[edges[i] : edges[i + 1]]
        folds.append(
            (
                np.flatnonzero(np.isin(values, train_weeks)),
                np.flatnonzero(np.isin(values, val_weeks)),
            )
        )
    return folds


def score(y_true, y_score, threshold: float | None = None) -> dict[str, float]:
    """PR-AUC, ROC-AUC and precision/recall/F1 at a threshold.

    Every ranking metric is NaN when `y_true` holds a single class: sklearn's
    `average_precision_score` returns 0.0 with only a UserWarning there, which would read
    as "the model failed" rather than "this fold cannot be scored", and would drag down any
    average it was included in.

    With no threshold given, the one maximising F1 on these same predictions is used and
    reported. A fixed 0.5 is wrong at a 5.7% positive rate, so the choice is made explicit
    rather than left implicit.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    base_rate = float(y_true.mean()) if len(y_true) else float("nan")

    if len(np.unique(y_true)) < 2:
        undefined = dict.fromkeys(SCORE_FIELDS, float("nan"))
        undefined["base_rate"] = base_rate
        return undefined

    if threshold is None:
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_score)
        with np.errstate(invalid="ignore", divide="ignore"):
            f1s = np.where(
                precisions + recalls > 0, 2 * precisions * recalls / (precisions + recalls), 0.0
            )
        # precision_recall_curve returns one more point than thresholds; the last point is
        # the degenerate (recall 0, precision 1) end of the curve and has no threshold.
        threshold = float(thresholds[int(np.argmax(f1s[:-1]))])

    predicted = y_score >= threshold
    return {
        "base_rate": base_rate,
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "threshold": float(threshold),
    }


def onset_mask(df: pd.DataFrame) -> np.ndarray:
    """True for the FIRST positive week of each episode, per state.

    Ordering on `(state, week)` alone is correct here because this is only ever called on
    one split, where `features.SPLIT_ORDER` has nothing to disambiguate.

    A row whose preceding week is unobserved — the first week of a state's series — is
    False rather than True: an outbreak may already have been running before the data
    starts, and counting it as an onset would credit a detection nobody could have made.
    """
    ordered = df.sort_values(["state", "week"])
    previous = ordered.groupby("state", observed=True)[TARGET].shift(1)
    return (ordered[TARGET].eq(1) & previous.eq(0)).reindex(df.index).to_numpy()


def onset_score(y_true, y_score, onset) -> dict[str, float]:
    """PR-AUC for detecting a new outbreak, with sustained weeks removed.

    Keeps every negative and only the onset positives, so the question becomes "can a
    starting outbreak be picked out of quiet weeks" rather than "can an outbreak already
    in progress be recognised". The second is much easier and dominates the headline
    metric, because roughly three quarters of positive weeks are already in progress.

    Returns NaN when the rows hold no onset at all, matching `score`'s convention for a
    fold that cannot be scored rather than reporting a misleading zero.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    onset = np.asarray(onset, dtype=bool)

    if not onset.any():
        return {"base_rate_onset": float("nan"), "pr_auc_onset": float("nan"), "n_onset": 0}

    keep = (y_true == 0) | onset
    return {
        "base_rate_onset": float(onset[keep].mean()),
        "pr_auc_onset": float(average_precision_score(onset[keep], y_score[keep])),
        "n_onset": int(onset.sum()),
    }


def build_models() -> dict:
    """The estimators to compare, on fixed defaults.

    No hyperparameter search: with roughly four independent seasonal episodes in train, a
    search would fit the noise in those episodes and obscure the feature-set differences
    this comparison exists to measure. `class_weight="balanced"` handles the 5.7% positive
    rate.

    Imputation sits inside each Pipeline so it is fitted per fold, never across the whole
    train split. `hist_gb` has no imputer because it reads NaN natively, so it is the only
    model that sees "no history yet" in a lag or z-score as distinct from the median.
    """
    return {
        "base_rate": DummyClassifier(strategy="prior"),
        "logistic": Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("model", LogisticRegression(class_weight="balanced", max_iter=2000)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        class_weight="balanced", n_estimators=300, random_state=0, n_jobs=-1
                    ),
                ),
            ]
        ),
        "hist_gb": HistGradientBoostingClassifier(class_weight="balanced", random_state=0),
    }


def _positive_proba(model, x) -> np.ndarray:
    """P(outbreak) from a fitted model, by class label rather than column position.

    A fold whose training weeks happen to hold no outbreak at all leaves the estimator with
    a single class, so `predict_proba` returns one column and `[:, 1]` raises. Such a model
    cannot predict a positive, so it scores every row 0.
    """
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(x))
    return model.predict_proba(x)[:, classes.index(1)]


def _fold_predictions(x, y, folds, prototype):
    """Fit `prototype` on each fold's training weeks and predict its validation weeks.

    Returns the out-of-fold score vector (NaN where a row was never in a validation block)
    and a list of (fold number, validation indices, predicted probability).
    """
    out_of_fold = np.full(len(y), np.nan)
    per_fold = []
    for number, (train_idx, val_idx) in enumerate(folds, start=1):
        model = clone(prototype)
        model.fit(x.iloc[train_idx], y[train_idx])
        proba = _positive_proba(model, x.iloc[val_idx])
        out_of_fold[val_idx] = proba
        per_fold.append((number, val_idx, proba))
    return out_of_fold, per_fold


def _train_split(df: pd.DataFrame) -> pd.DataFrame:
    """The train rows, reindexed from 0. The test split never leaves this module."""
    return df[df["split"] == "train"].reset_index(drop=True)


def out_of_fold_predictions(
    df: pd.DataFrame, set_name: str, model=None, n_blocks: int = 5
) -> pd.DataFrame:
    """Out-of-fold P(outbreak) for one configuration, for PR curves and diagnostics.

    Returns only the rows that fell in a validation block, with `y_true`, `y_score` and the
    fold each came from, so a curve can be drawn on exactly the predictions the pooled
    metric was computed over.
    """
    train = _train_split(df)
    y = train[TARGET].to_numpy()
    prototype = build_models()["logistic"] if model is None else model
    folds = week_folds(train["week"], n_blocks=n_blocks)
    out_of_fold, per_fold = _fold_predictions(
        train[columns_for(train, set_name)], y, folds, prototype
    )

    fold_of = np.full(len(train), np.nan)
    for number, val_idx, _ in per_fold:
        fold_of[val_idx] = number
    scored = ~np.isnan(out_of_fold)
    return pd.DataFrame(
        {
            "state": train.loc[scored, "state"].to_numpy(),
            "week": train.loc[scored, "week"].to_numpy(),
            "fold": fold_of[scored].astype(int),
            "y_true": y[scored],
            "y_score": out_of_fold[scored],
        }
    )


def fit_last_fold(df: pd.DataFrame, set_name: str, model=None, n_blocks: int = 5):
    """Fit one configuration on the last fold and return (model, x_val, y_val).

    Permutation importance needs held-out data, so it cannot use a model fitted on all of
    train. The last fold has the longest training history and 68 validation positives,
    which makes it the most informative single fold to inspect.
    """
    train = _train_split(df)
    columns = columns_for(train, set_name)
    y = train[TARGET].to_numpy()
    train_idx, val_idx = week_folds(train["week"], n_blocks=n_blocks)[-1]

    fitted = clone(build_models()["logistic"] if model is None else model)
    fitted.fit(train[columns].iloc[train_idx], y[train_idx])
    return fitted, train[columns].iloc[val_idx], y[val_idx]


def run_comparison(
    df: pd.DataFrame,
    feature_sets: dict | None = None,
    models: dict | None = None,
    n_blocks: int = 5,
) -> pd.DataFrame:
    """Cross-validate every (feature set, model) pair inside the train split.

    Returns one tidy row per fold plus a `fold="pooled"` row per pair, scored on the
    out-of-fold predictions gathered across folds. The pooled row is the headline number:
    with one fold holding only four positives, per-fold metrics on their own are too noisy
    to rank anything, so they are reported alongside to show that spread rather than hidden.

    Each row carries two PR-AUCs. `pr_auc` scores every positive week; `pr_auc_onset`
    scores only the first week of each episode, against the same negatives. Read them
    together — `pr_auc` on its own rewards recognising an outbreak already under way,
    which is both the easier task and the one with no forecasting value.

    The test split is dropped here, not in the caller, so no experiment can reach it.
    """
    feature_sets = FEATURE_SETS if feature_sets is None else feature_sets
    models = build_models() if models is None else models

    train = _train_split(df)
    folds = week_folds(train["week"], n_blocks=n_blocks)
    y = train[TARGET].to_numpy()
    onset = onset_mask(train)

    rows = []
    for set_name in feature_sets:
        columns = columns_for(train, set_name)
        x = train[columns]
        for model_name, prototype in models.items():
            out_of_fold, per_fold = _fold_predictions(x, y, folds, prototype)
            for number, val_idx, proba in per_fold:
                rows.append(
                    {
                        "feature_set": set_name,
                        "model": model_name,
                        "n_features": len(columns),
                        "fold": str(number),
                        "n_val": len(val_idx),
                        "n_val_pos": int(y[val_idx].sum()),
                        **score(y[val_idx], proba),
                        **onset_score(y[val_idx], proba, onset[val_idx]),
                    }
                )
            scored = ~np.isnan(out_of_fold)
            rows.append(
                {
                    "feature_set": set_name,
                    "model": model_name,
                    "n_features": len(columns),
                    "fold": "pooled",
                    "n_val": int(scored.sum()),
                    "n_val_pos": int(y[scored].sum()),
                    **score(y[scored], out_of_fold[scored]),
                    **onset_score(y[scored], out_of_fold[scored], onset[scored]),
                }
            )
            logger.debug(f"{set_name} / {model_name} done")
    return pd.DataFrame(rows)


@app.command()
def main(
    input_path: Path = PROCESSED_DATA_DIR / "weekly.parquet",
    output_path: Path = REPORTS_DIR / "feature_model_comparison.csv",
    n_blocks: int = 5,
):
    logger.info(f"Loading {input_path}...")
    weekly = pd.read_parquet(input_path)

    logger.info(f"Comparing {len(FEATURE_SETS)} feature sets x {len(build_models())} models...")
    results = run_comparison(weekly, n_blocks=n_blocks)

    pooled = results[results["fold"] == "pooled"].sort_values("pr_auc_onset", ascending=False)
    logger.info(
        f"Floors: all-weeks PR-AUC {pooled['base_rate'].iloc[0]:.3f} | "
        f"onset-only {pooled['base_rate_onset'].iloc[0]:.3f}"
    )
    logger.info("Top configurations by pooled ONSET PR-AUC:")
    for _, row in pooled.head(5).iterrows():
        logger.info(
            f"  {row['feature_set']:>8s} / {row['model']:<14s} "
            f"onset {row['pr_auc_onset']:.3f}  all-weeks {row['pr_auc']:.3f}  "
            f"recall {row['recall']:.3f}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    logger.success(f"Saved to {output_path}")


if __name__ == "__main__":
    app()
