import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from flu_nowcasting_from_social_media_text.modeling.evaluate import (
    columns_for,
    fit_last_fold,
    onset_mask,
    onset_score,
    out_of_fold_predictions,
    run_comparison,
    score,
    week_folds,
)

# Shaped like data/processed/weekly.parquet, holding one column from several blocks.
COLS = [
    "state", "split", "week", "n_days", "outbreak",
    "kw_total", "u_total", "kw_flu", "unnamed_0", "flu", "flu_lag_1", "flu_z", "flu_z8",
    "n_keywords",
]


def _weekly(rows):
    """Build a small weekly frame shaped like data/processed/weekly.parquet."""
    return pd.DataFrame(rows, columns=COLS)


def _grid(n_weeks, states=("alabama", "colorado"), split="train"):
    """Every state x every week, with the label on in the back half of the weeks."""
    return _weekly(
        [
            (state, split, week, 7, int(week >= n_weeks // 2), 10, 9, 1, 2, 1, 1.0, 0.5, 0.4, 3)
            for state in states
            for week in range(n_weeks)
        ]
    )


def test_week_folds_returns_one_fold_fewer_than_blocks():
    weeks = pd.Series(range(20))

    assert len(week_folds(weeks, n_blocks=5)) == 4
    assert len(week_folds(weeks, n_blocks=2)) == 1


def test_week_folds_put_training_weeks_strictly_before_validation_weeks():
    frame = _grid(20)
    weeks = frame["week"]

    for train_idx, val_idx in week_folds(weeks, n_blocks=5):
        train_weeks = set(weeks.iloc[train_idx])
        val_weeks = set(weeks.iloc[val_idx])
        assert train_weeks and val_weeks
        assert not train_weeks & val_weeks  # no week on both sides
        assert max(train_weeks) < min(val_weeks)  # time order respected


def test_week_folds_keep_every_state_of_a_week_together():
    # The rule that matters most: a fold boundary is a calendar week across all states.
    frame = _grid(20, states=("alabama", "colorado", "wyoming"))
    weeks = frame["week"]

    for train_idx, val_idx in week_folds(weeks, n_blocks=5):
        for side in (train_idx, val_idx):
            counts = frame.iloc[side].groupby("week", observed=True).size()
            assert counts.unique().tolist() == [3]  # all three states, every week


def test_week_folds_cover_the_tail_without_overlapping():
    weeks = pd.Series(range(20))
    folds = week_folds(weeks, n_blocks=5)
    validated = [w for _, val_idx in folds for w in weeks.iloc[val_idx]]

    assert sorted(validated) == list(range(4, 20))  # first block is training-only
    assert len(validated) == len(set(validated))  # each week validated once


def test_week_folds_reject_too_few_weeks_or_blocks():
    with pytest.raises(ValueError):
        week_folds(pd.Series(range(3)), n_blocks=5)

    with pytest.raises(ValueError):
        week_folds(pd.Series(range(20)), n_blocks=1)


def test_columns_for_expands_a_set_in_block_order():
    frame = _grid(4)

    assert columns_for(frame, "cat") == ["flu"]
    assert columns_for(frame, "cat+div") == ["flu", "n_keywords"]
    assert columns_for(frame, "cat+lag") == ["flu", "flu_lag_1"]
    assert columns_for(frame, "unnamed") == ["unnamed_0"]
    assert columns_for(frame, "kw_raw") == ["kw_flu"]  # kw_total is not a keyword


def test_columns_for_never_returns_keys_or_the_target():
    frame = _grid(4)

    for name in ("cat", "all", "kw_raw"):
        assert not set(columns_for(frame, name)) & {"state", "split", "week", "n_days", "outbreak"}


def test_columns_for_skips_blocks_whose_columns_are_absent():
    frame = _grid(4).drop(columns=["flu_z", "n_keywords"])

    assert columns_for(frame, "cat+z") == ["flu"]  # the z block contributes nothing
    assert "n_keywords" not in columns_for(frame, "derived")


def test_columns_for_rejects_an_unknown_set():
    with pytest.raises(KeyError):
        columns_for(_grid(4), "kitchen_sink")


def test_score_rates_a_perfect_ranking_and_a_reversed_one():
    perfect = score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    reversed_ = score([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])

    assert perfect["pr_auc"] == pytest.approx(1.0)
    assert perfect["roc_auc"] == pytest.approx(1.0)
    assert perfect["recall"] == pytest.approx(1.0)
    assert reversed_["roc_auc"] == pytest.approx(0.0)


def test_score_of_a_constant_prediction_is_the_base_rate():
    # A constant score cannot rank, so PR-AUC collapses to the positive rate -- the floor
    # every real model has to beat.
    result = score([0, 0, 0, 1], [0.5, 0.5, 0.5, 0.5])

    assert result["base_rate"] == pytest.approx(0.25)
    assert result["pr_auc"] == pytest.approx(0.25)


def test_score_is_nan_when_a_fold_has_a_single_class():
    # sklearn returns 0.0 here with only a warning, which would read as a failed model.
    result = score([0, 0, 0, 0], [0.1, 0.2, 0.3, 0.4])

    assert np.isnan(result["pr_auc"])
    assert np.isnan(result["roc_auc"])
    assert np.isnan(result["f1"])
    assert result["base_rate"] == pytest.approx(0.0)


def test_score_reports_the_threshold_it_chose():
    result = score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])

    assert 0.2 < result["threshold"] <= 0.8


def test_run_comparison_returns_a_pooled_row_per_configuration():
    frame = _grid(20)
    models = {"base_rate": DummyClassifier(strategy="prior")}
    results = run_comparison(
        frame, feature_sets={"cat": ("categories",)}, models=models, n_blocks=5
    )

    assert set(results["fold"]) == {"1", "2", "3", "4", "pooled"}
    assert len(results) == 5
    assert results["feature_set"].unique().tolist() == ["cat"]
    assert results["n_features"].unique().tolist() == [1]
    for column in ("pr_auc", "recall", "base_rate", "n_val_pos"):
        assert column in results.columns


def test_run_comparison_ignores_the_test_split():
    # Test rows must never reach a model, whatever the caller passes in.
    frame = pd.concat([_grid(20), _grid(20, split="test")], ignore_index=True)
    models = {"base_rate": DummyClassifier(strategy="prior")}
    results = run_comparison(
        frame, feature_sets={"cat": ("categories",)}, models=models, n_blocks=5
    )
    train_only = run_comparison(
        _grid(20), feature_sets={"cat": ("categories",)}, models=models, n_blocks=5
    )

    pooled = results[results["fold"] == "pooled"]["n_val"].item()
    assert pooled == train_only[train_only["fold"] == "pooled"]["n_val"].item()


def test_out_of_fold_predictions_cover_every_validated_row_once():
    frame = _grid(20)
    predictions = out_of_fold_predictions(
        frame, "cat", model=DummyClassifier(strategy="prior"), n_blocks=5
    )

    # Weeks 0-3 are the first (training-only) block, so they are never predicted.
    assert sorted(predictions["week"].unique()) == list(range(4, 20))
    assert len(predictions) == 32  # 16 validated weeks x 2 states
    assert sorted(predictions["fold"].unique()) == [1, 2, 3, 4]
    assert predictions["y_true"].isin([0, 1]).all()
    assert predictions["y_score"].notna().all()


def test_fit_last_fold_returns_held_out_rows_only():
    frame = _grid(20)
    model, x_val, y_val = fit_last_fold(
        frame, "cat+lag", model=DummyClassifier(strategy="prior"), n_blocks=5
    )

    assert list(x_val.columns) == ["flu", "flu_lag_1"]
    assert len(x_val) == len(y_val) == 8  # last block is 4 weeks x 2 states
    assert hasattr(model, "classes_")  # it is fitted


def _labelled(labels, state="alabama", split="train", first_week=0):
    """One state's consecutive weeks carrying the given labels."""
    return [
        (state, split, first_week + i, 7, y, 10, 9, 1, 2, 1, 1.0, 0.5, 0.4, 3)
        for i, y in enumerate(labels)
    ]


def test_onset_mask_marks_only_the_first_week_of_each_run():
    frame = _weekly(_labelled([0, 1, 1, 1, 0, 1, 0]))

    assert onset_mask(frame).tolist() == [False, True, False, False, False, True, False]


def test_onset_mask_ignores_an_unobservable_first_week():
    # The episode may already have been running before the data starts, so week 0 cannot
    # be credited as a detectable onset.
    frame = _weekly(_labelled([1, 1, 0]))

    assert onset_mask(frame).tolist() == [False, False, False]


def test_onset_mask_does_not_cross_states():
    rows = _labelled([0, 1], state="alabama")
    rows += _labelled([1, 0], state="colorado")
    frame = _weekly(rows)

    # alabama week 1 turns on; colorado week 0 has no observable predecessor
    assert onset_mask(frame).tolist() == [False, True, False, False]


def test_onset_mask_follows_time_not_stored_row_order():
    frame = _weekly(_labelled([1, 1, 0, 1], first_week=3)[::-1])

    # rows are stored newest-first; the onset is still the week whose predecessor is 0
    assert dict(zip(frame["week"], onset_mask(frame))) == {3: False, 4: False, 5: False, 6: True}


def test_onset_score_drops_sustained_positives():
    y_true = [0, 0, 1, 1, 0]
    y_score = [0.1, 0.2, 0.9, 0.05, 0.3]
    onset = [False, False, True, False, False]

    restricted = onset_score(y_true, y_score, onset)

    # the onset is ranked top of what survives, so the restricted score is perfect
    assert restricted["pr_auc_onset"] == pytest.approx(1.0)
    assert restricted["n_onset"] == 1
    assert restricted["base_rate_onset"] == pytest.approx(0.25)
    # the badly-ranked sustained week drags the unrestricted score below it
    assert score(y_true, y_score)["pr_auc"] < 1.0


def test_onset_score_is_nan_without_any_onset():
    # All positives are sustained, so there is nothing this metric can measure.
    undefined = onset_score([0, 1, 1], [0.1, 0.9, 0.8], [False, False, False])

    assert np.isnan(undefined["pr_auc_onset"])
    assert np.isnan(undefined["base_rate_onset"])
    assert undefined["n_onset"] == 0


def test_run_comparison_reports_the_onset_columns():
    frame = _grid(20)
    models = {"base_rate": DummyClassifier(strategy="prior")}
    results = run_comparison(
        frame, feature_sets={"cat": ("categories",)}, models=models, n_blocks=5
    )

    for column in ("pr_auc_onset", "base_rate_onset", "n_onset"):
        assert column in results.columns
    # _grid turns the label on once per state and leaves it on, so there is exactly one
    # onset per state and it must not be double-counted across folds
    assert results[results["fold"] == "pooled"]["n_onset"].item() == 2
