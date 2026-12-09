import numpy as np
import pandas as pd
import pytest

from flu_nowcasting_from_social_media_text.features import (
    add_category_volumes,
    add_historical_z,
    add_keyword_diversity,
    add_lags,
    add_trailing_z,
    add_week,
    drop_states,
    keyword_columns,
    to_weekly,
)

COLS = ["state", "split", "day", "outbreak", "kw_flu", "kw_sick", "unnamed_0"]

# Shaped like data/processed/weekly.parquet, with one keyword from each of four
# categories: kw_flu and kw_influenza -> flu, kw_cough -> respiratory,
# kw_home -> home, kw_soup -> comfort.
WEEKLY_COLS = [
    "state", "split", "week", "n_days", "outbreak", "kw_total",
    "kw_flu", "kw_influenza", "kw_cough", "kw_home", "kw_soup",
]


def _daily(rows):
    """Build a small daily frame shaped like data/interim/flu.parquet."""
    return pd.DataFrame(rows, columns=COLS)


def _weekly(rows):
    """Build a small weekly frame shaped like data/processed/weekly.parquet."""
    return pd.DataFrame(rows, columns=WEEKLY_COLS)


def _flu_weeks(volumes, split="train", state="alabama", first_week=0):
    """One state's consecutive weeks, where the `flu` volume is each given value."""
    return [
        (state, split, first_week + i, 7, 0, 0, v, 0, 0, 0, 0)
        for i, v in enumerate(volumes)
    ]


@pytest.fixture
def daily():
    """2 states x 2 full train weeks; week 0 labelled 0 and week 1 labelled 1."""
    rows = [
        (state, "train", day, day // 7, 1, 2, 3)
        for state in ("alabama", "colorado")
        for day in range(14)
    ]
    return _daily(rows)


def test_to_weekly_sums_each_week(daily):
    weekly = to_weekly(add_week(daily))

    assert weekly.shape == (4, 10)
    assert list(weekly.columns) == [
        "state", "split", "week", "n_days", "outbreak", "kw_total", "u_total",
        "kw_flu", "kw_sick", "unnamed_0",
    ]
    assert weekly["n_days"].tolist() == [7, 7, 7, 7]
    assert weekly["week"].tolist() == [0, 1, 0, 1]
    assert weekly["outbreak"].tolist() == [0, 1, 0, 1]
    # one day contributes kw_flu=1, kw_sick=2, unnamed_0=3
    assert weekly["kw_flu"].tolist() == [7, 7, 7, 7]
    assert weekly["kw_sick"].tolist() == [14, 14, 14, 14]
    assert weekly["kw_total"].tolist() == [21, 21, 21, 21]
    assert weekly["u_total"].tolist() == [21, 21, 21, 21]


def test_to_weekly_partial_and_all_zero_weeks():
    rows = [("alabama", "train", d, 1, 1, 2, 3) for d in (14, 15, 16)]  # 3-day week 2
    rows += [("alabama", "train", d, 0, 0, 0, 0) for d in range(21, 28)]  # silent week 3
    weekly = to_weekly(add_week(_daily(rows))).set_index("week")

    assert weekly.loc[2, "n_days"] == 3
    assert weekly.loc[2, "kw_flu"] == 3  # only the 3 observed days
    assert weekly.loc[2, "kw_total"] == 9
    assert weekly.loc[3, "n_days"] == 7
    assert weekly.loc[3, "kw_total"] == 0


def test_add_week_uses_the_test_split_boundary():
    # test-split label weeks start at day % 7 == 3, so days 3-9 are a single week
    rows = [("alabama", "test", d, 1, 1, 0, 0) for d in range(3, 10)]
    weekly = to_weekly(add_week(_daily(rows)))

    assert len(weekly) == 1
    assert weekly["n_days"].item() == 7


def test_drop_states_removes_only_the_named_states(daily):
    kept = drop_states(daily, states=("alabama",))

    assert kept["state"].unique().tolist() == ["colorado"]
    assert len(kept) == 14


def test_add_week_rejects_an_unknown_split():
    rows = [("alabama", "monthly", 0, 0, 1, 2, 3)]

    with pytest.raises(ValueError):
        add_week(_daily(rows))


def test_add_category_volumes_sums_each_category():
    # kw_total is 99 and must not reach any category.
    rows = [("alabama", "train", 0, 7, 0, 99, 2, 3, 5, 7, 11)]
    weekly = add_category_volumes(_weekly(rows))

    assert weekly["flu"].item() == 5  # kw_flu + kw_influenza
    assert weekly["respiratory"].item() == 5  # kw_cough
    assert weekly["home"].item() == 7  # kw_home
    assert weekly["comfort"].item() == 11  # kw_soup


def test_add_category_volumes_is_zero_for_absent_categories():
    rows = [("alabama", "train", 0, 7, 0, 99, 2, 3, 5, 7, 11)]
    weekly = add_category_volumes(_weekly(rows))

    # None of these categories has a single keyword column in the frame.
    for category in ("symptom", "family", "medication", "medical", "severity", "season"):
        assert weekly[category].item() == 0


def test_add_keyword_diversity_counts_nonzero_keywords():
    rows = [("alabama", "train", 0, 7, 0, 99, 2, 0, 5, 0, 11)]
    weekly = add_keyword_diversity(_weekly(rows))

    # kw_flu, kw_cough and kw_soup are positive; kw_influenza and kw_home are not.
    assert weekly["n_keywords"].item() == 3


def test_add_keyword_diversity_excludes_kw_total():
    # kw_total matches the `kw_` prefix but is a block sum, not a keyword.
    rows = [("alabama", "train", 0, 7, 0, 99, 0, 0, 0, 0, 0)]
    weekly = add_keyword_diversity(_weekly(rows))

    assert weekly["n_keywords"].item() == 0


def test_keyword_columns_excludes_everything_derived_from_kw_total():
    # On a finished table, lagging and z-scoring kw_total adds four more `kw_` columns
    # that are not keywords either.
    rows = _flu_weeks([10, 20])
    weekly = add_historical_z(add_lags(add_category_volumes(_weekly(rows))))

    derived = [c for c in weekly.columns if c.startswith("kw_total")]
    assert len(derived) == 5  # kw_total, three lags, one z
    assert keyword_columns(weekly) == ["kw_flu", "kw_influenza", "kw_cough", "kw_home", "kw_soup"]


def test_add_keyword_diversity_is_stable_once_lags_exist():
    # Re-running diversity on a finished table must not count the derived columns.
    rows = _flu_weeks([10, 20])
    frame = add_keyword_diversity(add_category_volumes(_weekly(rows)))
    finished = add_historical_z(add_lags(frame))

    assert add_keyword_diversity(finished)["n_keywords"].tolist() == frame["n_keywords"].tolist()


def test_add_keyword_diversity_on_a_silent_week():
    rows = [("alabama", "train", 0, 7, 0, 0, 0, 0, 0, 0, 0)]
    weekly = add_keyword_diversity(_weekly(rows))

    assert weekly["n_keywords"].item() == 0


def test_add_lags_uses_the_previous_weeks():
    weekly = add_lags(add_category_volumes(_weekly(_flu_weeks([10, 20, 30, 40]))))

    assert weekly["flu"].tolist() == [10, 20, 30, 40]
    assert weekly["flu_lag_1"].tolist()[1:] == [10, 20, 30]
    assert weekly["flu_lag_2"].tolist()[2:] == [10, 20]
    assert weekly["flu_lag_3"].tolist()[3:] == [10]
    assert weekly["flu_lag_1"].isna().tolist() == [True, False, False, False]


def test_add_lags_run_train_before_test():
    # Stored order is test-first, because `split` sorts alphabetically. Chronologically
    # these are train 155, train 156, test 0, test 1.
    rows = _flu_weeks([70, 80], split="test")
    rows += _flu_weeks([50, 60], split="train", first_week=155)
    weekly = add_lags(add_category_volumes(_weekly(rows))).set_index(["split", "week"])

    # test week 0 looks back across the seam to the last train week, not forward.
    assert weekly.loc[("test", 0), "flu_lag_1"] == 60
    assert weekly.loc[("test", 1), "flu_lag_1"] == 70
    assert weekly.loc[("train", 156), "flu_lag_1"] == 50
    assert pd.isna(weekly.loc[("train", 155), "flu_lag_1"])


def test_add_lags_do_not_cross_states():
    rows = _flu_weeks([10, 20], state="alabama")
    rows += _flu_weeks([30, 40], state="colorado")
    weekly = add_lags(add_category_volumes(_weekly(rows))).set_index(["state", "week"])

    assert weekly.loc[("colorado", 0), "flu_lag_1"] != 20
    assert pd.isna(weekly.loc[("colorado", 0), "flu_lag_1"])
    assert weekly.loc[("colorado", 1), "flu_lag_1"] == 30


def test_add_lags_preserve_the_input_row_order():
    rows = _flu_weeks([70, 80], split="test")
    rows += _flu_weeks([50, 60], split="train", first_week=155)
    frame = add_category_volumes(_weekly(rows))
    weekly = add_lags(frame)

    assert weekly["split"].tolist() == frame["split"].tolist()
    assert weekly["week"].tolist() == frame["week"].tolist()
    assert weekly["flu"].tolist() == [70, 80, 50, 60]


def test_add_lags_reject_an_unknown_split():
    rows = [("alabama", "monthly", 0, 7, 0, 0, 1, 0, 0, 0, 0)]

    with pytest.raises(ValueError):
        add_lags(add_category_volumes(_weekly(rows)))


def test_add_historical_z_excludes_the_current_week():
    weekly = add_historical_z(add_category_volumes(_weekly(_flu_weeks([10, 20, 30, 40]))))
    z = weekly["flu_z"].tolist()

    # week 2 scores against weeks 0-1: (30 - 15) / std(10, 20)
    assert z[2] == pytest.approx(15 / 7.0710678, rel=1e-6)
    # week 3 scores against weeks 0-2: (40 - 20) / std(10, 20, 30) == 20 / 10
    assert z[3] == pytest.approx(2.0)


def test_add_historical_z_is_nan_for_the_first_two_weeks():
    weekly = add_historical_z(add_category_volumes(_weekly(_flu_weeks([10, 20, 30]))))

    # week 0 has no history at all; week 1 has a single week, so std is undefined.
    assert weekly["flu_z"].isna().tolist() == [True, True, False]


def test_add_historical_z_on_a_flat_history():
    # An unchanging history gives std == 0, which would divide to infinity.
    weekly = add_historical_z(add_category_volumes(_weekly(_flu_weeks([5, 5, 5, 9]))))
    z = weekly["flu_z"]

    assert not np.isinf(z.to_numpy(dtype="float64")).any()
    assert pd.isna(z.iloc[3])


def test_add_trailing_z_scores_against_the_window_only():
    weekly = add_trailing_z(
        add_category_volumes(_weekly(_flu_weeks([10, 20, 30, 100]))), window=3
    )
    z = weekly["flu_z3"]

    # week 3 scores against weeks 0-2: mean(10, 20, 30) = 20, std = 10, so (100 - 20) / 10
    assert z.iloc[3] == pytest.approx(8.0)


def test_add_trailing_z_is_nan_until_the_window_is_full():
    weekly = add_trailing_z(
        add_category_volumes(_weekly(_flu_weeks([10, 20, 30, 100]))), window=3
    )

    # a partial window is not scored at all, rather than scored on fewer weeks
    assert weekly["flu_z3"].isna().tolist() == [True, True, True, False]


def test_add_trailing_z_forgets_weeks_older_than_the_window():
    # The whole point of the trailing window: the two states differ only in week 0, which
    # is outside the 3-week baseline for week 4, so their scores there must be identical.
    rows = _flu_weeks([1000, 10, 20, 30, 100], state="alabama")
    rows += _flu_weeks([5, 10, 20, 30, 100], state="colorado")
    frame = add_category_volumes(_weekly(rows))
    trailing = add_trailing_z(frame, window=3).set_index(["state", "week"])
    expanding = add_historical_z(frame).set_index(["state", "week"])

    assert trailing.loc[("alabama", 4), "flu_z3"] == pytest.approx(
        trailing.loc[("colorado", 4), "flu_z3"]
    )
    # the expanding baseline still carries week 0, so it cannot tell the same story
    assert expanding.loc[("alabama", 4), "flu_z"] != pytest.approx(
        expanding.loc[("colorado", 4), "flu_z"]
    )


def test_add_trailing_z_on_a_flat_window():
    # An unchanging baseline gives std == 0, which would divide to infinity.
    weekly = add_trailing_z(add_category_volumes(_weekly(_flu_weeks([5, 5, 5, 9]))), window=3)
    z = weekly["flu_z3"]

    assert not np.isinf(z.to_numpy(dtype="float64")).any()
    assert pd.isna(z.iloc[3])


def test_add_trailing_z_does_not_cross_states():
    rows = _flu_weeks([10, 20, 30, 100], state="alabama")
    rows += _flu_weeks([10, 20, 30, 100], state="colorado")
    weekly = add_trailing_z(add_category_volumes(_weekly(rows)), window=3)

    # 8 rows in, 8 out, and colorado's first three weeks have no baseline of their own
    assert len(weekly) == 8
    assert weekly.set_index(["state", "week"]).loc[("colorado", 2), "flu_z3"] != weekly.set_index(
        ["state", "week"]
    ).loc[("alabama", 3), "flu_z3"]
    assert pd.isna(weekly.set_index(["state", "week"]).loc[("colorado", 2), "flu_z3"])


def test_add_trailing_z_runs_train_before_test():
    # Stored order is test-first, so a naive window would run backwards in time.
    rows = _flu_weeks([100, 200], split="test")
    rows += _flu_weeks([10, 20, 30], split="train", first_week=154)
    weekly = add_trailing_z(add_category_volumes(_weekly(rows)), window=3).set_index(
        ["split", "week"]
    )

    # test week 0 is the 4th week chronologically, so it scores against train 154-156
    assert weekly.loc[("test", 0), "flu_z3"] == pytest.approx(8.0)
    assert pd.isna(weekly.loc[("train", 156), "flu_z3"])
