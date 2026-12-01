import pandas as pd
import pytest

from flu_nowcasting_from_social_media_text.features import (
    add_week,
    drop_states,
    to_weekly,
)

COLS = ["state", "split", "day", "outbreak", "kw_flu", "kw_sick", "unnamed_0"]


def _daily(rows):
    """Build a small daily frame shaped like data/interim/flu.parquet."""
    return pd.DataFrame(rows, columns=COLS)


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
