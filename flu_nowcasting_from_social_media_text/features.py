from pathlib import Path

from loguru import logger
import pandas as pd
import typer

from flu_nowcasting_from_social_media_text.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR

app = typer.Typer()

# Label weeks start on day % 7 == 0 in train but day % 7 == 3 in test, so adding
# these offsets puts every week boundary on a multiple of 7.
WEEK_OFFSETS = {"train": 0, "test": 4}

# Keyword counts are missing for 82% of georgia's weeks and 67% of alaska's;
# every other state is under 14%.
EXCLUDED_STATES = ("alaska", "georgia")

KEY_COLS = ["state", "split", "week"]


def feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """The keyword columns and the undocumented leading columns, in file order."""
    keywords = [c for c in df.columns if c.startswith("kw_")]
    unnamed = [c for c in df.columns if c.startswith("unnamed_")]
    return keywords, unnamed


def add_week(df: pd.DataFrame) -> pd.DataFrame:
    """Number each state's label-weeks within its split, starting at 0."""
    offset = df["split"].map(WEEK_OFFSETS).astype(int)
    return df.assign(week=((df["day"] + offset) // 7).astype("int16"))


def to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse daily rows into one row per (state, split, week).

    Counts are summed. `outbreak` is constant within a week so it is taken as-is, and
    `n_days` records how many days the week actually covers (7, except at split edges).
    """
    keywords, unnamed = feature_columns(df)
    features = keywords + unnamed

    grouped = df.groupby(KEY_COLS, observed=True)

    # One vectorised sum over the whole feature block. Summing them as 500+ named
    # aggregations instead builds the result column by column, which is slow enough
    # that pandas warns about it.
    counts = grouped[features].sum().astype("int32")
    summary = pd.DataFrame(
        {
            "n_days": grouped.size().astype("int8"),
            "outbreak": grouped["outbreak"].first(),
            "kw_total": counts[keywords].sum(axis=1).astype("int32"),
            "u_total": counts[unnamed].sum(axis=1).astype("int32"),
        }
    )

    return pd.concat([summary, counts], axis=1).reset_index()


def drop_states(df: pd.DataFrame, states: tuple[str, ...] = EXCLUDED_STATES) -> pd.DataFrame:
    """Remove states whose keyword counts are mostly missing."""
    kept = df[~df["state"].isin(states)].copy()
    if hasattr(kept["state"], "cat"):
        kept["state"] = kept["state"].cat.remove_unused_categories()
    return kept


@app.command()
def main(
    input_path: Path = INTERIM_DATA_DIR / "flu.parquet",
    output_path: Path = PROCESSED_DATA_DIR / "weekly.parquet",
):
    logger.info(f"Loading {input_path}...")
    daily = pd.read_parquet(input_path)

    weekly = drop_states(to_weekly(add_week(daily)))
    logger.info(
        f"{weekly.shape[0]:,} state-weeks x {weekly.shape[1]:,} columns "
        f"from {weekly['state'].nunique()} states"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    weekly.to_parquet(output_path, index=False)
    logger.success(f"Saved to {output_path}")


if __name__ == "__main__":
    app()
