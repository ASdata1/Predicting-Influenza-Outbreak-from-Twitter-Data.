from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import typer

from flu_nowcasting_from_social_media_text.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR

app = typer.Typer()

# Label weeks start on day % 7 == 0 in train but day % 7 == 3 in test, so adding
# these offsets puts every week boundary on a multiple of 7.
WEEK_OFFSETS = {"train": 0, "test": 4}

# Chronological order of the splits. `split` is a categorical whose categories sort
# alphabetically ("test" < "train"), so the stored row order runs BACKWARDS in time and
# anything time-ordered has to sort on this instead.
SPLIT_ORDER = {"train": 0, "test": 1}

# Keyword counts are missing for 82% of georgia's weeks and 67% of alaska's;
# every other state is under 14%.
EXCLUDED_STATES = ("alaska", "georgia")

KEY_COLS = ["state", "split", "week"]

LAGS = (1, 2, 3)

# Baseline length for the trailing z-score, in weeks. Long enough to estimate a mean and
# standard deviation, short enough that the baseline is "recently, for this state" rather
# than "this state's whole history" — which is what the expanding z-score in
# `add_historical_z` measures instead. Episodes run a median of 3 weeks, so an 8-week
# window still holds mostly pre-episode weeks at the moment an outbreak starts, and that
# is deliberate: it makes the feature a detector of NEW elevation rather than of elevation.
Z_WINDOW = 8

# Semantic groups over the 525 keywords in `flu_keywords`, used to collapse the sparse
# per-keyword block into a handful of dense volume columns.
#
# How membership was decided, and the limits of that:
#
# - Assigned BY HAND, by reading the whole vocabulary and sorting it by meaning. This is
#   the one part of the pipeline with no table or chart behind it.
# - The label was never consulted. Membership does not use `outbreak`, any correlation
#   with it, or the notebook's outbreak-lift table, so the lexicon is leakage-free by
#   construction. Choosing words by label correlation would be supervised selection over
#   the test split as well as train.
# - Some entries need domain knowledge the data cannot supply: "thera" is TheraFlu and
#   "mist" is FluMist, both brand names rather than stray words.
# - Categories OVERLAP by design. This is not a partition: "household" counts towards
#   both `home` and `family`, and "cough" towards both `respiratory` and `symptom`.
# - Roughly 220 keywords are deliberately left out of every category, being filler
#   ("soon", "whatever", "definitely") or Indonesian/Malay ("sakit", "panas", "udah").
# - Around 20-30 of the ~305 assignments are judgment calls rather than facts; the
#   debatable ones carry an inline comment where they landed. Nothing here checks that a
#   category's words actually co-move across state-weeks, so a group that does not hold
#   together would not be detected.
# fmt: off
# Kept hand-wrapped: one line per string would run to ~400 lines and make the
# lexicon far harder to read and review than the grouping it encodes.
KEYWORD_CATEGORIES = {
    "flu": (
        # "cold"/"colds" read as the common cold here, not as temperature.
        "flu", "influenza", "swine", "avian", "bird", "birds", "pig", "pigs", "virus",
        "viruses", "viral", "strain", "strains", "epidemic", "pandemic", "outbreak",
        "plague", "ebola", "pox", "mono", "cold", "colds", "sick", "sicker", "sickness",
        "ill", "illness", "illnesses", "disease", "bug", "bugs", "germs", "infection",
        "infections", "infected", "infect", "infectious", "contagious", "contracted",
        "caught", "catch", "catching", "spread", "spreading", "poisoning",
    ),
    "respiratory": (
        "cough", "coughing", "throat", "sore", "sinus", "respiratory", "ear", "slime",
        "bronchitis", "pneumonia", "tonsillitis", "strep", "allergies",
    ),
    "symptom": (
        # "100" to "104" and "degree" are fever readings, not counts of anything.
        "symptom", "symptoms", "fever", "chills", "aches", "ache", "aching", "achy",
        "pain", "pains", "headache", "migraine", "nausea", "nauseous", "vomiting",
        "vomit", "puke", "puking", "throwing", "threw", "throw", "diarrhea", "cramps",
        "cramp", "stomach", "stomache", "tummy", "dizzy", "weak", "exhausted", "tired",
        "sweating", "temp", "degree", "dehydrated", "dehydration", "appetite", "onset",
        "episode", "100", "101", "102", "103", "104",
    ),
    "home": (
        "home", "house", "bed", "couch", "room", "rest", "sleep", "sleeping", "slept",
        "nap", "laying", "stay", "staying", "stayed", "awake", "woke", "wake",
        "household",
    ),
    "family": (
        # "care" is ambiguous between caregiving and "don't care".
        "family", "kids", "children", "daughter", "husband", "wife", "hubby", "brother",
        "sister", "dad", "bro", "mate", "household", "care", "pregnant",
    ),
    "comfort": (
        "soup", "noodle", "chicken", "tea", "juice", "water", "drink", "drinking",
        "lemon", "ginger", "wine", "cup", "bottle", "warm", "hot", "eat", "eaten", "ate",
        "food", "fluids",
    ),
    "recovery": (
        # "kick"/"kicking"/"kicked" are a coin flip: "flu is kicking my ass" is severity,
        # "finally kicked it" is recovery. Likewise "beat", "fine" and "normal".
        "recover", "recovered", "recovering", "recovery", "mend", "healing", "survive",
        "survived", "fine", "normal", "finally", "officially", "kicked", "kick",
        "kicking", "beat", "rid", "slowly", "energy", "healthy", "health", "ready",
    ),
    "medication": (
        # "thera" is TheraFlu and "mist" is FluMist.
        "medicine", "meds", "medication", "antibiotics", "tylenol", "syrup", "pills",
        "tablets", "dose", "thera", "mist", "remedy", "remedies", "cure", "cures",
        "combo", "vitamin", "vitamins", "boost",
    ),
    "medical": (
        "doctor", "doctors", "doc", "nurse", "hospital", "hospitalized", "clinic",
        "emergency", "test", "tests", "tested", "diagnosed", "positive", "confirmed",
        "case", "cases", "complications", "activity",
    ),
    "prevention": (
        "vaccine", "vaccines", "vaccination", "vaccinated", "shot", "shots", "jab",
        "mask", "masks", "sanitizer", "wash", "hands", "prevent", "avoid", "quarantine",
        "quarantined", "immune", "immunity", "safe", "careful", "wear",
    ),
    "severity": (
        "severe", "serious", "worst", "worse", "awful", "horrible", "terrible",
        "miserable", "nasty", "rough", "deadly", "killer", "kills", "killed", "killing",
        "kill", "dying", "die", "died", "death", "deaths", "struck", "knocked", "ridden",
        "suffering", "battling", "fight", "fighting", "dreaded", "shitty", "crappy",
        "crap", "sucks", "suck", "risk", "lost", "loss",
    ),
    "season": (
        "season", "winter", "summer", "spring", "weather", "snow", "rain", "holiday",
        "holidays",
    ),
    "absence": (
        # "break", "leave", "shift" and "trip" are all ambiguous outside this context.
        "work", "working", "worked", "works", "school", "class", "classes", "office",
        "gym", "missed", "missing", "miss", "cancelled", "cancel", "plans", "finals",
        "boss", "shift", "excuse", "leave", "break", "vacation", "trip",
    ),
}
# fmt: on

CATEGORY_COLUMNS = tuple(KEYWORD_CATEGORIES)

# What gets lagged and z-scored: the category volumes plus the existing block sum.
AGGREGATE_COLUMNS = CATEGORY_COLUMNS + ("kw_total",)


def feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """The keyword columns and the undocumented leading columns, in file order."""
    keywords = [c for c in df.columns if c.startswith("kw_")]
    unnamed = [c for c in df.columns if c.startswith("unnamed_")]
    return keywords, unnamed


def keyword_columns(df: pd.DataFrame) -> list[str]:
    """The per-keyword count columns, excluding everything derived from them.

    `to_weekly` adds the `kw_total` block sum, and lagging and z-scoring it adds
    `kw_total_lag_*` and `kw_total_z`, so on a finished weekly frame 530 columns start
    with `kw_` and only 525 are keywords. No keyword is called "total", so dropping the
    whole `kw_total*` family is enough. `feature_columns` runs on the daily frame, before
    any of these exist, so it does not need the distinction.
    """
    return [c for c in df.columns if c.startswith("kw_") and not c.startswith("kw_total")]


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


def add_category_volumes(df: pd.DataFrame) -> pd.DataFrame:
    """One column per entry in `KEYWORD_CATEGORIES`, summing that group's counts.

    Only the keyword columns actually present are summed, so the lexicon can be applied
    to a frame holding any subset of the vocabulary. A category with none of its words
    present sums to 0.
    """
    present = set(df.columns)
    volumes = {
        name: df[[c for c in (f"kw_{k}" for k in terms) if c in present]]
        .sum(axis=1)
        .astype("int32")
        for name, terms in KEYWORD_CATEGORIES.items()
    }
    return pd.concat([df, pd.DataFrame(volumes, index=df.index)], axis=1)


def add_keyword_diversity(df: pd.DataFrame) -> pd.DataFrame:
    """`n_keywords`: how many distinct keywords appeared at all in each state-week.

    Unlike the counts this is not additive over days, so it has to be read off the weekly
    sums rather than summed out of the daily table. Named like `n_days` rather than with a
    `kw_` prefix, so it does not land in the keyword namespace it measures.
    """
    keywords = keyword_columns(df)
    return df.assign(n_keywords=(df[keywords] > 0).sum(axis=1).astype("int16"))


def _chronological(df: pd.DataFrame) -> pd.DataFrame:
    """Sort into real time order: each state's train weeks, then its test weeks.

    The stored order is test-first, because `split` is a categorical and "test" sorts
    before "train". `week` restarts at 0 in each split, so it cannot order rows alone.
    """
    order = df["split"].map(SPLIT_ORDER).astype(int)
    ordered = df.assign(_order=order).sort_values(["state", "_order", "week"])
    return ordered.drop(columns="_order")


def add_lags(
    df: pd.DataFrame,
    columns: tuple[str, ...] = AGGREGATE_COLUMNS,
    lags: tuple[int, ...] = LAGS,
) -> pd.DataFrame:
    """Each aggregate's volume 1-3 weeks earlier, per state, in chronological order.

    Lags are taken per state over the whole timeline, so they cross the train/test seam:
    test weeks are genuinely later than train weeks, so looking back across the boundary
    is causal. Each state's earliest weeks have no predecessor and stay NaN. The sort is
    internal -- rows come back in the caller's original order.
    """
    ordered = _chronological(df)
    grouped = ordered.groupby("state", observed=True)
    lagged = {
        f"{col}_lag_{k}": grouped[col].shift(k)
        for col in columns
        if col in df.columns
        for k in lags
    }
    return df.join(pd.DataFrame(lagged))


def add_historical_z(
    df: pd.DataFrame, columns: tuple[str, ...] = AGGREGATE_COLUMNS
) -> pd.DataFrame:
    """Standardise each aggregate against that state's own earlier weeks.

    The baseline is an expanding mean and standard deviation over every week BEFORE the
    current one, so a week never contributes to the mean it is scored against. Week 0 has
    no history and week 1 has a single observation, so both stay NaN. A flat history
    gives a zero standard deviation; those become NaN rather than infinity, matching the
    table's missing-value convention.
    """
    ordered = _chronological(df)
    states = ordered["state"]
    scores = {}
    for col in columns:
        if col not in df.columns:
            continue
        prior = ordered.groupby("state", observed=True)[col].shift(1)
        by_state = prior.groupby(states, observed=True)
        mean = by_state.transform(lambda s: s.expanding().mean())
        std = by_state.transform(lambda s: s.expanding().std())
        scores[f"{col}_z"] = ((ordered[col] - mean) / std).replace([np.inf, -np.inf], np.nan)
    return df.join(pd.DataFrame(scores))


def add_trailing_z(
    df: pd.DataFrame,
    columns: tuple[str, ...] = AGGREGATE_COLUMNS,
    window: int = Z_WINDOW,
) -> pd.DataFrame:
    """Standardise each aggregate against that state's own most recent `window` weeks.

    Identical in construction to `add_historical_z` except that the baseline is a fixed
    trailing window rather than all of history, and it answers a different question:
    "is this week unusual for this state *lately*" instead of "unusual for this state
    ever". The expanding baseline averages over whole years, so it is dominated by the
    seasonal cycle and a mid-season week scores low against it even when volume has just
    jumped; a trailing baseline does not have that problem.

    `shift(1)` before the window is what keeps it leak-free — a week never contributes to
    the baseline it is scored against. The full window is required, so the first `window`
    weeks of each state are NaN. A flat baseline gives a zero standard deviation and
    becomes NaN rather than infinity, as elsewhere in this table.
    """
    ordered = _chronological(df)
    states = ordered["state"]
    scores = {}
    for col in columns:
        if col not in df.columns:
            continue
        prior = ordered.groupby("state", observed=True)[col].shift(1)
        by_state = prior.groupby(states, observed=True)
        mean = by_state.transform(lambda s: s.rolling(window).mean())
        std = by_state.transform(lambda s: s.rolling(window).std())
        scores[f"{col}_z{window}"] = ((ordered[col] - mean) / std).replace(
            [np.inf, -np.inf], np.nan
        )
    return df.join(pd.DataFrame(scores))


@app.command()
def main(
    input_path: Path = INTERIM_DATA_DIR / "flu.parquet",
    output_path: Path = PROCESSED_DATA_DIR / "weekly.parquet",
):
    logger.info(f"Loading {input_path}...")
    daily = pd.read_parquet(input_path)

    weekly = drop_states(to_weekly(add_week(daily)))
    weekly = add_category_volumes(weekly)
    weekly = add_keyword_diversity(weekly)
    weekly = add_lags(weekly)
    weekly = add_historical_z(weekly)
    weekly = add_trailing_z(weekly)
    logger.info(
        f"{weekly.shape[0]:,} state-weeks x {weekly.shape[1]:,} columns "
        f"from {weekly['state'].nunique()} states"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    weekly.to_parquet(output_path, index=False)
    logger.success(f"Saved to {output_path}")


if __name__ == "__main__":
    app()
