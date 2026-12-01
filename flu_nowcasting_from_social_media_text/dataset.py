from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import scipy.io
import typer

from flu_nowcasting_from_social_media_text.config import INTERIM_DATA_DIR, RAW_DATA_DIR

app = typer.Typer()

SPLITS = {"train": ("flu_X_tr", "flu_Y_tr"), "test": ("flu_X_te", "flu_Y_te")}


def _cell_strings(cell) -> list[str]:
    """Turn a MATLAB 1xN cell array of strings into a list of Python strings."""
    return [str(np.asarray(item).ravel()[0]) for item in np.asarray(cell).ravel()]


def _feature_names(keywords: list[str], n_features: int) -> list[str]:
    """`unnamed_<i>` for the leading extra columns, then `kw_<keyword>` for the rest.

    In the raw file X has 20 more columns than there are keywords, and the extras come
    FIRST: columns 0-19 are integers that never decrease from left to right in any row
    (not word counts), and column 20 is the most frequent one overall, matching the
    first keyword, "flu".

    The `kw_` prefix matters: "outbreak" is itself a keyword and would otherwise clash
    with the label column.
    """
    n_extra = n_features - len(keywords)
    if n_extra < 0:
        raise ValueError(f"{len(keywords)} keywords but X has only {n_features} columns")
    return [f"unnamed_{i}" for i in range(n_extra)] + [f"kw_{k}" for k in keywords]


def mat_to_frame(mat: dict) -> pd.DataFrame:
    """Flatten the MATLAB flu dataset into one tidy DataFrame.

    One row per (state, split, day), with columns `state`, `split`, `day`, `outbreak`
    followed by one integer count column per feature.
    """
    states = _cell_strings(mat["flu_locs"])
    keywords = _cell_strings(mat["flu_keywords"])

    cells = {name: np.asarray(mat[name]).ravel() for pair in SPLITS.values() for name in pair}
    for name, cell in cells.items():
        if len(cell) != len(states):
            raise ValueError(f"{name} has {len(cell)} entries but there are {len(states)} states")

    frames = []
    columns = None
    for split, (x_name, y_name) in SPLITS.items():
        for state, x, y in zip(states, cells[x_name], cells[y_name]):
            x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
            y = np.asarray(y).ravel()
            if x.shape[0] != y.shape[0]:
                raise ValueError(
                    f"{state}/{split}: X has {x.shape[0]} rows but Y has {y.shape[0]}"
                )
            if columns is None:
                columns = _feature_names(keywords, x.shape[1])
            elif x.shape[1] != len(columns):
                raise ValueError(
                    f"{state}/{split}: X has {x.shape[1]} columns, expected {len(columns)}"
                )

            features = pd.DataFrame(x.astype(np.int32), columns=columns)
            meta = pd.DataFrame(
                {
                    "state": state,
                    "split": split,
                    "day": np.arange(len(y)),
                    "outbreak": y.astype(np.int8),
                }
            )
            frames.append(pd.concat([meta, features], axis=1))

    if not frames:
        raise ValueError("The dataset contains no states")

    df = pd.concat(frames, ignore_index=True)
    df["state"] = df["state"].astype("category")
    df["split"] = df["split"].astype("category")
    return df


def load_flu_mat(path: Path) -> pd.DataFrame:
    """Read the raw .mat file and return it as a tidy DataFrame."""
    return mat_to_frame(scipy.io.loadmat(path))


@app.command()
def main(
    input_path: Path = RAW_DATA_DIR / "influenza_outbreak_dataset.mat",
    output_path: Path = INTERIM_DATA_DIR / "flu.parquet",
):
    logger.info(f"Loading {input_path}...")
    df = load_flu_mat(input_path)
    logger.info(f"Loaded {df.shape[0]:,} rows x {df.shape[1]:,} columns")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    logger.success(f"Saved to {output_path}")


if __name__ == "__main__":
    app()
