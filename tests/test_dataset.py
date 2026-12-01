import numpy as np
import pytest
from scipy import sparse

from flu_nowcasting_from_social_media_text.dataset import mat_to_frame


def _cell(items):
    """Build a 1xN object array, the shape scipy.io.loadmat gives MATLAB cell arrays."""
    cell = np.empty((1, len(items)), dtype=object)
    for i, item in enumerate(items):
        cell[0, i] = item
    return cell


def _strings(words):
    return _cell([np.array([w]) for w in words])


FEATURES = ["unnamed_0", "kw_flu", "kw_swine", "kw_virus"]


@pytest.fixture
def mat():
    """2 states; X columns = 1 leading unnamed column + 3 keywords; train 3 days, test 2."""
    x_tr_a = sparse.csc_array(np.array([[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 3, 1]], dtype=float))
    x_tr_b = sparse.csc_array(np.array([[5, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 7]], dtype=float))
    x_te_a = sparse.csc_array(np.array([[0, 0, 4, 0], [0, 0, 0, 0]], dtype=float))
    x_te_b = sparse.csc_array(np.array([[0, 9, 0, 0], [1, 1, 1, 1]], dtype=float))
    return {
        "flu_locs": _strings(["wyoming", "colorado"]),
        "flu_keywords": _strings(["flu", "swine", "virus"]),
        "flu_X_tr": _cell([x_tr_a, x_tr_b]),
        "flu_Y_tr": _cell([np.array([[0], [0], [1]], dtype=np.uint8)] * 2),
        "flu_X_te": _cell([x_te_a, x_te_b]),
        "flu_Y_te": _cell([np.array([[1], [0]], dtype=np.uint8)] * 2),
    }


def test_mat_to_frame_shape_and_columns(mat):
    df = mat_to_frame(mat)

    assert df.shape == (2 * (3 + 2), 4 + 4)
    assert list(df.columns) == ["state", "split", "day", "outbreak", *FEATURES]
    assert df.isna().sum().sum() == 0


def test_mat_to_frame_values(mat):
    df = mat_to_frame(mat)

    wy_train = df[(df["state"] == "wyoming") & (df["split"] == "train")]
    assert wy_train["day"].tolist() == [0, 1, 2]
    assert wy_train["outbreak"].tolist() == [0, 0, 1]
    assert wy_train["unnamed_0"].tolist() == [1, 0, 0]
    assert wy_train["kw_flu"].tolist() == [0, 2, 0]
    assert wy_train["kw_virus"].tolist() == [0, 0, 1]
    assert df["kw_flu"].dtype == np.int32
    assert df.groupby("split", observed=True).size().to_dict() == {"train": 6, "test": 4}


def test_mat_to_frame_all_zero_state_and_single_row(mat):
    mat["flu_X_tr"][0, 1] = sparse.csc_array((3, 4))
    mat["flu_X_te"][0, 0] = sparse.csc_array(np.array([[0, 2, 0, 0]], dtype=float))
    mat["flu_Y_te"] = _cell([np.array([[1]], dtype=np.uint8), np.array([[1], [0]], dtype=np.uint8)])

    df = mat_to_frame(mat)

    co_train = df[(df["state"] == "colorado") & (df["split"] == "train")]
    assert (co_train[FEATURES] == 0).all().all()
    wy_test = df[(df["state"] == "wyoming") & (df["split"] == "test")]
    assert len(wy_test) == 1
    assert wy_test["kw_flu"].item() == 2


def test_mat_to_frame_keyword_named_like_label_does_not_clash(mat):
    mat["flu_keywords"] = _strings(["flu", "outbreak", "day"])

    df = mat_to_frame(mat)

    assert not df.columns.duplicated().any()
    assert {"outbreak", "kw_outbreak", "day", "kw_day"} <= set(df.columns)


def test_mat_to_frame_rejects_mismatched_x_and_y_rows(mat):
    mat["flu_Y_tr"] = _cell([np.array([[0], [1]], dtype=np.uint8)] * 2)

    with pytest.raises(ValueError, match="rows"):
        mat_to_frame(mat)
