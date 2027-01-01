"""The cleaning study splits first and cleans only the training rows."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cyberlab_verify import cleaning

KEY = "nf_unsw_nb15_v2"


@pytest.fixture
def done(tmp_path: Path) -> Path:
    """3,000 rows with many repeats and some conflicts, read in chunks that cut across them."""
    rng = np.random.default_rng(0)
    cls = rng.choice(["Benign", "DoS", "Worms"], size=3000, p=[0.8, 0.17, 0.03])
    a = rng.integers(0, 400, size=3000)
    df = pd.DataFrame(
        {
            "IPV4_SRC_ADDR": "10.0.0.1", "L4_SRC_PORT": np.arange(3000), "IPV4_DST_ADDR": "10.0.0.2",
            "L4_DST_PORT": 80, "A": a, "B": (a % 7) / 3, "RATE": (a * 1.5).astype(object),
            "Label": (cls != "Benign").astype(int), "Attack": cls,
        }
    )  # fmt: skip
    df.loc[[5, 6], "RATE"] = ["Infinity", "oops"]
    df.loc[7, "Attack"] = None
    raw = tmp_path / "data" / KEY / "raw"
    raw.mkdir(parents=True)
    df.to_csv(raw / "NF-UNSW-NB15-v2.csv", index=False)
    out = tmp_path / "out"
    cleaning.canonicalize(KEY, tmp_path / "data", out, chunk=700)
    cleaning.split(KEY, out, 101)
    return out / KEY


def test_nothing_is_lost_before_the_split(done: Path) -> None:
    src = json.loads((done / "source.json").read_text())
    rows = pd.read_parquet(done / "rows.parquet")
    x = pd.read_parquet(done / "predictors.parquet")
    assert src["rows_in_file"] == 3000 and not src["full_release"]
    assert src["predictors"] == ["A", "B", "RATE"]
    assert src["missing_targets"] == 1 and len(rows) == 2999
    bad = pd.read_csv(done / "unreadable_values.csv")
    assert bad["row_id"].tolist() == [5, 6] and x["RATE"].isna().sum() == 2
    # a group is exactly one distinct predictor row
    same = x.iloc[rows["row_id"]].groupby(["A", "B", "RATE"], dropna=False).ngroup()
    assert (
        pd.DataFrame({"g": rows["group"], "s": same.to_numpy()}).drop_duplicates().shape[0]
        == (src["groups"])
    )
    assert same.nunique() == src["groups"]


def test_parts_share_no_group_and_keep_every_class(done: Path) -> None:
    led = json.loads((done / "split101" / "ledger.json").read_text())
    rows = pd.read_parquet(done / "rows.parquet")
    part = pd.read_parquet(done / "split101" / "partition.parquet")
    assert part["row_id"].tolist() == rows["row_id"].tolist()
    assert rows.assign(part=part["part"]).groupby("group")["part"].nunique().max() == 1
    assert not led["exploratory"]
    for name, want in (("train", 0.7), ("val", 0.1), ("test", 0.2)):
        assert led["parts"][name]["share"] == pytest.approx(want, abs=0.03)


def test_policies(done: Path) -> None:
    rows = pd.read_parquet(done / "rows.parquet").set_index("row_id")
    t = pd.read_parquet(done / "split101" / "training.parquet").set_index("row_id")
    train = rows.loc[t.index]
    clash = train.groupby("group")["class"].transform("nunique") > 1
    assert clash.any()

    def counts(p: str) -> dict[str, int]:
        return train.loc[t[p] == 0, "class"].value_counts().to_dict()

    p2 = train[t["P2"] == 0]
    pd.testing.assert_frame_equal(p2, train.drop_duplicates(["group", "class"]))
    assert (t["P3"] == 0).equals(~clash)
    pd.testing.assert_frame_equal(train[t["P4"] == 0], train[~clash].drop_duplicates("group"))
    for s in cleaning.TRAIN_SEEDS:
        assert counts(f"P8-s{s}") == counts("P2")
        assert set(counts(f"P5-s{s}").values()) == {train["class"].value_counts().min()}
        assert (t[f"P6-s{s}"] == 0).all()  # no class reaches the cap
    assert not t["P8-s42"].equals(t["P8-s43"])
    w = json.loads((done / "split101" / "ledger.json").read_text())["p7_class_weights"]
    n = train["class"].value_counts()
    assert w["Worms"] == pytest.approx(len(train) / (3 * n["Worms"]))


def test_the_same_seed_gives_the_same_split_and_big_groups_move() -> None:
    group = np.r_[np.zeros(300, int), np.arange(1, 701)]
    code = np.zeros(1000, int)
    parts = [cleaning._assign(group, code, 1, s) for s in range(20)]
    assert (parts[3] == cleaning._assign(group, code, 1, 3)).all()
    share = [np.bincount(p[group], minlength=3) / 1000 for p in parts]
    assert all(abs(s[0] - 0.7) < 0.01 for s in share)


def test_a_rare_class_reaches_every_part() -> None:
    group = np.arange(103)
    code = np.r_[np.zeros(100, int), 1, 1, 1]
    for s in range(20):
        part = cleaning._assign(group, code, 2, s)
        assert sorted(part[100:]) == [0, 1, 2]
