"""Cleaning study, Steps 3-5, 7 and 9: split the full file first, then clean only the training part.

`canonicalize` reads the original CSV once, in chunks, and never samples, caps, deduplicates or
drops a labelled row. Each row keeps its position in the file as `row_id` and gets a group: rows
with the same complete predictor vector share one group, whatever their class.
`split` gives whole groups to train (70%), val (10%) or test (20%).
`policies` applies P1-P8 to the training rows alone and records a reason for every dropped row.

Files, under OUT/<dataset>/: source.json, predictors.parquet (float64, rows in file order),
excluded.parquet (addresses, ports and the original labels), rows.parquet (row_id, group, class)
and, per partition seed, split<seed>/partition.parquet, training.parquet and ledger.json.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from cyberlab_data.common import BENIGN, sha256_file, shortcut_scan
from cyberlab_data.netflow import CHUNK, IDENTIFIERS, VARIANTS, _find_csv, info_for
from cyberlab_verify.reproduce import write_json

SPLIT_SEEDS = (101, 202, 303, 404, 505)
TRAIN_SEEDS = (42, 43, 44, 45, 46)
PARTS = ("train", "val", "test")
SHARES = np.array([0.7, 0.1, 0.2])
CLASS_CAP = 50_000
# flows in each release, from the University of Queensland catalogue (read 1 January 2027)
CATALOGUE_ROWS = {
    "nf_unsw_nb15_v2": 2_390_275,
    "nf_ton_iot_v2": 16_940_496,
    "nf_cse_cic_ids2018_v2": 18_893_708,
    "nf_bot_iot_v2": 37_763_497,
}
# spelling variants only; class names that mean different things are never merged here
CLASS_MAP_VERSION = "1"
CLASS_MAP = {"Benign": BENIGN, "benign": BENIGN, "Infilteration": "Infiltration"}
# training.parquet: 0 = the policy keeps the row, otherwise why it is dropped
REASONS = {1: "repeat of an earlier row", 2: "conflicting group", 3: "not drawn by the sample"}


def _numbers(df: pd.DataFrame, start: int, bad: list[dict[str, Any]]) -> pd.DataFrame:
    """Every predictor as float64, unrounded. Unreadable or infinite values become missing and
    are logged with their original text; the row is kept."""
    out = {}
    for c in df.columns:
        raw = df[c]
        num = pd.to_numeric(raw, errors="coerce")
        v = num.to_numpy(dtype="float64", na_value=np.nan, copy=True)
        if num.dtype.kind in "iu" and (np.abs(v) > 2**53).any():
            raise ValueError(f"{c} holds whole numbers too large to store without rounding")
        v[np.isinf(v)] = np.nan
        for i in np.flatnonzero(np.isnan(v) & raw.notna().to_numpy()):
            bad.append({"row_id": start + int(i), "column": c, "value": str(raw.iloc[i])})
        v[v == 0] = 0.0  # -0.0 and 0.0 are the same value
        v[np.isnan(v)] = np.nan  # one bit pattern for missing
        out[c] = v
    return pd.DataFrame(out)


def _check_groups(path: Path, group: np.ndarray, kept: np.ndarray) -> None:
    """Matching hashes must mean equal rows: compare every row with the first of its group."""
    first = np.empty(int(group.max()) + 1, dtype=np.int64)
    first[group[::-1]] = np.arange(len(group))[::-1]
    for c in pq.read_schema(path).names:
        v = pq.read_table(path, columns=[c]).column(0).to_numpy()[kept]
        if not np.array_equal(v, v[first[group]], equal_nan=True):
            raise RuntimeError(f"two different rows share a hash (column {c}); nothing was saved")


def canonicalize(
    dataset: str, datasets_root: Path, out: Path, drop: tuple[str, ...] = (), chunk: int = CHUNK
) -> dict[str, Any]:
    variant = VARIANTS[dataset]
    raw = datasets_root / dataset / "raw"
    path = _find_csv(raw, variant)
    if path is None:
        raise FileNotFoundError(f"no CSV for {variant.display} in {raw}")
    folder = out / dataset
    if (folder / "source.json").exists():
        raise FileExistsError(f"{folder} already holds this dataset; choose another --out")
    folder.mkdir(parents=True, exist_ok=True)
    header = list(pd.read_csv(path, nrows=0).columns)
    unknown = sorted(set(drop) - set(header))
    if unknown:
        raise ValueError(f"not in the file: {unknown}")
    excluded = [c for c in header if c in {*IDENTIFIERS, "Label", "Attack"}]
    predictors = sorted(set(header) - set(excluded) - set(drop))
    bad: list[dict[str, Any]] = []
    hashes, labels, n = [], [], 0
    writers: dict[str, pq.ParquetWriter] = {}
    try:
        for ch in pd.read_csv(path, chunksize=chunk, low_memory=False):
            x = _numbers(ch[predictors], n, bad)
            side = ch[excluded].astype("string")
            side.insert(0, "row_id", np.arange(n, n + len(ch)))
            for name, frame in (("predictors", x), ("excluded", side)):
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if name not in writers:
                    writers[name] = pq.ParquetWriter(folder / f"{name}.parquet", table.schema)
                writers[name].write_table(table)
            hashes.append(pd.util.hash_pandas_object(x, index=False).to_numpy())
            labels.append(ch["Attack"].astype("string").str.strip().replace(CLASS_MAP))
            n += len(ch)
    finally:
        for w in writers.values():
            w.close()
    label = pd.concat(labels, ignore_index=True)
    kept = (label.notna() & (label != "")).to_numpy()
    names = sorted(label[kept].unique())
    if len({str(c).casefold() for c in names}) != len(names):
        raise ValueError(f"class names differ only in capitals; extend CLASS_MAP: {names}")
    group = pd.factorize(np.concatenate(hashes)[kept])[0].astype(np.int64)
    _check_groups(folder / "predictors.parquet", group, kept)
    rows = pd.DataFrame(
        {
            "row_id": np.arange(n)[kept],
            "group": group,
            "class": pd.Categorical(label[kept], categories=names),
        }
    )
    rows.to_parquet(folder / "rows.parquet", index=False)
    pd.DataFrame(bad, columns=["row_id", "column", "value"]).to_csv(
        folder / "unreadable_values.csv", index=False
    )
    pd.DataFrame({"row_id": np.flatnonzero(~kept)}).to_csv(
        folder / "missing_targets.csv", index=False
    )
    info = info_for(variant)
    code = rows["class"].cat.codes.to_numpy()
    repeat = rows.duplicated(["group", "class"], keep=False).to_numpy()
    clash = _conflicting(group, code)
    report = {
        "dataset": variant.display,
        "source_url": info.source_url,
        "licence": info.license,
        "citation": info.citation,
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "columns_in_file": header,
        "rows_in_file": n,
        "rows_in_catalogue": CATALOGUE_ROWS[dataset],
        "full_release": n == CATALOGUE_ROWS[dataset],
        "predictors": predictors,
        "excluded": excluded,
        "dropped_by_choice": sorted(drop),
        "class_map": {"version": CLASS_MAP_VERSION, "map": CLASS_MAP},
        "class_counts": _counts(code, names),
        "missing_targets": int((~kept).sum()),
        "unreadable_values": len(bad),
        "groups": int(group.max()) + 1,
        "rows_in_exact_duplicates": int(repeat.sum()),
        "rows_removable_as_duplicates": int(rows.duplicated(["group", "class"]).sum()),
        "rows_in_conflicts": int(clash.sum()),
        "rows_in_both": int((repeat & clash).sum()),
        "groups_checked": "every row equals the first row of its group in every predictor",
    }
    write_json(folder / "source.json", report)
    return report


def _counts(code: np.ndarray, names: list[str]) -> dict[str, int]:
    return dict(zip(names, np.bincount(code, minlength=len(names)).tolist(), strict=True))


def _conflicting(group: np.ndarray, code: np.ndarray) -> np.ndarray:
    """Rows whose group holds more than one class."""
    low = np.full(int(group.max()) + 1, np.iinfo(np.int64).max)
    high = np.full(len(low), -1)
    np.minimum.at(low, group, code)
    np.maximum.at(high, group, code)
    mixed: np.ndarray = (low != high)[group]
    return mixed


def _assign(group: np.ndarray, code: np.ndarray, k: int, seed: int) -> np.ndarray:
    """A part (0 train, 1 val, 2 test) for every group. Groups with the same set of classes are
    divided together, so class shares stay close to the whole file. Large groups are drawn one
    by one, with chances equal to the room left in each part; the rest fill up what remains."""
    rng = np.random.default_rng(seed)
    size = np.bincount(group)
    has = np.zeros((len(size), k), dtype=bool)
    has[group, code] = True
    stratum = has @ (1 << np.arange(k, dtype=np.int64))  # the set of classes as one number
    part = np.empty(len(size), dtype=np.int8)
    order = np.argsort(stratum, kind="stable")
    for ids in np.split(order, np.flatnonzero(np.diff(stratum[order])) + 1):
        room = SHARES * size[ids].sum()
        ids = rng.permutation(ids)
        big = size[ids] > 0.001 * size[ids].sum()
        for g in ids[big][np.argsort(-size[ids[big]], kind="stable")]:
            chance = np.where(room >= size[g], room, 0)
            if not chance.any():
                chance = np.maximum(room, 0)
            p = rng.choice(3, p=chance / chance.sum())
            part[g] = p
            room[p] -= size[g]
        small = ids[~big]
        if len(small):
            room = np.maximum(room, 0)
            edges = np.cumsum(room / room.sum())[:2] * size[small].sum()
            part[small] = np.searchsorted(edges, np.cumsum(size[small]) - size[small] / 2)
    # a class with enough groups must be in every part: move one group from the fullest part
    for c in range(k):
        mine = np.flatnonzero(has[:, c])
        for p in (2, 0, 1):
            held = np.bincount(part[mine], minlength=3)
            if held[p] == 0 and held.max() > 1:
                part[rng.choice(mine[part[mine] == held.argmax()])] = p
    return part


def _seed(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


def _draw(code: np.ndarray, want: np.ndarray, seed: int) -> np.ndarray:
    """Keep want[c] rows of class c, drawn without replacement."""
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(code), dtype=bool)
    for c, n in enumerate(want):
        keep[rng.choice(np.flatnonzero(code == c), size=int(n), replace=False)] = True
    return keep


def policies(
    train: pd.DataFrame, k: int, key: str, train_seeds: tuple[int, ...] = TRAIN_SEEDS
) -> tuple[pd.DataFrame, dict[str, int], dict[int, float]]:
    """One column per policy over the same training rows (`row_id` order), the sampling seeds and
    the P7 class weights. P1 and P7 keep every row, so they need no column. P5, P6 and P8 are
    drawn again for each training seed."""
    train = train.sort_values("row_id", ignore_index=True)
    group, code = train["group"].to_numpy(), train["code"].to_numpy()
    clash = _conflicting(group, code)
    repeat = train.duplicated(["group", "code"]).to_numpy()
    out = train[["row_id"]].copy()
    out["P2"] = np.where(repeat, 1, 0).astype("int8")
    out["P3"] = np.where(clash, 2, 0).astype("int8")
    out["P4"] = np.where(clash, 2, np.where(repeat, 1, 0)).astype("int8")
    n = np.bincount(code, minlength=k)
    present = n > 0
    want = {
        "P5": np.where(present, n[present].min(), 0),
        "P6": np.minimum(n, CLASS_CAP),
        "P8": np.bincount(code[~repeat], minlength=k),
    }
    seeds = {}
    for p, w in want.items():
        for s in train_seeds:
            seeds[f"{p}-s{s}"] = _seed(key, p, s)
            keep = _draw(code, w, seeds[f"{p}-s{s}"])
            out[f"{p}-s{s}"] = np.where(keep, 0, 3).astype("int8")
    weights = {c: len(code) / (present.sum() * n[c]) for c in np.flatnonzero(present)}
    return out, seeds, {int(c): float(w) for c, w in weights.items()}


def split(
    dataset: str, out: Path, seed: int, train_seeds: tuple[int, ...] = TRAIN_SEEDS
) -> dict[str, Any]:
    folder = out / dataset
    rows = pd.read_parquet(folder / "rows.parquet")
    names = [str(c) for c in rows["class"].cat.categories]
    k = len(names)
    rows["code"] = rows.pop("class").cat.codes.astype("int64")
    group, code = rows["group"].to_numpy(), rows["code"].to_numpy()
    part = _assign(group, code, k, seed)[group]
    here = folder / f"split{seed}"
    here.mkdir(exist_ok=False)
    pd.DataFrame({"row_id": rows["row_id"], "part": part}).to_parquet(
        here / "partition.parquet", index=False
    )
    table, seeds, weights = policies(
        rows[part == 0], k, f"{dataset}|split{seed}", train_seeds=train_seeds
    )
    table.to_parquet(here / "training.parquet", index=False)

    train_code = code[part == 0]  # rows.parquet is in row_id order, and so is `table`
    kept = {p: _counts(train_code[table[p].to_numpy() == 0], names) for p in table.columns[1:]}
    base = _counts(train_code, names)
    kept = {"P1": base, "P7": base, **kept}
    ids = [np.unique(group[part == i]) for i in range(3)]
    shared = {
        f"{PARTS[a]}-{PARTS[b]}": len(np.intersect1d(ids[a], ids[b], assume_unique=True))
        for a, b in ((0, 1), (0, 2), (1, 2))
    }
    clash = _conflicting(group, code)
    parts: dict[str, Any] = {}
    for i, name in enumerate(PARTS):
        m = part == i
        parts[name] = {
            "rows": int(m.sum()),
            "share": round(float(m.mean()), 4),
            "groups": len(ids[i]),
            "class_counts": _counts(code[m], names),
            "rows_in_conflicts": int(clash[m].sum()),
        }
    absent = {name: [c for c, n in parts[name]["class_counts"].items() if n == 0] for name in PARTS}
    matched = all(kept[f"P8-s{s}"] == kept["P2"] for s in train_seeds)
    if any(shared.values()) or not matched:
        raise RuntimeError(f"split {seed} failed its own checks: {shared}, P8 = P2: {matched}")
    # a look for predictors that give the class away, on training rows only
    picked = np.sort(np.random.default_rng(seed).permutation(np.flatnonzero(part == 0))[:200_000])
    at, path = rows["row_id"].to_numpy()[picked], folder / "predictors.parquet"
    predictors = pq.read_schema(path).names
    sample = pd.DataFrame(
        {c: pq.read_table(path, columns=[c]).column(0).to_numpy()[at] for c in predictors}
    ).assign(Class=code[picked])
    report = {
        "dataset": dataset,
        "partition_seed": seed,
        "parts": parts,
        "shared_groups": shared,
        "classes_absent": absent,
        "exploratory": bool(absent["train"] or absent["test"]),
        "test_ids_sha256": hashlib.sha256(
            rows["row_id"].to_numpy()[part == 2].astype("<i8").tobytes()
        ).hexdigest(),
        "policies": {
            p: {
                "rows": sum(c.values()),
                "class_counts": c,
                "classes_lost": [x for x in names if base[x] and not c[x]],
                "changes_nothing": p not in {"P1", "P7"} and c == base,
            }
            for p, c in sorted(kept.items())
        },
        "p7_class_weights": {names[c]: w for c, w in weights.items()},
        "sampling_seeds": seeds,
        "reasons": REASONS,
        "near_perfect_predictors": shortcut_scan(sample, predictors),
    }
    write_json(here / "ledger.json", report)
    return report


def run(dataset: str, datasets_root: Path, out: Path, drop: tuple[str, ...] = ()) -> dict[str, Any]:
    source = canonicalize(dataset, datasets_root, out, drop)
    ledgers = [split(dataset, out, s) for s in SPLIT_SEEDS]
    return {
        **{k: source[k] for k in ("dataset", "rows_in_file", "full_release", "groups")},
        "splits": {
            str(r["partition_seed"]): {
                "shares": {p: v["share"] for p, v in r["parts"].items()},
                "exploratory": r["exploratory"],
                "rows": {p: v["rows"] for p, v in r["policies"].items()},
            }
            for r in ledgers
        },
    }
