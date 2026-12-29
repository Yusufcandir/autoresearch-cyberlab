"""Step 2: account for the data used in each experiment.

The dataset is prepared again, with the original caps and seed, into a scratch folder (the
original prepared data is never touched). The result is checked against the original prepared
data, then reported stage by stage in the order the code runs them: rows in the file, seeded
sampling while reading, invalid values, exact duplicates, conflicting labels, the class caps and
the final split, with class proportions at every stage. It flags classes that a stage removes
disproportionately and classes that disappear, and checks for identical feature vectors across
the splits (with all features and after feature removal) and for hosts and connections that
appear in more than one split.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from cyberlab_verify.reproduce import write_json

TTL = ("MIN_TTL", "MAX_TTL")
# identifiers: they name a host, a port or a transaction, not the behaviour of the traffic
IDENTIFIER_FEATURES = ("DNS_QUERY_ID",)
HOST_COLUMNS = ("meta:IPV4_SRC_ADDR", "meta:IPV4_DST_ADDR")
CONNECTION_COLUMNS = (
    "meta:IPV4_SRC_ADDR",
    "meta:L4_SRC_PORT",
    "meta:IPV4_DST_ADDR",
    "meta:L4_DST_PORT",
    "PROTOCOL",
)
SPLIT_PAIRS = (("train", "test"), ("train", "val"), ("val", "test"))


def content_digest(df: pd.DataFrame, features: list[str]) -> str:
    """Order-independent digest of the rows that matter to training (features, label, split)."""
    cols = [*features, "Class", "split"]
    h = pd.util.hash_pandas_object(df[cols], index=False)
    return f"{int(h.sort_values().sum()) & ((1 << 64) - 1):016x}-{len(df)}"


def _proportions(counts: dict[str, int]) -> dict[str, float]:
    total = sum(counts.values()) or 1
    return {k: round(v / total, 6) for k, v in sorted(counts.items())}


def stage_table(audit: dict[str, Any], in_file: dict[str, int] | None) -> list[dict[str, Any]]:
    rows = []
    if in_file:
        rows.append(
            {
                "stage": "rows in the source file",
                "rows": sum(in_file.values()),
                "removed": 0,
                "classes": dict(sorted(in_file.items())),
                "proportions": _proportions(in_file),
            }
        )
    for st in audit["stages"]:
        rows.append(
            {
                "stage": st["stage"],
                "rows": st["remaining_rows"],
                "removed": st["removed_rows"],
                "reason": st.get("reason"),
                "removed_per_class": st.get("removed_per_class", {}),
                "classes": st.get("classes_after", {}),
                "proportions": _proportions(st.get("classes_after", {})),
            }
        )
    return rows


def disproportion_flags(stages: list[dict[str, Any]], ratio: float = 2.0) -> list[str]:
    """A stage removes a class disproportionately when the share of that class it removes is
    more than `ratio` times the share of all rows it removes (and at least 5 percent)."""
    flags = []
    for prev, st in zip(stages, stages[1:], strict=False):
        total_in = prev["rows"] or 1
        overall = st["removed"] / total_in
        for c, n_in in prev["classes"].items():
            removed = n_in - st["classes"].get(c, 0)
            if n_in == 0 or removed <= 0:
                continue
            share = removed / n_in
            if share >= 0.05 and share > ratio * overall:
                flags.append(
                    f"{st['stage']}: removed {removed:,} of {n_in:,} {c} rows ({share:.1%}) "
                    f"against {overall:.1%} of all rows"
                )
            if c not in st["classes"]:
                flags.append(f"{st['stage']}: every {c} row was removed (class excluded)")
    return flags


def overlap(df: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
    """Rows of the later split whose values in `cols` also occur in the earlier split."""
    h = pd.util.hash_pandas_object(df[cols], index=False)
    out = {}
    for a, b in SPLIT_PAIRS:
        ha = set(h[df["split"] == a])
        mb = (df["split"] == b).to_numpy()
        hit = h[mb].isin(ha).to_numpy()
        out[f"{b}_in_{a}"] = {
            "rows": int(hit.sum()),
            "of": int(mb.sum()),
            "share": round(float(hit.mean()) if mb.any() else 0.0, 6),
        }
    return out


def feature_overlap(
    df: pd.DataFrame, features: list[str], sets: dict[str, list[str]]
) -> dict[str, Any]:
    res = {}
    for name, drop in sets.items():
        cols = [c for c in features if c not in drop]
        res[name] = {"features": len(cols), "removed": sorted(set(features) - set(cols))}
        res[name].update(overlap(df, cols))
    return res


def host_overlap(df: pd.DataFrame) -> dict[str, Any]:
    present = [c for c in (*HOST_COLUMNS, *CONNECTION_COLUMNS) if c in df.columns]
    if not set(HOST_COLUMNS) <= set(present):
        return {
            "evaluated": False,
            "could_not_rule_out": [
                "shared hosts or connections across splits: the prepared data has no host "
                "identifiers (prepare the dataset again with the current code to keep them)"
            ],
        }
    res: dict[str, Any] = {"evaluated": True}
    res["host_pairs"] = overlap(df, list(HOST_COLUMNS))
    if set(CONNECTION_COLUMNS) <= set(present):
        res["connections_5_tuple"] = overlap(df, list(CONNECTION_COLUMNS))
    hosts = {
        s: set(df.loc[df["split"] == s, HOST_COLUMNS[0]])
        | set(df.loc[df["split"] == s, HOST_COLUMNS[1]])
        for s in ("train", "val", "test")
    }
    res["distinct_hosts"] = {s: len(v) for s, v in hosts.items()}
    res["hosts_in_train_and_test"] = len(hosts["train"] & hosts["test"])
    res["could_not_rule_out"] = [
        "flows of one session split across train and test: NetFlow-v2 rows carry no start "
        "time, so flows cannot be grouped into sessions in time; the 5-tuple is the closest "
        "available proxy",
        "the same physical host behind different addresses (NAT, DHCP)",
    ]
    return res


def account(
    dataset: str,
    datasets_root: Path,
    out: Path,
    benign_cap: int | None = None,
    class_cap: int | None = None,
) -> dict[str, Any]:
    from cyberlab_data import get_adapter, prepared_dir_for
    from cyberlab_schemas import SplitSpec

    adapter = get_adapter(dataset)
    if adapter.load is None:
        raise ValueError(f"{adapter.display}: data accounting supports the NetFlow-v2 datasets")
    root = adapter.root(datasets_root)
    original = prepared_dir_for(root, SplitSpec())
    onotes = (
        json.loads((original / "preprocessing_notes.json").read_text())
        if (original / "preprocessing_notes.json").exists()
        else {}
    )
    split = SplitSpec.model_validate(onotes.get("split") or {})
    benign_cap = benign_cap if benign_cap is not None else onotes.get("benign_cap")
    class_cap = class_cap if class_cap is not None else onotes.get("class_cap")
    scratch = out / "prepared" / adapter.key
    prepared = adapter.prepare(root, split, benign_cap=benign_cap, class_cap=class_cap, out=scratch)
    audit = json.loads((scratch / "data_preprocessing_audit.json").read_text())
    notes = json.loads((scratch / "preprocessing_notes.json").read_text())
    features = list(prepared.manifest.features)
    df = pd.read_parquet(scratch / "clean.parquet")

    same: dict[str, Any] = {"original_found": (original / "clean.parquet").exists()}
    if same["original_found"]:
        odf = pd.read_parquet(original / "clean.parquet")
        omanifest = json.loads((original / "manifest.json").read_text())
        ofeat = list(omanifest["features"])
        same["same_features"] = ofeat == features
        same["original_digest"] = (
            content_digest(odf, ofeat) if set(ofeat) <= set(odf.columns) else None
        )
        same["rebuilt_digest"] = content_digest(df, features)
        same["identical"] = (
            same["same_features"] and same["original_digest"] == same["rebuilt_digest"]
        )
        same["original_clean_parquet_sha256"] = onotes.get("clean_parquet_sha256")

    in_file = notes.get("class_counts_in_file") or {}
    canon = {("BENIGN" if k.lower() == "benign" else k): v for k, v in in_file.items()}
    stages = stage_table(audit, canon)
    final_split = {
        s: {str(k): int(v) for k, v in df.loc[df["split"] == s, "Class"].value_counts().items()}
        for s in ("train", "val", "test")
    }
    stages.append(
        {
            "stage": "final split",
            "rows": len(df),
            "removed": 0,
            "classes": {str(k): int(v) for k, v in df["Class"].value_counts().items()},
            "proportions": _proportions(
                {str(k): int(v) for k, v in df["Class"].value_counts().items()}
            ),
            "per_split": final_split,
        }
    )
    excluded = sorted(set(canon) - set(stages[-1]["classes"]))
    flags = disproportion_flags([s for s in stages if s["stage"] != "final split"])
    test_missing = sorted(set(stages[-1]["classes"]) - set(final_split["test"]))
    if test_missing:
        flags.append(f"classes with no test rows: {test_missing}")
    sets = {
        "all features": [],
        "without TTL": list(TTL),
        "without identifiers": list(IDENTIFIER_FEATURES),
        "without TTL and identifiers": [*TTL, *IDENTIFIER_FEATURES],
    }
    report = {
        "dataset": adapter.display,
        "source_files": prepared.manifest.files,
        "rows_in_file": notes.get("rows_in_file"),
        "caps": {"benign_cap": benign_cap, "class_cap": class_cap},
        "split": split.model_dump(),
        "processing_order": [s["stage"] for s in stages],
        "rebuilt_matches_original": same,
        "audit_consistent": audit.get("consistent"),
        "stages": stages,
        "retained_share_per_class": {
            c: round(stages[-1]["classes"].get(c, 0) / n, 6) for c, n in sorted(canon.items()) if n
        },
        "excluded_classes": excluded,
        "flags": flags,
        "identical_feature_vectors_across_splits": feature_overlap(df, features, sets),
        "hosts_and_connections": host_overlap(df),
    }
    write_json(out / f"data_accounting_{adapter.key}.json", report)
    (out / f"data_accounting_{adapter.key}.md").write_text(to_markdown(report))
    return report


def to_markdown(r: dict[str, Any]) -> str:
    classes = sorted({c for s in r["stages"] for c in s["classes"]})
    lines = [
        f"# Data accounting: {r['dataset']}",
        "",
        f"Source: {', '.join(f'{k} (SHA-256 {v[:12]})' for k, v in r['source_files'].items())}; "
        f"caps {r['caps']}; split {r['split']['strategy']} seed {r['split']['seed']}.",
        f"Rebuilt data identical to the data the study used: "
        f"{r['rebuilt_matches_original'].get('identical', 'original not found')}.",
        "",
        "| Stage | Rows | Removed | " + " | ".join(classes) + " |",
        "|---|---:|---:|" + "---:|" * len(classes),
    ]
    for s in r["stages"]:
        cells = [
            f"{s['classes'].get(c, 0):,} ({100 * s['proportions'].get(c, 0):.2f}%)" for c in classes
        ]
        lines.append(
            f"| {s['stage']} | {s['rows']:,} | {s['removed']:,} | " + " | ".join(cells) + " |"
        )
    lines += ["", "## Flags", ""] + [f"- {f}" for f in r["flags"] or ["none"]]
    lines += ["", f"Classes excluded: {r['excluded_classes'] or 'none'}", ""]
    lines += ["## Identical feature vectors across splits", ""]
    lines += [
        "| Feature set | Features | test in train | val in train | test in val |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, o in r["identical_feature_vectors_across_splits"].items():
        lines.append(
            f"| {name} | {o['features']} | {o['test_in_train']['rows']:,} | "
            f"{o['val_in_train']['rows']:,} | {o['test_in_val']['rows']:,} |"
        )
    h = r["hosts_and_connections"]
    lines += ["", "## Hosts and connections", ""]
    if h.get("evaluated"):
        lines.append(
            f"Host pairs of test rows seen in train: {h['host_pairs']['test_in_train']['rows']:,} "
            f"of {h['host_pairs']['test_in_train']['of']:,}; hosts in both train and test: "
            f"{h['hosts_in_train_and_test']}."
        )
        if "connections_5_tuple" in h:
            c = h["connections_5_tuple"]["test_in_train"]
            lines.append(f"Test rows whose 5-tuple occurs in train: {c['rows']:,} of {c['of']:,}.")
    lines += ["", "Could not be ruled out:"] + [f"- {x}" for x in h["could_not_rule_out"]]
    return "\n".join(lines) + "\n"
