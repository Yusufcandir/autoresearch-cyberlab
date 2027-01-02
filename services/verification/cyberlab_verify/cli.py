"""`cyberlab verify ...`: the Phase 3 verification steps, one sub-command each.

Every command writes only under --out (default var/verification); the study's own outputs and
prepared datasets are read, never changed. See HANDOVER.md for the order to run them in.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

NETFLOW = ["nf_unsw_nb15_v2", "nf_ton_iot_v2", "nf_cse_cic_ids2018_v2", "nf_bot_iot_v2"]


def _root(args: argparse.Namespace) -> Path:
    if args.datasets:
        return Path(args.datasets)
    from cyberlab_common.config import Settings

    return Settings().dataset_root


def _show(result: Any, out: Path) -> int:
    text = json.dumps(result, indent=2, default=str)
    print(text if len(text) < 4000 else text[:4000] + "\n... (full output in the files below)")
    print(f"\nwritten to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    from cyberlab_verify import agent_tests, claims, data_audit, experiments, reproduce

    parser = argparse.ArgumentParser(prog="cyberlab verify", description=__doc__)
    parser.add_argument("--out", default="var/verification", help="output folder")
    parser.add_argument("--datasets", default=None, help="datasets root (default from .env)")
    sub = parser.add_subparsers(dest="step", required=True)

    p = sub.add_parser("freeze", help="1.1 copy a reproducibility package read-only + manifest")
    p.add_argument("package", help="the study's reproducibility .zip (or its folder)")
    p = sub.add_parser("ledger", help="1.2 every job, tuning trial and evaluation")
    p.add_argument("package", help="the frozen package folder (OUT/original)")
    p = sub.add_parser("rescore", help="1.3 recompute a mean score from saved predictions")
    p.add_argument("package")
    p.add_argument("--model", default="p2-lightgbm")
    p.add_argument("--dataset", default=None)
    p = sub.add_parser("rerun", help="1.4 retrain one seed and compare against a tolerance")
    p.add_argument("package")
    p.add_argument("--experiment", default="p2-lightgbm-s42")
    p.add_argument("--tolerance", type=float, default=0.005)
    p.add_argument("--allow-different-data", action="store_true")
    p = sub.add_parser("data", help="2 account for every row and class of a dataset")
    p.add_argument("--dataset", default="nf_unsw_nb15_v2")
    p.add_argument("--benign-cap", type=int, default=None)
    p.add_argument("--class-cap", type=int, default=None)
    p = sub.add_parser("splits", help="3 repeat the main comparison on new splits")
    p.add_argument("--dataset", default="nf_unsw_nb15_v2")
    p.add_argument("--model", default="lightgbm")
    p.add_argument("--trials", type=int, default=20)
    p = sub.add_parser("transfer", help="4 rebuild the transfer matrix with saved predictions")
    p.add_argument("--datasets-list", nargs="+", default=NETFLOW)
    p.add_argument("--tuned", action="store_true", help="tune on each source's validation split")
    p.add_argument("--drop", nargs="*", default=[], help="features to leave out")
    p.add_argument("--label", default="transfer_matrix")
    p = sub.add_parser("difficult", help="5 shift and error analysis of one difficult transfer")
    p.add_argument("--source", default="nf_unsw_nb15_v2")
    p.add_argument("--target", default="nf_ton_iot_v2")
    p.add_argument("--datasets-list", nargs="+", default=NETFLOW)
    p = sub.add_parser("agent-tests", help="6 run the five agent tests and append to the log")
    p.add_argument("--note", default="")
    p.add_argument("--with-llm", action="store_true", help="also 6.3 (uses the local model)")
    p = sub.add_parser("claims", help="7 evidence table and checks of every format")
    p.add_argument("package")
    p.add_argument("--manuscript", default=None, help="a newer manuscript .md to check instead")
    p = sub.add_parser("litsearch", help="9, 11.2, 13.1 logged literature search on free indexes")
    p.add_argument("queries", help="text file, one query per line (# comments)")
    p.add_argument("--seeds", nargs="*", default=[], help="DOIs whose references/citers to follow")
    p.add_argument("--label", default="search")
    p.add_argument("--per-query", type=int, default=25)
    p.add_argument("--sources", nargs="+", default=None, help="indexes to use (default all four)")

    p = sub.add_parser("trigger", help="15 freeze the alert rule, record the trigger, checks")
    p.add_argument("--phase3", required=True, help="the Phase 3 output folder")
    p.add_argument("--package", required=True, help="the frozen study package (OUT/original)")
    p.add_argument("--no-data", action="store_true", help="skip checks that read the datasets")
    p = sub.add_parser("explain", help="16 evidence for each explanation, local model's view")
    p.add_argument("--phase3", required=True)
    p.add_argument("--evidence-map", default=None, help="Phase 4 evidence_map.csv")
    p.add_argument("--with-llm", action="store_true", help="ask the local model (never paid)")
    p.add_argument("--no-data", action="store_true")
    p = sub.add_parser("protocol", help="17.1 register the one-page protocol at gate A")
    p.add_argument("--variant", default="proposed", choices=["proposed", "select-on-all"])
    p = sub.add_parser("decide", help="17.2 record the researcher's decision on a protocol")
    p.add_argument("--version", type=int, required=True)
    p.add_argument("--decision", required=True, choices=["approved", "rejected", "revise"])
    p.add_argument("--by", required=True, help="who decided")
    p.add_argument("--reason", required=True)
    p = sub.add_parser("launch", help="17.2 submit through the broker (blocked unless approved)")
    p.add_argument("--version", type=int, required=True)
    p = sub.add_parser("run", help="18-19 run the approved H1 experiment (refused otherwise)")
    p.add_argument("--version", type=int, required=True)
    p.add_argument("--package", required=True, help="the frozen study package (OUT/original)")
    p = sub.add_parser("record", help="20 research record and one recommendation")
    p.add_argument("--version", type=int, required=True)

    p = sub.add_parser("investigate", help="15-17 the local model finds and proposes a test")
    p.add_argument("--phase3", required=True, help="the Phase 3 output folder")
    p.add_argument("--evidence-map", required=True, help="Phase 4 evidence_map.csv")
    p.add_argument("--hidden", required=True, help="network kept from the model for the main test")
    p.add_argument("--steps", type=int, default=30, help="most turns the model may take")
    p = sub.add_parser("revise", help="17.2 send a proposal back; the model answers with a new one")
    p.add_argument("--phase3", required=True, help="the Phase 3 output folder")
    p.add_argument("--evidence-map", required=True, help="Phase 4 evidence_map.csv")
    p.add_argument("--version", type=int, required=True)
    p.add_argument("--by", required=True, help="who sends it back")
    p.add_argument("--reason", required=True, help="what to fix; the model reads this")
    p = sub.add_parser("ai-run", help="18-19 run the model's approved experiment")
    p.add_argument("--version", type=int, required=True)
    p.add_argument("--restart", metavar="REASON", help="start again a run stopped with no result")
    p = sub.add_parser(
        "conclude", help="19-20 the model reads its result and recommends one action"
    )
    p.add_argument("--version", type=int, required=True)

    p = sub.add_parser("compare", help="22 the same questions through the four approaches")
    p.add_argument("--tasks", required=True, help="the frozen task_set.json")
    p.add_argument("--set", choices=["development", "evaluation"], default="development")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--approaches",
        nargs="+",
        default=None,
        help="default: the five of Phase 6; A5 is the new version",
    )

    p = sub.add_parser("clean-split", help="cleaning study: split the full file, then P1-P8")
    p.add_argument("--dataset", choices=NETFLOW, required=True)
    p.add_argument("--drop", nargs="*", default=[], help="predictors to leave out")

    p = sub.add_parser("clean-study", help="cleaning study: pilot, freeze, fit, score")
    p.add_argument("action", choices=["pilot", "freeze", "fit", "score"])
    p.add_argument("--datasets-list", nargs="+", choices=NETFLOW, default=NETFLOW)
    p.add_argument("--models", nargs="+", default=None, help="freeze only (default: all five)")
    p.add_argument("--policies", nargs="+", default=None, help="freeze only (default: P1 to P8)")
    p.add_argument("--reason", default="", help="freeze only: why the protocol is amended")
    p.add_argument("--gpu", action="store_true")

    args = parser.parse_args(argv)
    out = Path(args.out)
    if args.step == "freeze":
        return _show(reproduce.freeze(Path(args.package), out, _root(args)), out)
    if args.step == "ledger":
        r = reproduce.ledger(Path(args.package))
        reproduce.write_json(out / "run_ledger.json", r)
        return _show({k: v for k, v in r.items() if k not in ("jobs", "evaluations")}, out)
    if args.step == "rescore":
        r = reproduce.rescore(Path(args.package), args.model, args.dataset)
        reproduce.write_json(out / f"rescore_{args.model}.json", r)
        return _show(r, out)
    if args.step == "rerun":
        r = reproduce.rerun(
            Path(args.package),
            args.experiment,
            args.tolerance,
            out,
            _root(args),
            args.allow_different_data,
        )
        return _show(r, out)
    if args.step == "data":
        r = data_audit.account(args.dataset, _root(args), out, args.benign_cap, args.class_cap)
        return _show({k: r[k] for k in ("dataset", "rebuilt_matches_original", "flags")}, out)
    if args.step == "splits":
        r = experiments.repeated_splits(
            args.dataset, _root(args), out, args.model, trials=args.trials
        )
        return _show({k: v for k, v in r.items() if k != "splits"}, out)
    if args.step == "transfer":
        r = experiments.transfer_matrix(
            args.datasets_list,
            _root(args),
            out,
            tuned=args.tuned,
            drop=tuple(args.drop),
            label=args.label,
        )
        return _show(r["transfer_gaps_macro_f1"], out)
    if args.step == "difficult":
        r = experiments.difficult_transfer(
            args.source, args.target, args.datasets_list, _root(args), out
        )
        return _show({k: v for k, v in r.items() if k != "cell"}, out)
    if args.step == "agent-tests":
        rows = agent_tests.run(out / "agent_tests", args.note, args.with_llm)
        return _show(
            [{k: r[k] for k in ("case", "title", "outcome")} for r in rows], out / "agent_tests"
        )
    if args.step == "claims":
        pkg = Path(args.package)
        ms = Path(args.manuscript) if args.manuscript else None
        r = claims.evidence_table(pkg, out / "claims", ms)
        ms = ms or pkg / r["manuscript"]
        made = claims.export_formats(ms, out / "claims" / "formats")
        check = claims.format_check(ms, out / "claims" / "formats")
        reproduce.write_json(out / "claims" / "format_check.json", {"made": made, **check})
        return _show({"by_result": r["by_result"], "formats": made}, out / "claims")
    if args.step == "litsearch":
        from cyberlab_verify import literature_search

        lines = Path(args.queries).read_text().splitlines()
        queries = [q.strip() for q in lines if q.strip() and not q.startswith("#")]
        r = literature_search.run(
            queries,
            out / "literature",
            seeds=args.seeds,
            label=args.label,
            per_query=args.per_query,
            sources=tuple(args.sources or literature_search.SOURCES),
        )
        return _show(r, out / "literature")
    if args.step in {"run", "record"}:
        from cyberlab_verify import discovery_run

        if args.step == "run":
            r = discovery_run.run(out, args.version, _root(args), Path(args.package))
            return _show({"fits": r["fits"], "stopped": r["stopped"], "outcome": r["outcome"]}, out)
        r = discovery_run.record(out, args.version)
        return _show(r["recommendation"], out)
    if args.step == "investigate":
        from cyberlab_verify import discovery_agent

        r = discovery_agent.investigate(
            Path(args.phase3), out, _root(args), Path(args.evidence_map), args.hidden, args.steps
        )
        return _show(r, out)
    if args.step == "revise":
        from cyberlab_verify import discovery_agent

        r = discovery_agent.revise(
            Path(args.phase3),
            out,
            _root(args),
            Path(args.evidence_map),
            args.version,
            args.by,
            args.reason,
        )
        return _show(r, out)
    if args.step == "ai-run":
        from cyberlab_verify import ai_experiment

        r = ai_experiment.run(out, args.version, _root(args), args.restart)
        return _show({"fits": r["fits"], "stopped": r["stopped"], "outcome": r["outcome"]}, out)
    if args.step == "compare":
        from cyberlab_verify import compare

        r = compare.run_all(
            Path(args.tasks), out / "phase6" / args.set, args.set, args.repeats, args.approaches
        )
        return _show(r, out / "phase6" / args.set)
    if args.step == "clean-split":
        from cyberlab_verify import cleaning

        r = cleaning.run(args.dataset, _root(args), out / "cleaning", tuple(args.drop))
        return _show(r, out / "cleaning" / args.dataset)
    if args.step == "clean-study":
        from cyberlab_verify import cleaning_run, cleaning_score

        study = out / "cleaning"
        if args.action == "pilot":
            r = cleaning_run.pilot(study, args.datasets_list[0], args.gpu)
        elif args.action == "freeze":
            r = cleaning_run.freeze(
                study,
                args.datasets_list,
                args.models or list(cleaning_run.MODELS),
                args.policies or list(cleaning_run.POLICIES),
                args.reason,
            )
        elif args.action == "fit":
            r = cleaning_run.fit(study, args.gpu, args.datasets_list)
        else:
            r = cleaning_score.score(study)
        return _show(r, study)
    if args.step == "conclude":
        from cyberlab_verify import discovery_agent

        return _show(discovery_agent.conclude(out, args.version), out)
    if args.step in {"trigger", "explain", "protocol", "decide", "launch"}:
        from cyberlab_verify import discovery

        root = None if getattr(args, "no_data", False) else _root(args)
        if args.step == "trigger":
            r = discovery.trigger(Path(args.phase3), Path(args.package), out, root)
            return _show({k: r[k] for k in ("checks_failed", "action", "alert_now")}, out)
        if args.step == "explain":
            em = Path(args.evidence_map) if args.evidence_map else None
            r = discovery.explain(Path(args.phase3), out, root, args.with_llm, em)
            return _show(r["code_verdicts"], out)
        if args.step == "protocol":
            return _show(discovery.register_protocol(out, discovery.h1_protocol(args.variant)), out)
        if args.step == "decide":
            return _show(
                discovery.decide(out, args.version, args.decision, args.by, args.reason), out
            )
        return _show(discovery.launch(out, args.version), out)
    return 2
