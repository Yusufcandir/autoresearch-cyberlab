# Handover: running CyberLab and checking a finished study

This guide is for a researcher who did not build CyberLab. It covers a clean install, one small
study, the Phase 3 checks of a finished study, where to find the evidence for a claim, the
commands of Phases 4 to 6, and what still needs a person.
Nothing here needs a paid model.

## 1. What you need

- Linux or macOS, Python 3.12 and [uv](https://docs.astral.sh/uv/). A GPU is optional (only the
  neural models use one).
- This repository at a known commit. Record it with `git rev-parse HEAD`; every verification
  run writes it into its manifest.
- Dependencies are pinned in `uv.lock`. Install them exactly with `uv sync --locked`; do not
  `pip install` on top.
- A configuration file made from `infra/env.example`. It contains no secrets; you add your own.

## 2. Clean install and one small study (about 15 minutes, offline)

```bash
git clone https://github.com/Yusufcandir/autoresearch-cyberlab && cd autoresearch-cyberlab
uv sync --locked
cp infra/env.example .env        # set SECRET_KEY; keep LLM_PROVIDER=fake for this test
uv run cyberlab init-db
uv run cyberlab create-user me --role admin
uv run cyberlab dataset fixture --name nf_unsw_nb15_v2   # SYNTHETIC rows, for trying it out
uv run cyberlab dataset prepare --name nf_unsw_nb15_v2
uv run cyberlab serve            # http://127.0.0.1:8100
uv run cyberlab worker           # in a second terminal
```

In the dashboard: New study, pick NF-UNSW-NB15-v2 and keep "No, local model only". The offline
protocol compares random forest and LightGBM over five seeds (10 experiments). Approve it when
asked (nothing trains before that), wait for the experiments, then open the draft. The
Verification tab lists every check and where each number came from. The reproducibility package
is under Downloads. The rows are synthetic, so the scores mean nothing.

`bash scripts/check.sh` runs the same lint, type and test checks as CI.

## 3. Data access

The NetFlow-v2 datasets are published by the University of Queensland:
<https://staff.itee.uq.edu.au/marius/NIDS_datasets/>. Download the CSV files yourself (the
licence asks for registration), put them in `<DATA_DIR>/datasets/<dataset>/raw/`, then run
`uv run cyberlab dataset prepare --name <dataset>` once per dataset. Keys: `nf_unsw_nb15_v2`,
`nf_ton_iot_v2`, `nf_cse_cic_ids2018_v2`, `nf_bot_iot_v2`. The study in this repository used
at most 50,000 rows per class (`--benign-cap 50000 --class-cap 50000`).

Preparation is a one-time step. Do **not** prepare a dataset again before checking a finished
study: the checks compare against the prepared file the study used (by SHA-256), and every
check that rebuilds data writes its own copy under `--out`.

## 4. Which steps use a language model, and what happens without one

| Step | Uses the model for | Without the model |
|---|---|---|
| Orchestrator, literature, gaps, methodology | plan, search queries, evidence matrix, proposed gaps, protocol draft | the local model (Ollama) takes over; with `LLM_PROVIDER=fake` fixed offline text is used |
| Dataset, experiments, statistics numbers, figures, tables | nothing | not affected |
| Coding | parameter suggestions inside fixed ranges | default parameters |
| Writing and reviewer | prose with evidence placeholders; review comments | the local model writes; numbers are always inserted from stored results |

Claude is used only when `LLM_PROVIDER=claude`. If Claude is unavailable or the study's dollar
limit is reached, calls go to the local model, unless the study was set to "Claude only", in
which case the step stops with a clear message and can be resumed later without paying again
for answers already received. Private studies never leave the machine. All Phase 3 checks
below are deterministic except agent test 6.3, which uses the local model.

## 5. Agents and workflow steps

There are ten agents (`services/orchestrator/cyberlab_orchestrator/agents/`), one per research
step: orchestrator, literature, research gap, methodology, dataset, coding, experiment,
statistics, writing and reviewer. The workflow graph
(`services/orchestrator/cyberlab_orchestrator/graph.py`) runs these ten steps and adds nodes
that are not agents: the two PI approval gates (protocol and release), `wait_jobs` and
`check_runs` (waiting for and checking the experiment jobs), `ready` (where the literature and
dataset branches meet) and `revise`. `revise_protocol` runs the methodology agent again after
the PI rejects a protocol; it is the same agent, not an eleventh.

## 6. Checking a finished study (Phase 3)

All commands read the study's outputs and write only under `--out` (default
`var/verification`). Run them in this order.

```bash
OUT=var/verification/<study>
PKG=$OUT/original

# Step 1: freeze, account for runs, rescore, rerun one seed
uv run cyberlab verify --out $OUT freeze <study>-reproducibility.zip
uv run cyberlab verify --out $OUT ledger $PKG
uv run cyberlab verify --out $OUT rescore $PKG --model p2-lightgbm
uv run cyberlab verify --out $OUT rerun $PKG --experiment p2-lightgbm-s42 --tolerance 0.005

# Step 2: every row and class of each dataset
uv run cyberlab verify --out $OUT data --dataset nf_unsw_nb15_v2      # repeat per dataset

# Step 3: three new splits (seeds 101-103), settings tuned on each split's validation rows
uv run cyberlab verify --out $OUT splits --dataset nf_unsw_nb15_v2 --model lightgbm

# Step 4: transfer matrix with saved predictions and source-chosen thresholds
uv run cyberlab verify --out $OUT transfer
uv run cyberlab verify --out $OUT transfer --tuned --label transfer_matrix_tuned

# Step 5: one difficult transfer (exploratory)
uv run cyberlab verify --out $OUT difficult --source nf_unsw_nb15_v2 --target nf_ton_iot_v2

# Step 6: agent tests (6.3 needs the local model)
uv run cyberlab verify --out $OUT agent-tests --with-llm --note "server run"

# Step 7: evidence table, all formats from one manuscript file, format checks
uv run cyberlab verify --out $OUT claims $PKG
```

### Expected outputs (study of 1 Dec 2026, "Feature Reliance and Cross-Dataset Generalization")

| Check | Expected |
|---|---|
| `ledger` | 240 runs: 100 benchmark, 40 TTL-ablation and 100 transfer final fits; 28 tuning searches of 20 trials (560 trial fits); 540 evaluations |
| `rescore` | LightGBM on NF-UNSW-NB15-v2, seeds 42 to 46: 0.772792, 0.772008, 0.769943, 0.777321, 0.772172; mean 0.772847, shown as 0.7728 |
| `rerun` | `rerun_report.json` says whether seed 42 is within the tolerance written in `preregistration.json` before training |
| `data` | `data_accounting_<dataset>.md`: rows and class shares after each cleaning stage; "Rebuilt data identical: True" |
| `transfer` | `transfer_matrix.md` and one predictions CSV per cell under `predictions/`. Values differ from the paper's 0.9223 / 0.4443 because thresholds are now chosen on the source validation split instead of argmax |
| `claims` | `claims/evidence_table.md`: one row per claim with its source; the TTL comparison shows two intervals (-0.0019 to 0.0373 and -0.0004 to 0.0371) and an interval that includes zero |

### Locating the evidence for one claim

Open `claims/evidence_table.md`, find the claim (for example the abstract's
"LightGBM reached a macro-F1 of 0.7728"), and read its Source column, for example
`analysis.json.models.lightgbm.aggregate.macro_f1.mean`. That value is recomputed from the
saved predictions by `rescore`, so the chain is: claim, analysis value, per-seed predictions in
`runs/p2-lightgbm-s<seed>/predictions.csv`.

## 7. Split records

`freeze` writes the row indices of the training, validation and test rows of each dataset to
`split_indices/<dataset>.csv.gz`; `splits` writes the new splits to `split_records/`. With the
prepared data and these files a split can be rebuilt exactly.

## 8. Searching, proposing and comparing (Phases 4 to 6)

These commands use the free local model (Ollama) and free paper indexes. Give each run its own
`--out` folder: logs are added to, never overwritten. `cyberlab verify <command> --help` lists
all options.

```bash
# Phase 4: logged literature search (one query per line in the text file)
uv run cyberlab verify --out $OUT litsearch queries.txt --label step9

# Phase 5: the local model picks a surprise and proposes one experiment
uv run cyberlab verify --out $AI investigate --phase3 $OUT \
  --evidence-map evidence_map.csv --hidden nf-cse-cic-ids2018-v2
# a person decides: approved, rejected or revise
uv run cyberlab verify --out $AI decide --version 1 --decision approved --by "name" --reason "why"
uv run cyberlab verify --out $AI ai-run --version 1       # refused unless approved
uv run cyberlab verify --out $AI conclude --version 1

# Phase 6: the same questions through every approach
LLM_PROVIDER=ollama uv run cyberlab verify --out $CMP compare \
  --tasks task_set.json --set evaluation --repeats 3
```

- `compare --approaches A5` runs the new version of the full workflow. Its checks run before the
  answer is written, and code changes the decision when a cited paper contradicts the question, a
  paper already answers it, or too few close papers were found. Its quality is not measured yet.
- The Phase 6 results were made at commit 70ebbb3. Use that commit to repeat them.
- `OLLAMA_REVIEW_MODEL` in `.env` lets a second local model review experiment proposals.
- `evidence_map.csv` is the Phase 4 reading table. `--hidden` names a network the model never sees.
- `revise` sends a proposal back with a reason, and the model answers with a new version.
- `trigger`, `explain`, `protocol`, `launch`, `run` and `record` are the older, rule-based form of
  the Phase 5 loop. They are kept so that the first experiment can be repeated.
- `research_log.jsonl` and `discovery.db` hold every step and decision of Phase 5. Each `compare`
  answer has `record.json`, `steps.json` and `run.json`.
- A free OpenAlex key (`OPENALEX_API_KEY` in `.env`) avoids search limits.
- On a shared server, limit the threads (`CYBERLAB_N_JOBS=16 OMP_NUM_THREADS=16`) and start long
  runs inside `tmux`.
- `clean-split --dataset KEY` prepares the data for the cleaning study. It reads the full file
  without sampling, gives whole groups of identical rows to one part (70/10/20, five seeds), then
  applies the cleaning policies P1 to P8 to the training rows only. Nothing in the normal
  preparation (`cyberlab dataset prepare`) changes.
- `clean-study pilot`, `freeze`, `fit` and `score` run the cleaning study on those splits, in that
  order. `freeze` writes `protocol.json`; `fit` stops if the code's settings no longer match it.
  Running `fit` again continues where it stopped. `score` works from the saved predictions only.

## 9. What still needs a person

- Whether earlier work already answers a question. The search can miss key papers, so an
  "open, worth testing" answer needs a check by hand.
- Whether the experiment tests its own hypothesis. The reviewing model has accepted proposals
  that did not.
- Whether a cited paper supports the sentence it is attached to. A citation marked as
  contradicted does not change the system's decision by itself.
- What a negative or very high score means.
- Whether the evidence is enough to answer at all. Do not rely on the system to abstain.
- Every approval and release.

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `rerun` refuses: data differs | the dataset was prepared again after the study. Use the original prepared files, or pass `--allow-different-data` and report it |
| `freeze` refuses: already exists | the frozen copy is never overwritten; choose a new `--out` |
| agent test 6.3 skipped | run with `--with-llm` on a machine where Ollama answers (`cyberlab llm-check`) |
| PDF not made by `claims` | no headless Chromium; open `*-print.html` in a browser and use Print, Save as PDF |
| a job stays "blocked" with APPROVAL_MISSING | the protocol was not approved; approve it in the dashboard and the job is queued again |
| `uv sync --locked` fails | the lock file and `pyproject.toml` disagree; use the commit recorded in the manifest |
