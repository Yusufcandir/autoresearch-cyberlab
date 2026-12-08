# AutoResearch-CyberLab

A multi-agent research platform for **AI-for-cybersecurity** studies. A researcher writes a
research goal; ten AI agents plan the study, review the literature, propose a protocol, check
the dataset, run experiments on the lab GPU, analyse the results and draft a paper with
figures. The PI stays in charge: nothing runs on the GPU before the PI approves the protocol,
and nothing is released without the PI.

**Datasets** (chosen per study): CIC-IDS2017, UNSW-NB15, CTU-13 (real botnet traffic), the
NetFlow-v2 family (NF-UNSW-NB15-v2, NF-CSE-CIC-IDS2018-v2, NF-ToN-IoT-v2, NF-BoT-IoT-v2, with
cross-dataset testing) and PhiUSIIL phishing URLs (text modality).
**Models:** logistic regression, random forest, XGBoost, LightGBM, MLP; deep PyTorch models
(ResNet-MLP, FT-Transformer, TabNet, 1D-CNN); TF-IDF text models. Optional Optuna tuning on the
validation split only, with equal budgets per model.
**LLMs:** Claude (Anthropic API; Haiku, Sonnet or Opus, switched on the dashboard) or Gemini,
with a local **Ollama** model as fallback, which is also the only model a private study may use.
Each study has its own writing settings: whether a cloud model may be used, a dollar limit, and a
**Claude-only** mode that pauses the study instead of handing the writing to the local model.

## Status (8 Dec 2026)

- Running on the lab's GPU server (RTX 6000 Ada): PostgreSQL 16 in Docker, dashboard and
  worker as systemd user services, Ollama local model.
- First complete journal-style study done end to end: five models plus two ablation variants,
  tuned with 20 trials each, on four NetFlow-v2 datasets (240 runs, 5 seeds), with explainability,
  ablation, cross-dataset generalization and efficiency results. About 2 hours of compute and
  about US$1.35 of Claude Sonnet for the whole study.
- All automated tests pass (`bash scripts/check.sh`); 21 of the 22 acceptance tests are done.
  AT-13 needs an isolated VM, which the pilot scope excludes.

## Core rules (enforced in code, not in prompts)

- **No invented numbers.** Every number in a manuscript (results, tables, statistics, method
  facts, figures) is rendered from stored, hashed per-row predictions; the writer can only use
  placeholders, and a typed number is rejected. The writer plans a story from an evidence brief,
  a referee pass criticises the draft and it is revised; sentences that compare models without a
  test, contradict a hypothesis result or guess at untested mechanisms are removed, and wording
  repeated from earlier papers is rewritten.
- **No invented references.** Every reference must resolve to a real DOI with a matching title
  (Crossref/OpenAlex); off-topic search results are dropped.
- **The PI decides.** Approvals are bound to the exact protocol hash. Model settings are
  reviewed defaults or tuned on the validation split only; the test split is used once. Release
  needs the PI and a science, ethics and security checklist.
- **Leakage-safe data.** Duplicates and conflicting labels are removed before splitting; each
  split (stratified, by capture day, official partition) gets its own audited copy, and a test
  row may never appear in training.
- **Safe execution.** One GPU job at a time with time and budget caps; only reviewed model
  templates run. Untrusted (T3) code is always blocked; reviewed fixtures run only in a
  locked-down Docker runner (no network, read-only, non-root).
- Every agent tool call passes a deterministic security policy and is audited.

## The ten agents

| # | Agent | What it does |
|---|---|---|
| 1 | Chief Research Orchestrator | plan, search queries, risks |
| 2 | Literature Review | OpenAlex search, relevance filter, DOI verification, evidence matrix |
| 3 | Research Gap and Novelty | proposed gaps with honest caveats |
| 4 | Methodology Design | protocol; the researcher's own hypotheses, primary metric and split are taken from the goal |
| 5 | Dataset | cleaning, de-duplication, hashes, leakage-safe split (per dataset adapter) |
| 6 | Coding | compiles the approved protocol into reviewed experiment templates |
| 7 | Experiment Execution | submits jobs to the broker (GPU lock, caps, crash recovery) |
| 8 | Statistical Analysis | metrics from predictions, seed-averaged bootstrap CIs, paired permutation tests, Holm correction, Friedman/Nemenyi ranking, permutation importance and SHAP, ablation and transfer analysis |
| 9 | Scientific Writing | framing text from an outline, a critic-and-revise round; Methodology, Results and findings are generated from evidence; figures; BibTeX |
| 10 | Scientific Reviewer | deterministic claim and consistency checks, citation support checks, evidence lock before release |

Workflow (LangGraph, checkpointed per study): orchestrator, literature, gaps, methodology,
dataset, **PI gate A (protocol)**, coding, experiments, statistics, writing, reviewer,
**PI gate D (release)**. **Redraft** rewrites a paper and recomputes the statistics from the
stored predictions without re-running experiments.

## What a study can include

Set in the research goal; the methodology agent turns it into the protocol the PI approves.

| Analysis | How to ask for it in the goal |
|---|---|
| Multi-dataset benchmark (Friedman/Nemenyi ranking, hypotheses repeated per dataset) | name several datasets of the same kind |
| Tuning (Optuna on the validation split, equal budget per model) | "Tune each model's settings on the validation split with 20 trials" |
| Ablation (model retrained without features, tested against the full model) | "ablation", with the features to remove |
| Cross-dataset generalization (train on each dataset, test on the others) | "generalization", "transfer" or "cross-dataset" |
| Explainability (permutation importance for every model, TreeSHAP for XGBoost/LightGBM) | always computed |
| Efficiency (training time, inference latency per 1,000 rows) | always measured |

Every ablation model gets its own hypothesis against its full model automatically.

## What a paper contains

Abstract, Introduction (contributions match what the study ran), Related Work (organised by
theme from verified papers), Methodology (generated from the recorded preprocessing, tuning and
settings), Results (means ± sd over seeds, 95% bootstrap CIs, PR-AUC, FPR, detection rate,
per-class table, hypothesis table with Holm-adjusted p, efficiency, ablation, benchmark and
transfer tables), figures (CI plot, per-class recall heatmap, permutation importance, SHAP,
benchmark score map, critical difference diagram, generalization, confusion matrix), Discussion,
Limitations (small classes, validation warnings), Conclusion, Evidence hashes, an AI-use
disclosure and verified References.

**Layout:** IEEE-style two-column journal layout in every format, with figures and tables placed
after the paragraph that cites them, numbered captions and citations numbered by first use.
**Exports:** Markdown, LaTeX zip (IEEEtran, with figures and BibTeX), Word, print view for PDF,
and a **reproducibility package** (protocol, analysis, validation reports, decision log,
citation and critique logs, every run's predictions and the trained models). Protocol and draft
versions can be compared side by side.

## Paid-model safety

- A dollar limit per study; the worst-case cost of each Claude call is checked before it is sent.
- Answers already paid for are cached, so a resumed or retried step does not pay again
  (Rewrite draft and Restart start fresh).
- Pause and Stop close a Claude answer while it streams; embedded figures are stripped from
  prompts, and oversized prompts are refused before sending.
- Extraction and checking tasks run at low effort, each writing call gets paper abstracts only
  where its sections discuss papers, and a paid model gets one writing pass.

## Layout

| Path | Contents |
|---|---|
| `services/orchestrator` | the 10 agents, LangGraph workflow, `Lab` facade |
| `services/api` | REST API (`/api/v1/...`) and the PI dashboard |
| `services/llm_gateway` | Claude, Gemini, Ollama and offline providers; dollar limits, answer cache, fallback, privacy routing |
| `services/literature` | OpenAlex search, Crossref verification, BibTeX |
| `services/data_registry` | dataset registry and adapters (CIC-IDS2017, UNSW-NB15, CTU-13, NetFlow-v2, phishing URLs), shared cleaning and split gate |
| `services/protocol_compiler`, `services/execution_broker` | research-intent parsing, approved protocol to jobs; broker and runner |
| `services/scientific_qa` | metrics, bootstrap CIs, permutation tests, Holm, benchmark ranking, scientific validator |
| `services/evidence_service`, `services/manuscript_builder` | hashed artifacts; evidence-locked text, consistency checks, journal layout, figures, LaTeX and Word |
| `plugins/` | model templates (tabular) and capability plugins: text, audio, graph policy, code artifact |
| `packages/` | schemas, auth, roles and security policy, config, CLI, health check, migration, restore |
| `infra/` | Docker Compose (PostgreSQL), systemd units, env example |

Internal documentation (server runbook, step-by-step guide, requirements status, governance
and threat model) is kept in `docs/` locally and is not published.

## Quick start (any machine, offline)

```bash
uv sync --locked
cp infra/env.example .env          # set SECRET_KEY; LLM_PROVIDER=fake works offline
uv run cyberlab init-db
uv run cyberlab create-user admin --role admin
uv run cyberlab dataset fixture    # tiny synthetic sample, for trying it out only
uv run cyberlab serve              # http://127.0.0.1:8100
uv run cyberlab worker             # second terminal: runs the experiments
bash scripts/check.sh              # lint, types, tests
```

## Useful commands

| Command | Purpose |
|---|---|
| `cyberlab dataset prepare --name <dataset>` | clean and verify a dataset once after placing its files (cicids2017, unsw-nb15, ctu13, nf-unsw-nb15-v2, nf-cse-cic-ids2018-v2, nf-ton-iot-v2, nf-bot-iot-v2, phishing-urls) |
| `cyberlab health-check [--alert]` | disk, GPU, database, failed jobs, local model, backup age |
| `cyberlab llm-check` | one test prompt through the configured model (Claude, Gemini or Ollama) |
| `cyberlab restore-test` | restore the newest backup and re-verify every evidence hash |
| `cyberlab plugin-selftest [--docker]` | run the capability plugins on their fixtures |
| `cyberlab migrate-db` | copy all data into another database (SQLite to PostgreSQL) |
| `cyberlab db-upgrade` | apply schema migrations (Alembic) after a code update |
| `bash scripts/install_services.sh` | install serve, worker, Ollama, health and backup as user services |
| `bash scripts/backup.sh` | backup (database dump + evidence), retention, optional off-site copy |
