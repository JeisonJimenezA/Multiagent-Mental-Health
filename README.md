# Multi-agent system for PHQ-9 and GAD-7 estimation

Estimates PHQ-9 (depression) and GAD-7 (anxiety) scores from the transcript of
a short interview in Spanish. Five agents based on language models, served
through the Ollama API, interpret the text; the code verifies the quotes, fills
in the items without evidence, adds up the totals and decides which cases go to
human review.

> Research tool for a study on symptom screening. It does not provide diagnoses
> and must not be used to make decisions about people.

## Contents

- [Research question](#research-question)
- [Architecture](#architecture)
- [Data](#data)
- [Results](#results)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)
- [Ethics and privacy](#ethics-and-privacy)
- [Authorship](#authorship)

## Research question

Can a multi-agent system with verifiable evidence, one specialist per
instrument and cross-review outperform the training mean and come close to the
best fine-tuned encoder (E5-large) in RMSE, MAE and R2?

## Architecture

```mermaid
flowchart LR
    T[Anonymized transcript] --> I[Intake]
    I --> E[Evidence extractor]
    E --> P[PHQ-9 agent]
    E --> G[GAD-7 agent]
    I --> S[Safety agent]
    P --> R[Coherence reviewer]
    G --> R
    P --> A[Aggregator]
    G --> A
    R --> A
    S --> A
    A --> O[Totals and human review flag]
```

The Supervisor runs the extractor first, then PHQ-9, GAD-7 and safety in
parallel, then the reviewer and finally the aggregator.

### Agents and components

| Piece | Type | Responsibility |
|---|---|---|
| Intake (`data.py`) | Code | Loads answers Q01 to Q04 and skips the empty ones |
| Supervisor (`orchestrator.py`) | Code | Workflow order, parallelism, degradation on failure |
| Evidence extractor | Agent | Verbatim quotes per symptom, with temporality and polarity |
| PHQ-9 agent | Agent | Scores the 9 items with quotes, rationale and confidence |
| GAD-7 agent | Agent | Scores the 7 items with quotes, rationale and confidence |
| Coherence reviewer | Agent | Proposes one-level adjustments backed by a quote |
| Safety agent | Agent | Flags expressions of death or self-harm |
| Aggregator (`aggregator.py`) | Code | Verifies quotes, imputes, applies adjustments, adds up and escalates |

The agents do not talk to each other: they exchange JSON objects validated
against Pydantic schemas through the Supervisor. An invalid reply is returned
once to the model, together with the error, before the failure is declared.

### Deterministic rules

No model decides any of the following:

- An item keeps the agent's score only if at least one of its quotes appears in
  the transcript (normalized comparison, at least two words per fragment).
  Otherwise it takes the mean of that item over the 110 training participants.
- The reviewer only changes items with verified evidence, by exactly one level,
  with a real quote and at most four changes per participant.
- The total is the sum of the items, clipped to the range of the questionnaire.
- The safety agent never changes scores. A case goes to human review if that
  agent detects risk, if it fails, or if PHQ-9 item 9, with verified evidence,
  is 1 or higher.

### Degradation on failure

| If this fails | The Supervisor |
|---|---|
| Evidence extractor | Runs the specialists without prior evidence |
| A specialist | Assigns the mean to its items and skips the review |
| Reviewer | Keeps the scores without adjustments |
| Safety | Flags the case for human review |

The full specification (PEAS, invariants and threats) is in
[docs/DESIGN.md](docs/DESIGN.md).

## Data

Semi-structured interviews in Spanish with 158 university students in
Colombia, together with their answers to the PHQ-9 and GAD-7. The transcripts
were generated with Whisper large-v3, corrected by human reviewers and
anonymized with human approval of every replacement.

**This repository contains no data.** It also excludes the split, the traces
and the per-participant reports, because they contain verbatim quotes or
session identifiers. The public version of the corpus has restricted access:
[10.5281/zenodo.23773595](https://doi.org/10.5281/zenodo.23773595).

Running the evaluation requires:

1. The original session folder (`MAMH_DATA_DIR`), with one `UTB_*` folder per
   participant containing
   `features/transcription/audio_Q0n_transcription.txt` and
   `datos_experimento_*.xlsx` (sheets `PHQ9_Respuestas`, `GAD7_Respuestas` and
   `Puntajes_Totales`).
2. The E5-large predictions from the text-channel study
   (`MAMH_TEXT_EXPERIMENT_DIR`), from which the 48 test participants are read.

The Zenodo version does not publish the item-level answers and does not follow
this folder structure, so it cannot be used directly with this code. The unit
tests need neither data nor network access.

## Results

Evaluation on 48 test participants. The prompts were fixed before seeing that
data and were not edited based on results. The language models work without
labeled examples or weight tuning; E5-large was fine-tuned on the 110 training
participants.

| System | PHQ-9 RMSE | PHQ-9 MAE | PHQ-9 R2 | GAD-7 RMSE | GAD-7 MAE | GAD-7 R2 |
|---|---|---|---|---|---|---|
| Training mean | 5.495 | 4.395 | 0.000 | 5.047 | 4.098 | -0.006 |
| E5-large fine-tuned | 4.419 | 3.603 | 0.353 | **4.082** | **2.945** | **0.342** |
| glm-5.3 | **3.971** | **3.101** | **0.478** | 4.504 | 3.326 | 0.199 |
| mistral-large-4 | 4.172 | 3.283 | 0.424 | 4.620 | 3.709 | 0.157 |
| kimi-k3.1-pro | 4.242 | 3.265 | 0.404 | 4.806 | 3.677 | 0.088 |
| deepseek-v4.1-flash | 4.245 | 3.255 | 0.403 | 4.738 | 3.688 | 0.113 |
| nemotron-3-ultra | 4.748 | 3.690 | 0.253 | 4.525 | 3.610 | 0.191 |

The aggregated tables (metrics, reviewer effect, item-level error and cost) are
in [docs/results](docs/results).

### Cost and human review

| Model | Seconds per participant | Imputed items | Cases sent to human review |
|---|---|---|---|
| deepseek-v4.1-flash | 12.0 | 40.5 % | 3 of 48 |
| glm-5.3 | 16.2 | 47.7 % | 2 of 48 |
| kimi-k3.1-pro | 35.6 | 52.9 % | 2 of 48 |
| nemotron-3-ultra | 72.7 | 42.7 % | 3 of 48 |
| mistral-large-4 | 188.3 | 52.5 % | 3 of 48 |

Of the 11 test participants who answered 1 or higher on PHQ-9 item 9, each
model escalated only 1 to human review. **The system is not usable as a suicide
risk filter.** The four interview questions do not ask about this topic
directly.

## Installation

Requires Python 3.10 or later and access to an Ollama server.

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -e ".[dev]"
```

On Linux or macOS the interpreter is at `.venv/bin/python`.

## Configuration

Copy `.env.example` to `.env`. All variables are optional.

| Variable | Default | Description |
|---|---|---|
| `MAMH_OLLAMA_HOST` | `http://localhost:11434` | Local server or `https://ollama.com` |
| `MAMH_OLLAMA_API_KEY` | empty | Key for the hosted API |
| `MAMH_MODELS` | the five evaluated models | Comma-separated list |
| `MAMH_TEMPERATURE` | `0` | Sampling temperature |
| `MAMH_SEED` | `42` | Seed |
| `MAMH_NUM_CTX` | `32768` | Context window |
| `MAMH_NUM_PREDICT` | `16384` | Maximum number of generated tokens |
| `MAMH_THINK` | `false` | Reasoning mode |
| `MAMH_USE_SCHEMA` | `true` | Constrain the output with the JSON schema |
| `MAMH_TIMEOUT_S` | `600` | Timeout per request |
| `MAMH_MAX_RETRIES` | `5` | Attempts per request |
| `MAMH_DATA_DIR` | `../Multimodal-Modeling/data` | Session folder |
| `MAMH_TEXT_EXPERIMENT_DIR` | `../Multimodal-Modeling/text_experiment` | Reference predictions |

The key goes only in `.env`, which git ignores. With the hosted API, the client
removes the `:cloud` suffix from model names.

## Usage

| Command | Action |
|---|---|
| `python -m mamh build-split` | Creates `splits/split_v1.json` (110 and 48) |
| `python -m mamh baseline` | Reproduces the mean and E5-large, without model calls |
| `python -m mamh models` | Checks the models on the server |
| `python -m mamh smoke -n 3` | Connection check with 3 training participants |
| `python -m mamh run --workers 4` | Evaluates the models on the 48 test participants |
| `python -m mamh compare` | Builds the comparison in Markdown and CSV |
| `python -m mamh export-excel` | Exports the results to an Excel workbook |

The `smoke` check reports validity, verified quotes and latency; it does not
show scores. An interrupted run is continued with `--resume <folder>`, one
model at a time.

## Repository structure

```
src/mamh/
    config.py          study constants and Ollama settings
    data.py            loading of transcripts and scores
    splits.py          training and test split
    schemas.py         structured outputs of the agents
    results.py         per-participant traces
    aggregator.py      deterministic rules
    orchestrator.py    supervisor
    runner.py          execution with checkpoints
    cli.py             command line
    agents/            the five agents
    prompts/           one Markdown file per agent and shared rules
    llm/               Ollama client and JSON utilities
    evaluation/        metrics, references, report and Excel
tests/                 unit tests with a simulated client
docs/
    DESIGN.md          specification of the agents
    results/           aggregated tables of the evaluation
```

Running the system creates `splits/` and `experiments/` (traces and reports),
which are not version-controlled.

## Limitations

- With 48 test participants the intervals are wide, and no significance tests
  were performed.
- Five models on the same 48 participants are five evaluations. All of them are
  reported.
- Quote verification checks that the quote exists in the text, not that it
  supports the assigned score.
- Between 40 % and 53 % of the items had no verified quote and take the
  training mean, which compresses the totals toward the center.
- A single university: the results may not transfer to other populations.
- Energy consumption was not measured because inference runs on a remote
  server.

## Ethics and privacy

The data collection protocol was approved by the ethics committee of
Universidad Tecnológica de Bolívar, and the participants gave informed consent.
In this evaluation the anonymized transcripts were sent to the hosted Ollama
API. The data use agreement of the published corpus requires third parties not
to send the texts to services that retain them or train on them.

## Authorship

Jeison David Jiménez, Universidad Tecnológica de Bolívar. Multi-agent systems
course, 2026.

The prompting methodology builds on the participation in MentalRiskES 2026.
