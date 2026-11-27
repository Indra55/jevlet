# Jevlet

Jevlet is a **personal, local decision-model project**: a fine-tuned DistilBERT encoder with task-specific heads that returns **calibrated probabilities, not generated text**. One packed sequence carries 1–3 typed questions plus context; a single shared encoder pass feeds every answer head.

The served checkpoint is `checkpoints/multilabel-banking`. Its base tasks are Banking77 choice, SST-5 ordinal sentiment, and yes/no; optional heads add GoEmotions multi-label and NLU++ banking multi-label inference.

## Architecture

```mermaid
flowchart TD
  subgraph Train["Training-time"]
    D["Banking77 + SST-5 + GoEmotions + NLU++"] --> S["deterministic split, dedup, question sampling"]
    S --> P["marker-safe packing: 1–3 questions + context"]
    P --> E["DistilBERT fine-tuning + added [Q]/[OPT] tokens"]
    E --> H["shared hidden states → task heads"]
    H --> L["CE/BCE + Brier loss"]
    L --> C["post-hoc temperature calibration + threshold fit"]
    C --> K["checkpoint: model.safetensors + tokenizer + encoder + jevlet.json + calibration.json + data.json"]
  end

  subgraph Serve["Inference-time"]
    R["DecisionRequest / typed question list"] --> V["schema + candidate validation"]
    V --> PACK["pack_request → collate"]
    K --> ENGINE["LocalEngine: Jevlet.load(..., cpu), eval, inference_mode"]
    PACK --> FWD["one shared encoder forward pass"]
    ENGINE --> FWD
    FWD --> PROB["masked softmax / ordinal / sigmoid + temperatures"]
    PROB --> OUT["ordered answers + probabilities + context_tokens_dropped"]
  end
```

**Runtime path.** FastAPI `create_app` builds `LocalEngine` once at startup; a missing or uncalibrated checkpoint fails closed. `app.state.engine` holds one model. `LocalEngine.predict` serializes forwards with `threading.Lock`; there is no synthetic fallback, generated response, external inference API, or submitted-message persistence. The dashboard is static (`src/jevlet/web`) served from `/assets`, with `GET /api/info`, `POST /api/predict`, `/docs`, and `/favicon.ico`.

## Sequence packing

Each request is packed **questions-first**, then context:

```text
[CLS] [Q] question1 [OPT] opt1 [OPT] opt2 [Q] question2 [SEP] context tokens [SEP]
```

```mermaid
flowchart LR
  Q1["[Q] question"] --> O1["[OPT] option…"]
  O1 --> Q2["[Q] question"]
  Q2 --> C["[SEP] context [SEP]"]
  C --> POS["qpos / opos / omask"]
  POS --> HEADS["heads read [Q] and [OPT] hidden states"]
```

- `max_length=256`; **question block is never truncated**, context is right-truncated; `context_tokens_dropped` reports loss; no-room requests are rejected.
- 1–3 questions/request; unique nonempty IDs; `choice`/multi-label options are 2–10 distinct strings; added `[Q]`/`[OPT]` markers are reserved and stripped from user text.
- Output order matches input order; `opos` is `3 × 10`, unused slots are masked out.

## Heads and probability semantics

| Type | Readout | Decoding | Calibration |
|---|---|---|---|
| `choice` | linear scalar on each `[OPT]` hidden state | option-masked softmax; invalid slots removed; confidence = max probability | per-head temperature `T_choice` |
| `score` | **ordinal head**: linear score + ordered cumulative thresholds (`first_threshold`, `softplus(raw_gaps).cumsum`) | `P(Y≥k)` sigmoids → 5-class distribution; `answer=1..5`; `expected_score=Σ p_k·k`; fixed SST-5 scale | `T_score` |
| `yesno` | linear scalar on `[Q]` | sigmoid; `[P(false), P(true)]`; confidence = max probability | `T_yesno` |
| `multilabel` | independent linear scalar on every `[OPT]`; optional `multilabel_head` | independent sigmoids; `answer = options[p ≥ threshold]`; **no mutual exclusion**; no scalar confidence | per-head temperature + validation-fit threshold; per-request threshold override `(0,1)` |
| `banking_multilabel` | separate `banking_multilabel_head` on `[OPT]`, shared encoder | independent sigmoids + NLU++ threshold | per-head temperature + fitted banking threshold; per-request override |

`score_mode` is `ordinal` (default) or `categorical`; `format_version` supports checkpoint versions 1/2/3. `calibrated=true` uses stored positive finite temperatures; uncalibrated checkpoints are rejected by `LocalEngine`. Choice confidence is **candidate-relative**, not global correctness; multi-label probabilities are **not** a distribution over label sets; question text does not imply arbitrary-rubric following or unseen-label transfer.

## Training signal

Fine-tunes `distilbert-base-uncased` with task markers; `seed=42`, `max_length=256`. Loss is mean over present heads: cross-entropy (`choice`, categorical `score`, `yesno`), cumulative BCE for ordinal `score`, BCE-with-logits for multi-label, **+ 0.5 × Brier**. Defaults in `config.yaml`: 6 epochs, batch 8, accumulation 2, lr `3e-5`, weight decay `0.01`, warmup `0.1`, patience 2, optional mixed precision. Splits are made before deriving questions; normalized duplicates are removed test-first; test labels do not select checkpoints or fit temperatures. Post-training fits temperatures on a disjoint calibration split and multi-label thresholds on validation; test metrics are reported separately.

## Operating notes

- **CPU inference**, `torch.inference_mode`, `eval()`, fixed seed; `JEVLET_THREADS` controls Torch CPU threads (AWS image uses 2; local default 4).
- One encoder call per `/api/predict`; concurrent callers queue on `LocalEngine.lock`.
- Dashboard `case` values: `banking`, `reviews`, `routing`, `emotions`, `banking_multi`; routing is an application policy demo, not a learned action or ticketing system.
- No API keys, CDN, external fonts, frontend build, generated text, or message storage. Static assets ship with the package.
- Personal project; setup/provisioning instructions intentionally omitted. Source: `src/jevlet/model.py`, `data.py`, `server.py`, `train.py`, `multilabel.py`, `banking_multilabel.py`; assets: `src/jevlet/web`; AWS skeleton: `deploy/aws`.

<!-- RESULTS:START -->
<!-- RESULTS:END -->
