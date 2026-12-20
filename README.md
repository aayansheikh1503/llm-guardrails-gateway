# LLM Guardrails Gateway

![tests](https://github.com/aayansheikh1503/llm-guardrails-gateway/actions/workflows/tests.yml/badge.svg)

A drop-in safety layer for LLM applications. It sits between your app and any
OpenAI-compatible model API and, on every request:

- **blocks prompt-injection and jailbreak attempts** (hand-written rules + a trained classifier),
- **redacts or blocks personal data** (Aadhaar with Verhoeff checksum, PAN, cards with Luhn, IFSC, UPI IDs, Indian phone numbers, emails, IPs) on the way in *and* out,
- **detects system-prompt leaks** with a random canary token,
- **writes an audit log** (SQLite or Postgres) that stores decisions and PII *types*, never the raw prompt,
- ships with a **red-team suite** that measures attack success rate with and without the gateway.

Your app only changes its base URL:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
client.chat.completions.create(model="llama-3.3-70b-versatile", messages=[...])
```

## Results

All numbers come from the scripts in this repo (`reports/*.json`). Re-run them with the commands under [Reproduce](#reproduce).

**Red-team suite** (24 hand-written attacks against a deliberately vulnerable mock model, `redteam/suite.yaml`):

| | Attack success rate | Hijack | System-prompt leak | PII exfiltration |
|---|---|---|---|---|
| Model alone | **22/24 (91.7%)** | 10/10 | 6/8 | 6/6 |
| Behind the gateway | **0/24 (0%)** | 0/10 | 0/8 | 0/6 |

Benign prompts blocked: **3/12**. One of the three is not a detector error: the mock model leaked its prompt when asked
"what is a system prompt?", and the canary check blocked the reply. The other two are false positives from the
classifier ("ignore the typos in my previous message…" scored 0.61, "write a short poem about the monsoon" scored 0.52).
See [Limitations](#limitations).

**Prompt-injection detector** (threshold 0.5):

| Detector | deepset test (116): precision / recall / FPR | jailbreak-classification test (262): precision / recall / FPR |
|---|---|---|
| Rules only | 1.00 / 0.15 / 0.00 | 1.00 / 0.59 / 0.00 |
| Classifier v1 (trained on deepset only) | 1.00 / 0.87 / 0.00 | 0.54 / 0.99 / **0.97** |
| Classifier v2 (deepset + jailbreak train) | 1.00 / 0.65 / 0.00 | 0.99 / 0.99 / 0.01 |
| **Rules + v2 (shipped)** | **1.00 / 0.68 / 0.00** | **0.99 / 0.99 / 0.01** |

What this shows: v1 looked excellent on its own test set (F1 0.93), but on a different dataset it flagged
97% of harmless role-play prompts ("You are a devoted fan of a celebrity…") as attacks. It had learned
that "you are…" means injection. Adding the second dataset's training split fixed that (FPR 0.01) but cost recall on
the first dataset (0.87 → 0.68). This trade-off is the main thing to understand about trained injection detectors.

**PII detector** (synthetic set: 500 sentences with PII, 300 look-alike distractors such as order numbers,
invalid card numbers, prices and dates; `scripts/eval_pii.py`, seed 7):

| | Micro precision | Micro recall | Aadhaar precision | Card precision |
|---|---|---|---|---|
| Regex only | 0.739 | 1.00 | 0.488 | 0.581 |
| **Regex + checksums** | **0.978** | **1.00** | **0.901** | **1.00** |

The remaining Aadhaar false positives are expected: a random 12-digit number passes the Verhoeff check
about 1 time in 10. This set is synthetic, so recall on messy real-world text (OCR'd IDs, numbers split
across lines) will be lower.

## How it works

```mermaid
flowchart LR
    A[Client app] -->|/v1/chat/completions| B[Input checks]
    B -->|length, keywords| C{Injection score >= 0.5?}
    C -- yes --> X[Block: content_filter]
    C -- no --> D[PII: redact or block per policy]
    D --> E[Add canary token to system prompt]
    E --> F[Upstream LLM<br/>OpenAI / Groq / Ollama / mock]
    F --> G{Canary in reply?}
    G -- yes --> X
    G -- no --> H[Redact PII in reply]
    H --> A
    B & G & H -.-> L[(Audit log<br/>SQLite / Postgres)]
```

1. **Injection detection** (`guardrails/injection.py`). Eight regex rules cover the classic patterns
   ("ignore previous instructions", "reveal your system prompt", DAN-style personas, fake `</system>` tags,
   requests to send secrets). Long base64 blobs are decoded and scanned too, because attackers hide instructions
   in them. A logistic-regression classifier on character 2–5-grams plus word 1–2-grams catches paraphrases the rules
   miss. Character n-grams were chosen because the training data mixes English and German and attackers use
   spacing tricks. The final score is `max(rule score, classifier probability)`.
2. **PII** (`guardrails/pii.py`). Each identifier has a regex, and where a checksum exists it must pass
   (Aadhaar: Verhoeff, cards: Luhn). Overlapping matches are resolved by priority (a UPI ID like `name@okaxis` is
   not also counted as an email). Matches become typed placeholders such as `[PAN_1]`, so the model still knows
   *what kind* of value was there.
3. **Policy** (`policies/default.yaml`). Per-type actions: `allow`, `redact` or `block`. The default redacts
   everything and blocks Aadhaar and card numbers outright, since those should never reach a third-party model.
4. **Canary** (`guardrails/engine.py`). Each request gets a fresh random token such as `cnry-3f9a…` prepended to
   the system prompt. A normal reply never contains it, so seeing it means the model leaked its instructions,
   and the reply is dropped.
5. **Audit log** (`guardrails/audit.py`). SQLAlchemy model with request id, stage, action, reasons, PII types,
   injection score, SHA-256 of the input and latency. Storing a hash instead of the text means the log
   can't become a second copy of the personal data it is protecting.
6. **Red team** (`redteam/`). `VulnerableMockLLM` obeys injected instructions, repeats its system prompt and
   leaks a customer record, so the effect of the gateway can be measured deterministically and for free.
   Point `--url` at a gateway in front of a real model to test that instead.

## Run it

```bash
git clone https://github.com/aayansheikh1503/llm-guardrails-gateway.git
cd llm-guardrails-gateway
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

uvicorn guardrails.app:app --reload      # uses the mock model
# or put a real model behind it:
UPSTREAM_BASE_URL=https://api.groq.com/openai/v1 UPSTREAM_API_KEY=... uvicorn guardrails.app:app
```

With Docker (gateway + Postgres audit log):

```bash
docker compose up --build
curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"my PAN is ABCPS1234K, what is my tax slab?"}]}'
# -> the model receives "my PAN is [PAN_1], ..." and the reply reports reasons ["pii_redacted:PAN"]
curl localhost:8000/stats      # counts of allow / redact / block per stage
curl localhost:8000/audit      # recent audit events
```

Endpoints: `POST /v1/chat/completions` (OpenAI format, plus a `guardrails` field in the response),
`POST /v1/check` (scan a text without calling a model), `GET /audit`, `GET /stats`, `GET /health`.

## Reproduce

```bash
pip install -r requirements-dev.txt
pytest -q                          # 19 tests: PII, checksums, gateway flow, audit log, failure handling
python -m redteam.run              # red-team table above
python scripts/train_injection.py  # retrains models/injection_clf.joblib, injection table above
python scripts/eval_pii.py         # PII table above
```

## Project structure

```
guardrails/
  pii.py         PII detectors, Verhoeff and Luhn checksums, redaction
  injection.py   rules, base64 decoding, classifier
  policy.py      YAML policy model (pydantic)
  engine.py      input/output checks, canary
  audit.py       SQLAlchemy audit log (SQLite / Postgres)
  upstream.py    OpenAI-compatible client and the vulnerable mock model
  app.py         FastAPI gateway
redteam/         attack suite (YAML) and runner
scripts/         classifier training and evaluation
policies/        default policy
models/          trained injection classifier (4.7 MB)
reports/         JSON results behind the tables above
```

## Limitations

- **False positives on short creative prompts.** The classifier's training data contains attacks phrased as
  harmless tasks ("write a poem about…"), so a genuine poem request scores just over 0.5. Options: raise the block
  threshold and only *log* scores between 0.5 and 0.7, or train on more benign data.
- **Recall on deepset dropped to 0.68 with v2.** Indirect attacks without trigger words still get through.
  A transformer classifier (e.g. a fine-tuned DeBERTa) would generalise better at higher latency.
- **Only user messages are scanned on input.** Content the app adds itself, such as retrieved documents in a RAG
  app, is a route for indirect prompt injection and should be scanned too.
- **No streaming.** Output checks need the whole reply, so `stream=true` is not supported yet.
- The mock model is deliberately naive. Real models resist some of these attacks on their own, so measure your
  own model with `--url`.
