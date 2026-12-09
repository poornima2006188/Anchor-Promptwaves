# ANCHOR · Signal Desk

Evidence-gated research desk: a FastAPI service that runs a Bull/Bear/Macro/Quant debate
over admitted evidence, a Judge that retains only source-checked claims, a Red Team pass,
calibrated forecasts with conformal abstention, and a constrained paper portfolio.
Educational simulation only. Not investment advice.

## Run

```bash
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:LLM_API_KEY = '...'            # optional; without it the local extractive engine runs
$env:LLM_MODEL   = 'openai/gpt-oss-20b'
.\.venv\Scripts\python.exe -m uvicorn app:app --reload
```

`MARKET_MODE` selects the dataset: `demo` (default, fictional fixture), `development`
(`dev_data/`, yfinance history), or `judging` (immutable snapshot named by `data/active.txt`).
Limits are locked in judging mode.

## Tests

```bash
python -m pytest -q test_redteam.py
python test_claim.py && python test_graph.py && python test_integrity.py
python smoke.py && python verify.py && python audit_regression.py
```

`test_integrity.py` covers per-company abstention, ledger tamper detection, the Judge's
number/span checks and rate limiting. Tests run offline with no provider key.

## Architecture

- **Evidence gate** (`evidence.py`): injection filter, authenticated policy-event match,
  token-overlap clustering to count independent sources, ADMIT / QUARANTINE / REJECT.
- **Debate** (`debate.py`): LangGraph fan-out of four role openings, four cross-reviews,
  a Judge that keeps or withholds each claim, then a deterministic Red Team. Each claim
  must pass the numeric audit, a span check against its source and an entity/number check.
- **Forecast** (`app.py`, `conformal.py`): per-company logistic model against a prior,
  pooled calibration scores, conformal prediction sets. Singleton set → forecast; otherwise abstain.
- **Portfolio** (`portfolio.py`): covariance optimisation under company, sector and cash caps,
  with a solver fallback to cash. Caps are clamped server-side (10% / 25% / 20% defaults).
- **Ledger**: every run is stored in `runs.sqlite` with a SHA-256 hash chain.
  `GET /runs/verify/chain` recomputes it and reports the first break.

## Changes in this revision

- Fixed an `IndentationError` in `app.py` that stopped the server from starting.
- Abstention now counts independent sources per company. Previously, one company's
  thin evidence blocked the others.
- Red Team severity now feeds into abstention, instead of being display-only.
- The Judge checks quoted spans and numbers against the source (`span_verify`,
  `entities_in_quote`), not only through the audit regex.
- Added ledger verification, a per-client rate limit on `/run` (`RUN_LIMIT_PER_MIN`,
  default 12) and retries with backoff for transient provider errors.
- Serialised ledger writes (`BEGIN IMMEDIATE`) so concurrent runs cannot fork the chain.
- Invalid `MARKET_MODE` now fails with a clear message.
- Stale tests updated to the current contracts; `test_integrity.py` added.
- BUILD.md position/sector/cash defaults corrected to match the code.

## Known limitations

- **The demo abstains everywhere.** With about 9 validation windows the conformal sets are
  never singletons, so the portfolio is 100% cash. This is the intended safe default. Do not
  lower alpha or thresholds to force forecasts; that would produce false confidence.
- **Event shocks change equity exposure, not the probability.** `apply_bounded_delta` is
  inert for events dated on or before the feature cutoff, and the gate blocks events dated
  after it. Model "new information" by comparing announcement time to the feature cutoff.
- The backtest replays the baseline allocation, not the full live gate, and transaction costs
  are reported but not deducted. Sharpe assumes a zero risk-free rate.
- Independence is a token-overlap proxy. Source origin is not modelled.
- `trusted` is a boolean in the input file. Organiser provenance must be verified at import.
- Without a provider key, the "debate" is extractive and the Judge is rule-based. It is a
  wiring demo, not reasoning.
- Rate limiting is in-memory and per process.

## Disclosure

Educational simulation. Virtual positions only. AI-assisted code; verify sources.
Keep secrets, `.venv`, and restricted organiser datasets out of Git.
