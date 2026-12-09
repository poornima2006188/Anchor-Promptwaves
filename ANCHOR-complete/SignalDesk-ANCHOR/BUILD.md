# PromptWaves · ANCHOR / Signal Desk build guide
Enhanced with ANCHOR evidence-gate, multi-agent (Bull/Bear/Macro/Quant + Red Team + Judge), and three-shock demo support.

Starting point: FastAPI serves a dependency-free browser UI. A single process keeps setup small. The included one-row fixture tests wiring only. Steps 29–41 describe competition work to complete and evaluate with organiser files.

## Hour 0–1 · Connect your machine
1. Install Python 3.12, Git and VS Code on Windows.
2. Extract the ZIP to a folder you own, for example C:\Projects\desk.
3. Open the folder containing app.py in VS Code.
4. Open its PowerShell terminal and run `py -3.12 --version`.
5. Create the environment with `py -3.12 -m venv .venv`.
6. Install packages with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. Activation is optional.
7. Choose an OpenAI-compatible chat model supporting JSON object responses. Obtain a provider key.
8. Set the session secret with `$env:LLM_API_KEY = [System.Net.NetworkCredential]::new('',(Read-Host -AsSecureString 'Provider key')).Password`.
9. Set `$env:LLM_MODEL = 'YOUR_MODEL_ID'`. For another compatible provider set LLM_URL to its full chat completions endpoint.
10. Start the app with `.\.venv\Scripts\python.exe -m uvicorn app:app --reload`. Open http://127.0.0.1:8000 locally. On a teammate’s machine use the deployed URL.

## Hours 1–3 · Connect the organiser files
11. Confirm the page offers A17 from the tiny fictional fixture.
12. Open /docs to inspect GET /companies, POST /run and GET /runs/{run_id}.
13. Inspect the source tree: app.py runs analysis, frontend/index.html renders it, requirements.txt installs packages, data/ holds inputs and generated SQLite records.
14. Obtain the official frozen dataset through the organiser channel. Keep an untouched copy outside the repository.
15. Inspect its column names, time ordering, units, benchmark and anonymised company IDs.
16. Map price rows to data/prices.csv using the header provided. Use one company per session per row and a positive benchmark level on the same session.
17. Preserve organiser IDs, shifted chronology and scaled prices. If dates are session labels, map them consistently to sortable internal dates and retain the mapping.
18. Map sector from organiser metadata. Report missing sectors and place them in a shared unknown-sector bucket.
19. Convert filings, call transcripts, news, macro items and posts into passages in data/documents.json. Use the example object as the input contract.
20. Give each passage a stable ID including document and page or paragraph. Use MARKET for shared macro passages.
21. Assign trusted status from organiser provenance. Treat feed claims as unverified until corroborated. Preserve raw items for audit.
22. Validate price uniqueness, numeric fields, dates, company IDs and missing values. Exclude rows beyond the official cutoff before importing.
23. Replace both sample files and restart. Verify /companies lists the expected universe.

## Hours 3–8 · Research, debate and commitments
24. Select a company and run research. Confirm the three openings, three rebuttals and Judge response appear.
25. Expand evidence and resolve each argument ID to its stored passage.
26. Open the committed JSON. Repeat the run and confirm the first URL still returns its original result.
27. Inspect forecast(): its target is relative benchmark outperformance over 20 observed sessions. Align this horizon with the organiser specification and check missing sessions.
28. Examine chronological validation window counts and Brier scores. A single sample row intentionally returns a neutral prior with zero evaluation windows.
29. Add a later untouched historical evaluation period so the reported performance is independent of candidate selection.
30. Extend evidence retrieval with type-balanced keyword search so recent repetitive documents cannot crowd out filings or transcripts.
31. Add numeric and semantic citation checks for entity, date, unit and direction. Quote containment alone cannot prove a claim.
32. Render each evidence ID as a link to its passage. Show the Judge conclusion above the technical details.
33. Prioritise Round 1 at the actual clock deadline. Each teammate creates a fresh personal repo with identical project files, enters their LinkedIn profile and submits on Hack2Skill. Preferred 9 Dec 11 PM IST, late accepted.

## Hours 8–12 · Shock and portfolio
34. Paste an unverified claim. Confirm quarantine, preservation of the prior run and exclusion from the debate evidence.
35. Paste a complete trusted passage. Confirm corroboration identifies the original source.
36. Extend shock input with organiser-authenticated source metadata and time. A user-entered source label alone must never grant trust.
37. Persist admitted new events and extract verified event features. Connect those features to a validated forecast model or documented allocation rule. The starter’s price-only forecast cannot react to new text.
38. Group duplicate reports by normalised text and independent origin. Test genuine news, fake fraud claims, repeated hype and poisoned documents. Count false acceptances and false rejections.
39. Inspect allocate(): position cap 10%, sector cap 25%, minimum cash 20%. These are project defaults, clamped server-side in portfolio.Limits. Multiply weights by virtual capital for the rupee display.
40. Implement walk-forward portfolio replay: allocate from evidence available at each historical rebalance, apply weights to subsequent returns, carry cash, track equity and peak. Compute drawdown as 1 minus equity/peak and daily Sharpe as sqrt(252) times mean daily excess return divided by its standard deviation. Declare cash/risk-free assumptions and handle zero volatility.
41. Add a drawdown response such as reducing equity exposure at the next rebalance after a 10% drawdown. Show trigger date and resulting weights. Test a sector-specific shock alongside the built-in broad equity stress.

## Hours 12–15 · Verify and deliver
42. Compare two committed runs side by side. Show accepted evidence, probability and allocation differences with a plain-English explanation.
43. Test from a fresh browser and phone. Verify invalid feed input, missing evidence, provider failures, and a repeat run. Record latency and provider token usage.
44. Deploy as a Python web service with build command pip install -r requirements.txt and start command python -m uvicorn app:app --host 0.0.0.0 --port $PORT. Use the host’s assigned port syntax.
45. Configure provider secrets in the host settings. Retain organiser data only where permitted and use persistent storage for SQLite. If the host mounts a separate disk, point DATA there and copy the normalised inputs to it.
46. Verify the public URL from another device and confirm a committed run survives a restart.
47. Export final forecast and paper portfolio JSON from the committed run. Include cutoff, horizon, assumptions, metrics and risk disclosure.
48. Write README with setup, architecture, data mapping, model, evaluation, limitations, cost, and AI coding assistant disclosure. Keep secrets, virtual environments and restricted datasets outside Git.
49. Record the working demo and take screenshots of cited research, forecast, risk and a judge-entered shock. Join the mandatory WhatsApp group and check the surprise-round announcement.
50. Submit deployed URL, GitHub repo, demo video and screenshots to Devfolio before 10 Dec 10 PM IST. Check the repo contains README and final forecast and portfolio outputs.
