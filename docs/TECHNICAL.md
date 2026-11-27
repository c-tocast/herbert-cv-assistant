# Herbert — CV Writing and Improvement Assistant

Herbert is a local Windows desktop app that helps you write, rewrite and evaluate job-search documents (CVs, cover letters, answers to application questions) from **your own CV** and the **text of a job advert**. It works as a chat: the AI can ask clarifying questions before drafting, every claim in a draft is checked against your CV, and the final document is exported as DOCX or PDF.

Everything is private and ephemeral: there is no account, no database and nothing is saved between runs. Closing a session tab (or the app) discards its CV, advert, history and anonymisation key.

The interface is bilingual (**Español / English**, switchable live from the title bar) and follows an "opencode"-style layout: dark frameless window, session tabs, a centred composer with `/` commands and `@` context, and a model selector.

## Quick start

| | |
|---|---|
| Run the packaged app | `dist\Herbert.exe` (onefile, no console) |
| Run from source | `.venv\Scripts\python app_desktop.py` |
| Requirements | Windows 10/11 with the **WebView2 runtime** (built into Windows 11). [Ollama](https://ollama.com) for the local provider and for anonymisation; a Groq or Google Gemini API key for cloud providers. |

### Development setup

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\pyinstaller herbert.spec --noconfirm   # -> dist\Herbert.exe
```

`requirements.txt` pins the runtime dependencies and `requirements-dev.txt` adds test/build tools (`pytest`, `pyinstaller`, `pip-tools`). Both have a **hashed lock file** generated with `pip-compile`: `requirements.lock` (runtime only) and `requirements-dev.lock` (runtime + dev). Reproducible, hash-verified install:

```powershell
.venv\Scripts\python -m pip install --require-hashes --no-deps -r requirements-dev.lock   # or requirements.lock for runtime only
```

Regenerate after changing a pin (the locks are compiled on Windows / Python 3.12):

```powershell
.venv\Scripts\pip-compile --generate-hashes --strip-extras -o requirements.lock requirements.txt
.venv\Scripts\pip-compile --generate-hashes --strip-extras --allow-unsafe -o requirements-dev.lock requirements-dev.txt
```

Dependency policy: only releases that are at least 7 days old are pinned (`anthropic` is pinned to 2.9.0 for that reason).

To work on the UI in a normal browser without the Python backend, serve `ui/` and open `index.html?mock=1` (loads `ui/mock.js`, which is **not** bundled into the executable).

## Using Herbert

1. **New session** — `+` in the title bar (Ctrl+T). Each tab is an independent session with its own CV, advert, model and history; several can generate in parallel.
2. **Load your CV** — `+` in the composer → *Load CV* (PDF or DOCX), or `/cv`.
3. **Paste the job advert** — `+` → *Paste job advert*, or `/aviso` · `/advert`.
4. **Pick provider and model** — the model selector under the composer. Local models are read from your Ollama install; cloud models from the provider's API. Cloud API keys are entered in Settings (☰) and kept **in memory only**.
5. **Chat** — e.g. "write a cover letter for this advert". Enter sends, Shift+Enter adds a line, ■ stops a generation.
6. **Validate** — *Validate* under the last answer, or `/validar` · `/validate`. Unbacked claims and unrestored placeholders are listed; each must be fixed or accepted manually.
7. **Export** — *Export DOCX / PDF*, or `/exportar docx|pdf` · `/export docx|pdf`. Only enabled when the latest draft has been validated, validation did not fail, and every flagged item is accepted.
8. **End** — `/fin` · `/end` or close the tab (Ctrl+W).

Other shortcuts: Ctrl+Tab / Ctrl+Shift+Tab switch sessions, Ctrl+F searches the conversation, Esc closes popups.

## Architecture

```
app_desktop.py ── pywebview window (frameless, WebView2, private mode)
   │                ├─ ui/index.html · styles.css · app.js · i18n.js · markdown.js
   │                └─ 24 functions registered with window.expose()  ⇄  job_advisor/api.py (Backend)
   │                       Python → JS events via evaluate_js(json.dumps(...))
   └─ job_advisor/
        api.py            Backend: session manager, worker threads, error codes, origin guard
        session.py        Session / SessionManager (per-session locks, generation token, key epoch)
        ingestion.py      PDF (pypdf) / DOCX (python-docx) extraction with size limits, NFKC
        anonymisation.py  regex + local-model entity detection, stable reversible placeholders
        providers.py      OpenAI-compatible routing; outbound_messages() = single egress point
        prompts.py        system / validator / export prompts with nonce-fenced untrusted data
        validation.py     deterministic + LLM claim check (fail-closed), export fidelity check
        docgen.py         pydantic CV / cover-letter schema → DOCX / PDF (ReportLab platypus)
```

### Providers

| Provider | Endpoint | Notes |
|---|---|---|
| Local (Ollama) | `http://127.0.0.1:11434/v1` | No anonymisation needed; proxy settings ignored (`trust_env=False`). Context length is set in Ollama (`OLLAMA_CONTEXT_LENGTH` or a Modelfile) — the OpenAI-compatible endpoint does not accept `num_ctx`. |
| Groq | `https://api.groq.com/openai/v1` | Model list from the API; JSON mode not requested. |
| Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/` | Model list from the API. |
| Anthropic (Claude) | `https://api.anthropic.com` (official `anthropic` SDK) | Fixed model list (`claude-sonnet-5-5` default, `claude-haiku-5-5`, `claude-opus-5-5`). Same anonymisation gate as Groq/Gemini. Validator and export run on Haiku (effort low); chat on the selected model (effort medium). Prompt caching on the system prompt and the CV/advert block. Per-session budget (default 0.50 USD, `budget_exceeded`): **before every call a conservative worst case is reserved** (estimated input at 2.5 characters per token and at the cache-write price, 1.25x input, plus `max_tokens` x output price; for Sonnet/Opus, which may fall back to another model server-side, the highest input and output prices of the table are used) and released when the real cost is booked. This is an **estimate, not a guarantee**: the token count is a heuristic, a call that times out or loses the connection is booked at the full reserved estimate (the provider may have billed it), and the real cost can differ from the reservation. Server-side fallbacks are billed per iteration at the price of the model that served each one. The budget is **per session only**: there is no global cap across sessions or runs. Chat calls use a 600 s timeout and no automatic retries; validator/export keep 2 retries. |

**Environment is ignored for ALL providers** (Anthropic, Groq, Gemini and Ollama). Herbert pins every endpoint and ignores `ANTHROPIC_*` and `OPENAI_*` environment variables (base URL, custom headers, proxies, OpenTelemetry), as well as `HTTP(S)_PROXY`, `ALL_PROXY`, `SSL_CERT_FILE` and `SSL_CERT_DIR`: the `ANTHROPIC_*` / `OPENAI_*` variables are removed from the process environment at start-up, and every client uses one shared httpx client with `trust_env=False`, an explicit transport (no proxy mounts) and `follow_redirects=False`. Corporate/system proxies and custom CA bundles are therefore **not supported**. SDK loggers (`anthropic`, `openai`, `httpx2`, `httpcore2`) are fixed at WARNING.

Errors are translated into codes (`rate_limit`, `model_unavailable`, `no_api_key`, `connection`, …) that the UI shows in Spanish or English.

## Privacy and anonymisation

When a **cloud** provider is selected, every request (chat, validator and export conversion) passes through `providers.outbound_messages()`:

- A per-session **anonymisation key** is built once from the CV (and invalidated when the CV or anonymisation model changes). It maps placeholders `[[PII:TYPE:NNNN]]` to real values.
- **Detection:** regex for profile URLs (LinkedIn/GitHub/GitLab/X), e-mails, IBAN, DNI/NIE, Spanish and international phone numbers, full dates (dd/mm/yyyy), IDs (years and year ranges are left intact), **Spanish street addresses** (`Calle`, `C/`, `Avenida`, `Plaza`, `Paseo`, `Ctra.`, `Camino`, `Ronda`, `Travesía`, with the number and the part up to the next comma) and **Spanish postcodes** (01000-52999) when they appear in an address context: after a label (`CP`, `Código postal`, `ZIP`), next to a city (`28013 Madrid`, `Madrid, 28013`, `28013, Madrid`, `Madrid 28013 España`) or inside a street address. Some over-redaction is accepted (a five-digit number followed by a capitalised word at the end of a phrase); counted nouns (`41000 users`, `50000 Euros`) and amounts (`28013.50`, `Salary 28000 euros`) are left intact. The anonymisation also uses a **local Ollama model** that detects person, company and university names in chunks of ~1500 characters. Individual first/last names are also covered.
- **Local detection speed:** entity detection asks the Ollama model to answer **without reasoning** (`reasoning_effort: "none"`, retried once without it if the model rejects the field). Thinking models such as Qwen3 otherwise spend minutes per CV; with it off a 6 500-character CV takes ~30 s on `qwen3:8b` (partially offloaded to the GPU). Each chunk has a 180 s timeout, and the UI shows "Anonymising your CV locally… n/total" (`anon_progress` event) while the key is built — once per CV and session. The local chat itself keeps reasoning on, with a 600 s timeout and no retries.
- **Fail-closed:** nothing is sent to the cloud if anonymisation cannot complete. The error says why: `local_model_unavailable` (Ollama not reachable or the model is not installed), `local_model_timeout` (a chunk took longer than 180 s — try a smaller model such as `qwen3:4b`), or `anonymisation_failed` (the model answered with invalid JSON, or found no person name in a long CV).
- All outgoing text — CV, advert, your messages and previous answers — is anonymised with the same key; answers are restored with the exact key used for that request. Unrestored placeholders are highlighted and block export until accepted.
- Text is NFKC-normalised before detection so accented/decomposed characters match.
- **Not covered:** foreign addresses and postcodes, street addresses that do not start with one of the listed street words (or whose number is separated by more than a comma), a bare five-digit number without city or label, and new names you type in the chat that are not in the CV (only the regex patterns apply to those). Review before sending sensitive details.

- **Knowledge base snippets** sent to a cloud provider are anonymised too: known values keep their placeholders and any new value detected in a snippet becomes `[REDACTED]`.

With the **local** provider the original text never leaves the machine and no anonymisation is applied.

API keys live only in process memory: they are never written to disk, logs, events or error messages, and are never read from `config.yaml`.

## Grounding and injection defence

- The CV, advert, drafts and clarifications are wrapped in delimiters with a **random nonce per request** and marked as untrusted data; marker-like sequences inside them are neutralised.
- No-invention rule: everything must come from the CV or your answers; gaps are flagged, not filled.
- **Validation** combines a deterministic word-overlap check with an LLM pass. It is fail-closed: if the check cannot run, the status is *failed* and export stays blocked.
- **Export** converts the approved draft to structured JSON (pydantic), then rejects it if it contains placeholders that were not in the draft or text that is not supported by the draft (≥ 80 % word coverage per string).

## Security hardening (desktop shell)

- Only 24 explicit functions are reachable from JavaScript (`window.expose`); the `js_api` object is sealed, so dotted/private attribute paths cannot reach Python objects.
- The window is pinned to the app's own origin: navigations elsewhere are reverted, every backend call checks the origin, file URLs and downloads are disabled, and drag-and-drop navigation is blocked in the UI.
- Strict Content-Security-Policy (`default-src 'none'`, scripts and styles from `'self'` only); the Markdown renderer builds DOM nodes with `textContent` (no `innerHTML`), links are shown as text only.
- File paths only come from native open/save dialogs; export never silently overwrites a file.

### Limits

| Item | Limit |
|---|---|
| CV file | 10 MB, PDF ≤ 30 pages, DOCX ≤ 2000 zip entries / 50 MB uncompressed |
| Extracted CV text | 40 000 characters (fewer than 200 → "scanned PDF?" warning) |
| Job advert | 50 000 characters |
| Chat message | 20 000 characters |
| Knowledge base | 200 documents, 10 MB per file, 20 000 chunks in total (beyond that: `kb_too_large`; the files already read stay indexed). PDF and DOCX use the CV ingestion limits (40 000 characters, 30 pages); `.md` and `.txt` allow 500 000 characters. |

## Configuration (optional)

`config.yaml` is read **only** from the folder next to `Herbert.exe` (or the project folder when running from source) or from `%APPDATA%\Herbert\config.yaml` — never from the current working directory:

```yaml
default_provider: local        # local | groq | google
anonymisation_model: qwen3:8b  # any installed Ollama model
```

## Recommended local model

- GPU with ≥ 12 GB VRAM: a Qwen 14B-class model at Q4 with an 8k context.
- CPU only, 16 GB RAM: a 7–8B model at Q4 with a 4k context, or use a cloud provider with local anonymisation.
- Parallel sessions on a single local GPU are processed one after another by Ollama.

## What Herbert does not do

- It does not store CVs, adverts, conversations or API keys between runs.
- It does not send anything to a cloud provider without anonymisation, and refuses to if anonymisation cannot run.
- It does not export documents with unvalidated content, unaccepted unbacked claims or unrestored placeholders.
- It does not use accounts or databases. The only thing persisted is the optional generic knowledge base (`%APPDATA%\Herbert\kb`: docs + a numpy index, searched with BM25 + local `bge-m3` embeddings via Ollama); it never holds your CV, adverts, chats or keys.

## Project layout

```
app_desktop.py        entry point
job_advisor/          backend package (see Architecture)
ui/                   web UI (mock.js is for browser development only)
tests/                pytest suite (no network)
herbert.spec          PyInstaller build → dist\Herbert.exe
requirements*.txt     dependencies; requirements*.lock = hashed lock files (pip-compile)
```
