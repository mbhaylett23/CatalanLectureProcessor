# IQS Hosting

This document describes the current accepted IQS deployment architecture for
the Catalan Lecture Processor.

## Approved Deployment Path

The only approved path is:

1. FastAPI/Gradio process bound to `127.0.0.1:7860`.
2. IQS-approved TLS reverse proxy on port 443.
3. Access restricted to campus/VPN networks.
4. Runtime profile set with `IQS_MODE=1`.

Public tunnels, direct LAN exposure, self-signup, and local JSON auth are not
part of the IQS deployment.

## Document Index

- `SECURITY_HARDENING.md`: current security state and audit record.
- `IQS_IT_RUNBOOK.md`: one-page operator card for IT deployment.
- `requirements-lock.txt` and `environment.yml`: reproducible install inputs.
- `docs/audits/`: dated audit history.
- `SECURITY_REMEDIATION_TODO.md`: implementation checklist and remaining gates.

## Required Environment

- `IQS_MODE=1`
- `LECTURE_PROCESSOR_BIND=127.0.0.1`
- `LECTURE_PROCESSOR_PORT=7860`
- `LECTURE_OUTPUT_DIR=<path outside repo and synced source tree>`
- `LECTURE_LOG_DIR=<path outside repo>`
- `GRADIO_TEMP_DIR` or `LECTURE_UPLOAD_TMP_DIR=<path outside repo for uploads>`
- `ALLOWED_EMAILS=<comma-separated institutional allowlist>`
- `FIREBASE_WEB_API_KEY=<Firebase web API key>`
- `FIREBASE_SERVICE_ACCOUNT_FILE=<protected service-account JSON path>`

Forbidden in IQS mode:

- `ENABLE_PUBLIC_SHARE=1`
- `ALLOW_INSECURE_NO_AUTH=1`
- `ENABLE_SELF_SIGNUP=1`
- `ENABLE_LOCAL_JSON_AUTH=1`
- `GOOGLE_GENAI_API_KEY`
- `GEMINI_API_KEY`
- `HF_TOKEN`
- `HUGGINGFACE_API_KEY`
- `OPENAI_API_KEY`

The startup validator in `core/security.py` enforces the required and
forbidden IQS variables before the server is launched.

## Data Flow & External Services

| Service | IQS-mode? | Transcript leaves host? | Notes |
|---|---:|---:|---|
| Firebase Auth | Allowed | No | Auth identity only; no transcript content. |
| Gemini / Google GenAI | Disabled | No | Startup and backend resolution refuse keys/calls. |
| Hugging Face Inference API | Disabled | No | Startup and backend resolution refuse token/calls. |
| Ollama | Allowed if local | No | Assumes `OLLAMA_URL` stays on loopback. |
| NLLB / faster-whisper / transformers | Allowed | No | Local inference; weights are cached locally. |
| Tailscale / reverse proxy | Allowed by IT policy | No app transcript processing | Controls reachability; TLS protects client traffic. |

Uploaded audio is stored only in controlled temporary processing storage and
then in `LECTURE_OUTPUT_DIR` if processing succeeds. Generated transcripts,
translations, summaries, ZIPs, and slides are stored under
`LECTURE_OUTPUT_DIR`.

**Firebase Auth (REST + Admin)**: `core/auth.py` sends email/password during
signup/login and may look up Firebase UID/display name for storage ownership.
Firebase returns login tokens, UID, and display metadata. Transcript/audio
content is not sent to Firebase.

**Gemini / Google GenAI**: disabled in IQS mode. `core/security.py` refuses
`GOOGLE_GENAI_API_KEY` and `GEMINI_API_KEY`, `ui/app.py` removes the Gemini
API-key textbox, and `core/translator.py`, `core/cleaner.py`, and
`core/summarizer.py` refuse Gemini backend selection. Outside IQS mode, full
transcript chunks can be sent to Gemini for translation, cleanup, and
summarization when a key is available.

**Hugging Face Inference API**: disabled in IQS mode. `core/security.py`
refuses `HF_TOKEN` and `HUGGINGFACE_API_KEY`, and cleaner/summarizer backend
resolution refuses HF Inference calls. Outside IQS mode, text chunks can be
sent to Hugging Face Inference when `HF_TOKEN` is set.

**OpenAI API**: not used by the current code path. `OPENAI_API_KEY` is refused
in IQS mode to prevent accidental external LLM routing.

**Ollama**: treated as local-only. The default `OLLAMA_URL` is
`http://localhost:11434`. A remote Ollama endpoint is an external
transcript-processing service and requires IT review before use.

**NLLB, faster-whisper, and transformers models**: run locally for translation
and transcription. Model weights are installed or cached locally; transcript
content is not sent to Hugging Face by local inference.

**Tailscale / reverse proxy**: the proxy path controls which client IPs or VPN
nodes can reach the app. TLS protects traffic between clients and the proxy;
IT records which operators/nodes can access the service and where TLS
terminates.

## Storage And Retention

- Output directory: `LECTURE_OUTPUT_DIR`, outside the source checkout.
- Log directory: `LECTURE_LOG_DIR`, outside the source checkout.
- Upload temp directory: `GRADIO_TEMP_DIR` or `LECTURE_UPLOAD_TMP_DIR`, outside
  the source checkout.
- Retention default: 30 days.
- Retention owner: TBD by IT.
- Schedule: weekly Task Scheduler job, Sunday 03:00 local.
- Log file: `LECTURE_LOG_DIR\retention-YYYYMMDD.log`.

Manual operator commands:

```bat
python scripts\run_retention.py --dry-run
python scripts\run_retention.py
```

The janitor in `core/retention.py` only scans immediate per-user storage roots
and immediate dated lecture folders matching the current
`YYYY-MM-DD_<safe-audio-name>` naming convention from `core/pipeline.py`. It
does not follow symlinks and refuses to prune outside the configured output
directory unless running a dry run.

## Security Controls

- Reverse proxy enforces TLS, body-size limits, IP/request rate limits, and
  request timeout policy.
- Reverse proxy body-size cap is `250 MB` or lower, matching
  `MAX_AUDIO_FILE_SIZE_MB`.
- Reverse proxy IP throttling baseline: `10` requests per minute per client IP,
  with stricter upload-route throttling where supported.
- Reverse proxy upload/request timeout baseline: `10` minutes for request body
  receipt; long processing is controlled by the app queue.
- App enforces upload size before copying files.
- App rejects upload paths outside the configured upload temp directory.
- App rejects files whose magic bytes do not match the claimed audio extension.
- App duration limit: `180` minutes by default (`MAX_AUDIO_DURATION_MINUTES`).
- App enforces a bounded queue and per-user job lock.
- Downloads require owner authorization; the app does not grant Gradio a broad
  `allowed_paths` permission to the output tree.
- Anonymous requests cannot list history or files.
- Login is throttled per username; `/signup` is throttled per client IP when
  self-signup is enabled outside IQS mode.

## Cookie Policy

Runtime responses enforce these attributes on every `Set-Cookie` header:

- `HttpOnly`
- `SameSite=Lax`
- `Secure` in `IQS_MODE=1` or whenever `LECTURE_PROCESSOR_BIND` is not a
  loopback address

The loopback development exception avoids browsers rejecting `Secure` cookies
over plain HTTP. In IQS mode the app still binds to `127.0.0.1:7860`, but the
reverse proxy terminates TLS on 443, so `Secure` is required and tested.
`tests/test_security_headers_lifecycle.py` asserts these attributes on the
first in-process request.

## CSP Stance

The runtime CSP header is:

```text
default-src 'self'; script-src 'self' 'unsafe-inline' 'unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self';
```

`'unsafe-inline'` and `'unsafe-eval'` are accepted Gradio compatibility
exceptions. Gradio Blocks and mounted-app hooks use inline style/script
surfaces, so this CSP is the current release posture. Any stricter CSP requires
a fresh Gradio compatibility pass.

References:

- https://www.gradio.app/docs/gradio/blocks
- https://www.gradio.app/docs/gradio/mount_gradio_app

## Middleware Lifecycle

All security middleware is registered on the outer FastAPI app before custom
routes are exposed and before `gr.mount_gradio_app(..., path="/app", ...)` is
called. The app does not mutate `middleware_stack` or wrap
`build_middleware_stack` after startup. `tests/test_security_headers_lifecycle.py`
asserts security headers on the first request, `/welcome`, mounted `/app`
routes, and the owner-checked download route, including a 403 response.

## Service Startup And Watchdog

Use Windows Task Scheduler or an IT-approved service wrapper with explicit task
environment. Startup folder shortcuts are not approved.

`start_on_boot.bat` resolves the project directory with `%~dp0`, finds conda
from PATH or `%USERPROFILE%`, and refuses unsafe IQS flags before starting the
watchdog.

The watchdog runs preflight checks before every relaunch. It refuses to launch
if the target conda env cannot import `gradio` and `fastapi`; in IQS mode it
also requires `firebase_admin` and `google.genai`. Outside IQS mode, missing
optional Firebase/GenAI modules are logged and skipped.

In `IQS_MODE=1`, the watchdog launch environment is allowlisted to:

```text
PATH, SYSTEMROOT, USERPROFILE, TEMP, TMP, IQS_MODE,
LECTURE_PROCESSOR_BIND, LECTURE_PROCESSOR_PORT,
LECTURE_OUTPUT_DIR, LECTURE_LOG_DIR, ALLOWED_EMAILS,
LECTURE_UPLOAD_TMP_DIR, GRADIO_TEMP_DIR,
MAX_AUDIO_FILE_SIZE_MB, MAX_AUDIO_DURATION_MINUTES,
MAX_LECTURE_DURATION_MINUTES, FIREBASE_*
```

Unsafe flags are refused in IQS mode before any relaunch.

## Logging And Backoff

`LECTURE_LOG_DIR` is mandatory in IQS mode and must be writable. The watchdog
writes `LECTURE_LOG_DIR\watchdog.log`, rotating at 50 MB with five backups.
Each app launch writes stdout/stderr to `LECTURE_LOG_DIR\app-YYYYMMDD-HHMMSS.log`;
only the latest ten app launch logs are kept.

Logs redact Bearer tokens, assignment-style secret fields, Google API keys,
Hugging Face tokens, public tunnel URLs, and token-shaped long strings in
secret-bearing lines. Operators must not search logs for raw credentials or
transcript content.

The watchdog waits for three failed health checks before restart, waits 180
seconds after relaunch, and stops after five failed restarts inside 30 minutes
with a manual-intervention log entry. Toast notifications are limited to state
changes.

## Deployment Debris Gate

Before any package or branch is shown to IQS IT, run the clean-package check.
The deployable package must contain no:

- `share_url.txt`
- `auth/users.json`
- `outputs/`
- `*.log`
- personal credentials or personal allowlist entries
- `.git/refs/**/desktop.ini`
