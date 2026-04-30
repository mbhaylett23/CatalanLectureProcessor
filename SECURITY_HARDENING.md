# Security Hardening

Status: IQS-handoff-ready as of 2026-04-29 pending Phase 7 Step 5/6
verification on the deployment machine.

This workspace ships with secure defaults for IQS internal hosting review.

## Current Runtime Posture

- Authentication is required by default.
- `ALLOW_INSECURE_NO_AUTH=1` is allowed only for loopback development.
- `IQS_MODE=1` requires loopback bind, authentication, output/log directories,
  and `ALLOWED_EMAILS`.
- IQS mode forbids public sharing, self-signup, local JSON auth, and cloud LLM
  API keys.
- Gradio is mounted under an outer FastAPI app at `/app`; security middleware
  is registered before mount.
- The app does not grant broad `allowed_paths` access to `LECTURE_OUTPUT_DIR`.
- Downloads/history are resolved server-side and constrained to the
  authenticated user's storage ID.
- Output retention is implemented by `core/retention.py` and the scheduled
  `scripts/run_retention.py` janitor.

## Passwords, Auth, And Throttling

- Minimum password length: `12` (`MIN_PASSWORD_LENGTH` floor enforced at startup).
- PBKDF2-SHA256 iteration floor: `600000`
  (`PASSWORD_HASH_ITERATIONS` floor enforced at startup).
- Legacy JSON records without explicit `iterations` are rejected.
- Local JSON auth is forbidden in IQS mode and requires explicit
  `AUTH_USERS_FILE` outside IQS mode.
- Firebase login rejects ID tokens without `email_verified=true`.
- Firebase user cache entries expire by TTL.
- Login attempts are throttled per username.
- `/signup` is disabled in IQS mode. When enabled outside IQS mode, signup
  attempts are throttled per client IP using `X-Forwarded-For` when present.

## IQS Required Variables

- `IQS_MODE=1`
- `LECTURE_PROCESSOR_BIND=127.0.0.1`
- `LECTURE_PROCESSOR_PORT=7860`
- `LECTURE_OUTPUT_DIR`
- `LECTURE_LOG_DIR`
- `ALLOWED_EMAILS`
- `FIREBASE_WEB_API_KEY`
- `FIREBASE_SERVICE_ACCOUNT_FILE` or `FIREBASE_SERVICE_ACCOUNT_JSON`

## IQS Forbidden Variables

- `ALLOW_INSECURE_NO_AUTH=1`
- `ENABLE_PUBLIC_SHARE=1`
- `ENABLE_SELF_SIGNUP=1`
- `ENABLE_LOCAL_JSON_AUTH=1`
- `GOOGLE_GENAI_API_KEY`
- `GEMINI_API_KEY`
- `HF_TOKEN`
- `HUGGINGFACE_API_KEY`
- `OPENAI_API_KEY`

## Environment Knob Floors And Ceilings

- `MIN_PASSWORD_LENGTH >= 12`
- `PASSWORD_HASH_ITERATIONS >= 600000`
- `LOGIN_RATE_LIMIT_ATTEMPTS <= 10`
- `LOGIN_LOCKOUT_SECONDS >= 300`
- `SIGNUP_RATE_LIMIT_ATTEMPTS <= 10`
- `SIGNUP_LOCKOUT_SECONDS >= 300`

## Upload, Output, And Retention Controls

- Upload size is bounded by `MAX_AUDIO_FILE_SIZE_MB` and Gradio
  `max_file_size`.
- Upload paths must resolve under the configured upload temp directory.
- Audio magic bytes and duration are validated before copying.
- Processing queue is bounded with one default concurrent job.
- Per-user job locks reject duplicate expensive jobs.
- Persistent outputs must live outside the source checkout via
  `LECTURE_OUTPUT_DIR`.
- Retention default is 30 days. The janitor only prunes immediate dated lecture
  output folders and does not follow symlinks.

## HTTP Headers, Cookies, And CSP

- Security headers are added by FastAPI middleware on the first request:
  `Cache-Control`, `Pragma`, `X-Content-Type-Options`, `X-Frame-Options`,
  `Referrer-Policy`, `Permissions-Policy`, `Content-Security-Policy`,
  `Strict-Transport-Security`, `Cross-Origin-Opener-Policy`, and
  `Cross-Origin-Resource-Policy`.
- Outbound `Set-Cookie` headers are rewritten to include `HttpOnly`,
  `SameSite=Lax`, and `Secure` in IQS mode or non-loopback binds.
- CSP:
  `default-src 'self'; script-src 'self' 'unsafe-inline' 'unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self';`
- `'unsafe-inline'` and `'unsafe-eval'` are Gradio compatibility exceptions.

## External Services

- Firebase receives authentication identity data only: email/password during
  signup/login, UID, and display name. Transcript content is not sent to
  Firebase.
- Gemini/Google GenAI and Hugging Face Inference are disabled in IQS mode at
  startup and backend resolution.
- Ollama is treated as local-only when bound to loopback.
- NLLB, faster-whisper, and transformers run locally with pinned model
  revisions.

## Logging And Operations

- `LECTURE_LOG_DIR` is mandatory in IQS mode.
- Watchdog log: `LECTURE_LOG_DIR\watchdog.log`, rotating 50 MB with 5 backups.
- App launch logs: `LECTURE_LOG_DIR\app-YYYYMMDD-HHMMSS.log`, latest 10 kept.
- Retention logs: `LECTURE_LOG_DIR\retention-YYYYMMDD.log`.
- Logs redact Bearer tokens, assignment-style secret fields, Google API keys,
  Hugging Face tokens, public tunnel URLs, and token-shaped long strings in
  secret-bearing lines.
- Watchdog preflight validates imports and unsafe env state before relaunch.
- Watchdog stops after five failed restarts inside 30 minutes.

## Locked Dependencies & Audit (Phase 7)

- Date: 2026-04-29.
- Conda environment path: `F:\conda_envs\catalan-lecture`.
- Python version: 3.12.13 (conda-forge).
- Lock files: `requirements-lock.txt` and `environment.yml` at the project root.
- Audit command: `python -m pip_audit --progress-spinner=off`.
- Audit result after upgrades: 1 known vulnerability remains, `pip 26.0.1`
  with `CVE-2026-3219`; no fix was available at audit time. Mitigation:
  install only from the pinned lock files and trusted package indexes.
- Packages upgraded for CVE remediation: `cryptography 46.0.6 -> 47.0.0`,
  `lxml 6.0.2 -> 6.1.0`, `pillow 12.1.1 -> 12.2.0`,
  `pygments 2.19.2 -> 2.20.0`, `python-multipart 0.0.22 -> 0.0.27`,
  and `setuptools 70.2.0 -> 81.0.0`.
- PyPI-skipped packages: `torch`, `torchaudio`, and `torchvision`. The CUDA
  12.8 wheels are installed from the PyTorch CUDA index, not PyPI.

## Pinned Model Revisions (Phase 7)

Resolved on 2026-04-29 with `huggingface_hub.HfApi.model_info()`:

| Model ID | Revision SHA |
|---|---|
| `projecte-aina/whisper-large-v3-ca-3catparla` | `6e07d3a073b793fbbde227c11bc25d4bfb45e316` |
| `projecte-aina/faster-whisper-large-v3-ca-3catparla` | `917dc2d69186d352bd179e15c60260778032a823` |
| `Systran/faster-whisper-large-v3` | `edaa852ec7e145841d8ffdb056a99866b5f0a478` |
| `facebook/nllb-200-distilled-600M` | `f8d333a098d19b4fd9a8b18f94170487ad3f821d` |

## Re-audit Procedure

From a fresh terminal in the project root:

```bat
cd /d "G:\My Drive\PythonCode\TranslationProject"
"F:\conda_envs\catalan-lecture\python.exe" -m pip check
"F:\conda_envs\catalan-lecture\python.exe" -m pip_audit --progress-spinner=off
```

For a lock-file-oriented check:

```bat
"F:\conda_envs\catalan-lecture\python.exe" -m pip_audit -r requirements-lock.txt --progress-spinner=off
```
