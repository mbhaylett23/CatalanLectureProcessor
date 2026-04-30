# Security Remediation TODO

Goal: make the Catalan Lecture Processor defensible enough for IQS IT review.
Current verdict: NOT READY.

This is the implementation checklist. Do not send the project to IQS IT until
all MUST-FIX items are complete, tested, documented, and independently
re-audited.

## Canonical Decisions

Use these names and thresholds everywhere. Do not introduce aliases.

- Production/IQS profile flag: `IQS_MODE=1`
- Output directory env var: `LECTURE_OUTPUT_DIR`
- Log directory env var: `LECTURE_LOG_DIR`
- Optional non-IQS JSON auth file env var: `AUTH_USERS_FILE`
- Output retention target: 30 days
- Queue target: `max_size=10`, `default_concurrency_limit=1`
- Minimum password length: 12
- Minimum password hash iterations: 600000
- Maximum failed login attempts per window: 10
- Minimum login lockout: 300 seconds
- App bind in IQS mode: `127.0.0.1:7860`
- External exposure in IQS mode: reverse proxy on 443 with TLS, campus/VPN only

## Gating Tiers

MUST-FIX before IQS handoff:
- Phases 0-7 in full.
- Phase 8 service, logging, service-account, and proxy basics.
- Phase 9 IQS docs and stale-doc cleanup.
- Phase 10 tests covering every MUST-FIX behavior.

SHOULD-FIX before or immediately after handoff:
- Persistent rate-limit counters if reverse-proxy throttling is not sufficient.
- Strict CSP beyond Gradio's practical limits.
- Backup/restore drill for auth/config state after the documented backup path
  exists.
- Coded output-retention janitor can follow only if the manual retention process
  has a named owner, recurring schedule, and logged checklist before handoff.

NICE-TO-HAVE:
- More granular CSP without `'unsafe-inline'` if Gradio allows it.
- Advanced SIEM/log shipping integration beyond IT's minimum.

## Phase 0 - Emergency Cleanup And Handoff Artifacts

- [x] Delete `share_url.txt` from the workspace.
  - Done when no `share_url.txt` exists in the project root.
  - Add `share_url.txt` to `.gitignore`.

- [x] Delete or move `watchdog.log` out of the repo.
  - Done when no runtime logs live beside source code.
  - Add `watchdog.log` and `*.log` to `.gitignore`, or route logs only to
    `LECTURE_LOG_DIR`.

- [x] Remove local credential material from the source tree.
  - Delete `testuser` from `auth/users.json`.
  - Rotate/remove `joana.buisel` from JSON auth.
  - Do not preserve password hashes in the repo or synced project tree.
  - Current state: repo-local `auth/` directory deleted; Firebase is the only
    intended user-auth source for IQS.

- [ ] Move real outputs/data out of the code checkout.
  - Move `outputs/`, input media, generated ZIP/PDF/PPTX files, and sample
    lecture data out of `G:\My Drive\PythonCode\TranslationProject`.
  - Done when the code checkout contains code/docs/tests only.
  - Current state: `outputs/` moved to `C:\LectureProcessor\outputs`; root
    media/ZIP/PDF sample artifacts still need relocation.

- [x] Remove Google Drive `desktop.ini` pollution from Git internals.
  - Delete `.git/refs/**/desktop.ini`.
  - Confirm `git fetch --prune` and `git log --all` no longer fail.
  - Do not deploy from a checkout whose `.git` directory is managed by a sync
    tool that writes metadata files.

- [x] Create initial `IQS_HOSTING.md` and IT runbook skeleton before coding.
  - Include approved target architecture, expected ports, auth mode, storage
    paths, log paths, reverse proxy, TLS, backup/retention, update, rollback.
  - This is a hard gate because IT reads docs before code.

- [x] Add a deployable-package debris check.
  - Fresh package/branch must contain no `share_url.txt`, `auth/users.json`,
    `outputs/`, `*.log`, personal credentials, or `.git/refs/**/desktop.ini`.

## Phase 1 - Fail-Closed Configuration

- [x] Add explicit `IQS_MODE=1` production profile.
  - Done when unsafe flags and missing production env vars are refused at
    startup with clear `RuntimeError` messages.
  - Current state: `validate_runtime_security_config()` enforces IQS mode
    startup requirements before Gradio launch.

- [x] Refuse startup in IQS mode if `ENABLE_PUBLIC_SHARE=1`.
  - Public Gradio tunnels are not an IQS hosting model.

- [x] Refuse startup in IQS mode if `ALLOW_INSECURE_NO_AUTH=1`.
  - Also refuse any `ALLOW_INSECURE_NO_AUTH=1` startup unless
    `LECTURE_PROCESSOR_BIND` is `127.0.0.1` or `localhost`.

- [x] Refuse startup in IQS mode if `ENABLE_SELF_SIGNUP=1`.
  - Canonical requirement: self-signup is off in IQS mode.
  - Any future self-signup must require email verification and per-IP throttling.

- [x] Refuse startup in IQS mode if `ENABLE_LOCAL_JSON_AUTH=1`.
  - Preferred production auth is institutional SSO or verified Firebase.

- [x] Remove personal Gmail from `_DEFAULT_ALLOWED_EMAILS`.
  - Code must not ship personal accounts in production defaults.
  - Current state: `_DEFAULT_ALLOWED_EMAILS` is empty; real user allowlists must
    come from environment or institutional group config.

- [x] Require explicit `ALLOWED_EMAILS` in IQS mode.
  - Startup fails when `IQS_MODE=1` and `ALLOWED_EMAILS` is missing.
  - Future institutional group config can replace this only when the code
    implements and tests that path.
  - Normalize all allowlist entries to lowercase.

- [x] Clamp unsafe environment knobs.
  - Fail startup if `MIN_PASSWORD_LENGTH < 12`.
  - Fail startup if `PASSWORD_HASH_ITERATIONS < 600000`.
  - Fail startup if `LOGIN_RATE_LIMIT_ATTEMPTS > 10`.
  - Fail startup if `LOGIN_LOCKOUT_SECONDS < 300`.

## Phase 2 - Authentication And Identity

- [x] Kill JSON auth for IQS deployment.
  - IQS mode refuses JSON auth entirely.
  - `AUTH_USERS_FILE` is only for development/emergency non-IQS mode.
  - If JSON auth exists outside IQS, it must live outside the repo with locked
    filesystem ACLs.
  - Current state: IQS mode refuses JSON auth, and local JSON writes require
    explicit `AUTH_USERS_FILE`; service-account ACL verification remains in
    Phase 8.

- [x] Reject JSON user records without explicit `iterations`.
  - Do not silently fall back to 100000 iterations for active users.
  - Missing `iterations` is an error, not a migration path.

- [x] Enforce allowlist consistently.
  - Non-email JSON usernames must not bypass allowlist policy.

- [x] Keep Firebase self-signup disabled for IQS.
  - This is the same canonical requirement as Phase 1; Phase 2 covers identity
    behavior if it is ever enabled outside IQS.
  - If self-signup is enabled in non-IQS mode, login must reject Firebase ID
    tokens whose `email_verified` claim is not `true`.
  - `/signup` must have per-IP throttling.
  - Current state: IQS mode blocks self-signup, Firebase login checks the ID
    token `email_verified` claim, and `/signup` is throttled per client IP
    when enabled outside IQS mode.

- [x] Add stronger login throttling.
  - Keep per-username throttling.
  - Add reverse-proxy IP throttling as the IQS baseline.
  - Add app-side per-IP/global throttling or SQLite-backed counters if the
    proxy cannot enforce it reliably.
  - Current state: app-side per-username throttling remains in `core/auth.py`;
    the IQS reverse-proxy IP throttling baseline is documented in
    `IQS_HOSTING.md` and `IQS_IT_RUNBOOK.md`.

- [x] Add Firebase user-cache TTL/invalidation.
  - `_FIREBASE_USER_CACHE` must not be unbounded forever.
  - Cache entries need a TTL or explicit invalidation path after user changes.

- [x] Remove `manage_users.py --password`.
  - Force interactive `getpass`.
  - If non-interactive admin use is unavoidable, accept a protected file path,
    not a command-line password.

## Phase 3 - File Access And Download Authorization

- [x] Remove `allowed_paths=[OUTPUT_DIR]` from `run_desktop.py`.
  - Done when Gradio is no longer authorized to serve the entire output tree.

- [x] Replace history downloads with owner-checked downloads.
  - A user can only download files under their own storage ID.
  - Use `resolve_path_within`.
  - Add tests proving user A cannot download user B's file.
  - Do not assume Gradio auth state is automatically available to plain FastAPI
    routes; make auth/session ownership explicit and testable.
  - Current state: history downloads are resolved from server-side row state in
    `core.history` and returned to Gradio file components only for the
    authenticated user's storage ID; no unauthenticated FastAPI download route
    was added.

- [x] Make history functions reject anonymous users.
  - `_get_user_history("")` returns nothing or raises.
  - `_resolve_history_selection("", row_idx)` refuses the request.
  - No code path falls back to listing `OUTPUT_DIR`.
  - Upload collision checks and pipeline output writes also reject anonymous
    users instead of falling back to `OUTPUT_DIR`.

- [x] Move `OUTPUT_DIR` outside the Google Drive source tree.
  - Use exactly `LECTURE_OUTPUT_DIR`.
  - In IQS mode, startup fails if `LECTURE_OUTPUT_DIR` is unset.
  - Current state: `core.paths.get_output_dir()` honors `LECTURE_OUTPUT_DIR`;
    IQS mode already refuses startup without it.

- [x] Add output retention policy.
  - Retention is 30 days.
  - `IQS_HOSTING.md` and the IT runbook document it.
  - Done when either a coded janitor exists before handoff, or the manual
    retention process has a named owner, recurring calendar mechanism, and
    logged execution checklist.
  - Current state: `core/retention.py` implements the 30-day janitor,
    `scripts/run_retention.py` is ready for Task Scheduler, and the owner is
    recorded as TBD by IT in the runbook.

## Phase 4 - Upload And DoS Controls

- [x] Set Gradio `max_file_size`.
  - Use `MAX_AUDIO_FILE_SIZE_MB`.
  - `app.launch()` must receive a value derived from that setting.

- [x] Validate uploads before copying.
  - In `core/pipeline.py`, call `_validate_audio(audio_path)` before
    `shutil.copy2`.
  - Tests must prove validation runs before copy.

- [x] Reject upload paths outside the expected Gradio upload temp directory.
  - Resolve the incoming `audio_path` against the configured upload/temp base.
  - Refuse `..` segments, symlink escapes, and paths outside that base before
    any copy occurs.
  - Current state: upload paths must resolve under `LECTURE_UPLOAD_TMP_DIR`,
    `GRADIO_TEMP_DIR`, or the system temp directory.

- [x] Add audio content validation.
  - Extension-only validation is not enough.
  - Add MIME/magic-byte probing and/or `ffprobe` validation.
  - Reject files that are not real supported audio.

- [x] Add duration limit.
  - Set and document a maximum lecture duration.
  - Refuse absurdly long media before transcription.
  - Current state: default limit is 180 minutes; WAV is checked with stdlib,
    other formats use `ffprobe` when available and fail closed in IQS mode if
    duration cannot be determined.

- [x] Add bounded queue.
  - Use `app.queue(max_size=10, default_concurrency_limit=1)` or equivalent.

- [x] Add per-user job lock.
  - A user cannot submit multiple expensive jobs at once.
  - UX: reject duplicate submissions with `gr.Error("Existing job in progress")`.

- [x] Handle empty or colliding sanitized filenames.
  - If `safe_name` is empty after sanitization, append `secrets.token_hex(4)`.
  - On same-day folder collision, append a unique suffix instead of overwriting.

- [x] Add reverse-proxy controls to `IQS_HOSTING.md`.
  - Body size cap.
  - IP rate limits.
  - Request timeout policy.

## Phase 5 - Remove Fragile UI/Middleware Hacks

- [x] Delete the ASGI body-rewriting middleware in `run_desktop.py`.
  - Remove the `build_middleware_stack` patch.
  - Do not inject scripts into Gradio's `/` response.
  - Current state: Gradio is mounted at `/app`; no response body rewriting,
    `signup-btn.js`, or ghost-loader injection remains.

- [x] Replace login/signup routing cleanly.
  - Use a clear `/welcome` route or a controlled mounted FastAPI app.
  - Register middleware before the app starts serving.
  - Do not mutate middleware stacks after launch.
  - Add a first-request header test so middleware ordering is not only verified
    after warm-up.
  - Current state: the outer FastAPI app registers middleware and routes before
    `gr.mount_gradio_app(..., path="/app", ...)`; root redirects to `/welcome`
    when self-signup is enabled and `/app` otherwise.

- [x] Add security headers in a stable lifecycle.
  - Add tests proving headers appear on:
    - login/welcome HTML
    - authenticated app/API route
    - owner-checked download route
  - Current state: lifecycle tests assert headers on first request, `/welcome`,
    mounted `/app` routes, and `/downloads/...` success/403 responses.

- [x] Define cookie/session policy.
  - Document expected cookie attributes in `IQS_HOSTING.md`.
  - Target: `HttpOnly`, `Secure`, and `SameSite=Lax` or `SameSite=Strict`
    where the framework/proxy allows it.
  - Done when a runtime test asserts the cookie attributes, or the IT runbook
    includes a manual smoke step that gates every release and records sign-off.
  - Current state: outbound middleware rewrites `Set-Cookie` headers to enforce
    `HttpOnly` and `SameSite=Lax`, with `Secure` in IQS or non-loopback binds.

- [x] Define CSP stance.
  - Either implement a CSP string or document the exact Gradio-imposed
    exception in `IQS_HOSTING.md`.
  - If `'unsafe-inline'` is required, say so explicitly and explain why.
  - Current state: runtime CSP is implemented and documented with Gradio
    compatibility notes for `'unsafe-inline'` and `'unsafe-eval'`.

## Phase 6 - External Service And Privacy Controls

- [x] Add local-only behavior under `IQS_MODE=1`.
  - Refuse startup if `GOOGLE_GENAI_API_KEY`, `GEMINI_API_KEY`, or `HF_TOKEN`
    is set in IQS mode.
  - Hide/remove the user Gemini API key field in IQS mode.
  - Current state: startup also refuses `HUGGINGFACE_API_KEY` and
    `OPENAI_API_KEY`; backend resolution in translator/cleaner/summarizer
    refuses Gemini/HF in IQS mode, and the Gemini textbox is not rendered.

- [x] Document data-processing behavior in `IQS_HOSTING.md`.
  - Firebase.
  - Gemini / Google GenAI.
  - Hugging Face.
  - Ollama.
  - Whether transcript content leaves the host.
  - Current state: `Data Flow & External Services` includes an IQS-mode table
    and service-specific notes with code references.

- [x] Add log redaction rules.
  - Do not log secrets, API keys, auth tokens, `gradio.live` URLs, full
    sensitive request paths, or transcript content.
  - Add at least one automated test that sets a fake Gemini/API key, exercises
    a logging path, and asserts the key string does not appear in captured logs.
  - Current state: Phase 8 redaction helper is covered by pure-function tests
    and a watchdog logger file-output test with fake Gemini/HF/Bearer/password
    patterns.

## Phase 7 - Runtime Environment And Supply Chain

- [x] Rebuild `catalan-lecture` on this computer.
  - Install all required runtime dependencies.
  - Confirm imports for `gradio`, `fastapi`, `firebase_admin`, `google.genai`,
    `pptx`, `torch`, `transformers`, and `faster_whisper`.
  - Current state: rebuild was skipped because the existing
    `F:\conda_envs\catalan-lecture` env was validated, patched, and locked.

- [x] Fix `pip check`.
  - Current known issue: `python-docx 1.2.0 requires lxml`.
  - Current state: `pip check` was already clean after the patched env was
    validated.

- [ ] Run the full test suite in the rebuilt env.
  - Done when `pytest -q` passes.

- [ ] Run startup smoke tests.
  - Auth missing fails closed.
  - IQS mode with unsafe flags fails closed.
  - Approved local/auth config starts.

- [x] Create lock artifacts.
  - `environment.yml` from the audited env.
  - Exact `requirements-lock.txt` or equivalent.
  - No lower-bound-only production dependency list.
  - Gradio must be explicitly pinned because auth/file-serving behavior is part
    of the security boundary.
  - Current state: `environment.yml`, `requirements-lock.txt`, and exact direct
    pins in `requirements.txt` are present.

- [x] Pin model revisions.
  - Pass `revision="<commit-sha>"` to every `from_pretrained` call.
  - Record model IDs and revision SHAs in `SECURITY_HARDENING.md`.
  - Current state: Hugging Face model IDs are pinned through
    `core.config.MODEL_REVISIONS`; faster-whisper loads resolved pinned
    snapshots and NLLB `from_pretrained` calls pass the revision.

- [x] Run dependency audit on locked requirements.
  - Run `pip-audit` against `requirements-lock.txt` or the locked equivalent.
  - Record date, command, and result in `SECURITY_HARDENING.md`.
  - Current state: audit result is documented with one remaining no-fix
    `pip 26.0.1` CVE mitigated by pinned lockfile installs.

## Phase 8 - Windows Service / Operations

- [x] Fix or replace `start_on_boot.bat`.
  - Remove hardcoded `C:\Users\mbruy\...`.
  - Do not reference any specific Windows user profile path.
  - Use a real service manager or Task Scheduler entry with explicit env.
  - Current state: script uses `%~dp0`, resolves conda via PATH or
    `%USERPROFILE%`, refuses unsafe IQS flags, and documents Task Scheduler
    usage instead of Startup folder shortcuts.

- [x] Add watchdog preflight checks.
  - Watchdog refuses to relaunch if the target env cannot import `gradio`.
  - Watchdog refuses to relaunch with unsafe env flags in IQS mode.
  - Watchdog does not blindly preserve `ALLOW_INSECURE_NO_AUTH`,
    `ENABLE_PUBLIC_SHARE`, or other dangerous inherited flags.
  - Current state: every relaunch path runs preflight first; IQS launch env is
    allowlisted and unsafe inherited flags are refused before `start_server`.

- [x] Fix `watchdog.py` logging.
  - Do not suppress stdout/stderr into `DEVNULL`.
  - Write logs to `LECTURE_LOG_DIR`, not the project root.
  - In IQS mode, startup fails if `LECTURE_LOG_DIR` is unset.
  - Rotate logs.
  - Apply log redaction rules from Phase 6.
  - Current state: watchdog uses rotating `LECTURE_LOG_DIR/watchdog.log`, app
    launch logs go to `app-YYYYMMDD-HHMMSS.log`, log output is redacted, and
    restart backoff stops after 5 failed restarts in 30 minutes.

- [ ] Create and verify the service account.
  - Least privilege.
  - No admin rights.
  - ACLs verified by listing permissions for code, output, model cache, logs,
    and any non-IQS `AUTH_USERS_FILE` location if it exists.

- [ ] Define firewall/reverse-proxy posture.
  - App binds to `127.0.0.1:7860`.
  - Caddy/Nginx or IT-approved reverse proxy fronts on 443 with TLS.
  - Cert source is documented.
  - Access is campus/VPN-only.

- [ ] Define backup/restore for auth/config state.
  - If Firebase is used, document where identity state lives and who owns it.
  - If any local config/auth state exists, document backup and restore.

## Phase 9 - Documentation Cleanup

- [x] Archive stale docs.
  - Move old public-tunnel/F-drive/Colab-era docs into `docs/historical/` or
    clearly mark them obsolete.
  - Phase 0 pulled forward the three docs that contained live public-tunnel
    guidance: `GUIDE_FOR_STUDENTS.md`, `COLAB_TROUBLESHOOTING.md`, and
    `LOCAL_HOSTING_GUIDE.md`. Continue Phase 9 by reviewing the remaining docs.
  - Current state: stale root docs are bannered and moved to
    `docs/historical/`; audit records are dated under `docs/audits/`.

- [x] Write current `IQS_HOSTING.md`.
  - No `gradio.live`.
  - No F-drive assumptions.
  - No personal machine username assumptions.
  - One approved deployment path only.
  - Includes data-flow section from Phase 6.
  - Current state: hosting guide describes only loopback FastAPI/Gradio behind
    IQS TLS reverse proxy with current data-flow, cookie, CSP, middleware, and
    retention sections.

- [x] Complete the one-page IT runbook.
  - Port.
  - Bind address.
  - Reverse proxy.
  - TLS/cert source.
  - Auth mode.
  - Env vars.
  - Storage paths.
  - Logs.
  - Backup/retention.
  - Restart/update/rollback.
  - Current state: `IQS_IT_RUNBOOK.md` includes env vars, proxy examples,
    storage/ACLs, logs, scheduled retention, restart/update/rollback, and
    backup/restore ownership placeholders.

- [x] Update `SECURITY_HARDENING.md`.
  - Must match code, not aspirations.
  - Include 600000 iteration floor.
  - Include mandatory `ALLOWED_EMAILS` or group config in IQS mode.
  - Include no broad `allowed_paths`.
  - Include final IQS-mode flag list.
  - Include latest locked dependency audit command/date/result.
  - Current state: file now carries the 2026-04-29 IQS handoff status,
    current env policy, auth/storage/header/logging posture, Phase 7 audit,
    and pinned model revisions.

## Phase 10 - Regression Tests To Add

Each test references the implementation phase it validates.

- [x] [P1] Startup refuses `ALLOW_INSECURE_NO_AUTH=1` with `LECTURE_PROCESSOR_BIND=0.0.0.0`.
- [x] [P1] Startup refuses `ENABLE_PUBLIC_SHARE=1` in IQS mode.
- [x] [P1] Startup refuses `ENABLE_SELF_SIGNUP=1` in IQS mode.
- [x] [P1] Startup refuses JSON auth in IQS mode.
- [x] [P1] Missing `ALLOWED_EMAILS` is refused in IQS mode.
- [x] [P1] `_DEFAULT_ALLOWED_EMAILS` does not contain personal Gmail.
- [x] [P1] `ALLOWED_EMAILS` comparison is lowercase-normalized.
- [x] [P1] Unsafe password/rate-limit environment knobs are refused.
- [x] [P2] Local JSON auth requires explicit `AUTH_USERS_FILE`.
- [x] [P2] JSON usernames without `@` do not bypass allowlist.
- [x] [P2] Legacy JSON auth records without `iterations` are rejected.
- [x] [P2] Firebase login rejects ID tokens whose `email_verified` claim is not `true`.
- [x] [P2] Firebase user-cache entries expire by TTL.
- [x] [P2] `manage_users.py add/reset` rejects `--password` or no longer exposes it.
- [x] [P2] `/signup` endpoint is per-IP rate limited when self-signup is enabled.
  - Covered by `tests/test_signup_throttling.py`; uses in-process FastAPI
    `TestClient` and direct throttle helper tests.
- [x] [P3] `_get_user_history("")` does not list `OUTPUT_DIR`.
- [x] [P3] `_resolve_history_selection("", row_idx)` refuses.
- [x] [P3] `run_desktop.py` does not pass broad `allowed_paths=[OUTPUT_DIR]`.
- [x] [P3] User A cannot download User B's output.
- [x] [P3] Upload collision checks reject anonymous users before probing `OUTPUT_DIR`.
- [x] [P3] Pipeline output writes reject anonymous users before writing under `OUTPUT_DIR`.
- [x] [P3] `IQS_MODE=1` refuses startup if `LECTURE_OUTPUT_DIR` is unset.
- [x] [P3] Output retention janitor prunes only dated per-user lecture folders.
  - Covered by `tests/test_retention.py`; pure filesystem unit tests with
    `tmp_path`, no server launch.
- [x] [P8] `IQS_MODE=1` refuses startup if `LECTURE_LOG_DIR` is unset.
- [x] [P4] `app.launch` receives `max_file_size` derived from `MAX_AUDIO_FILE_SIZE_MB`.
- [x] [P4] Upload size validation happens before file copy.
- [x] [P4] Pipeline rejects an `audio_path` containing `..` segments before copy.
- [x] [P4] Unsupported magic bytes are rejected even with allowed extension.
- [x] [P4] Empty sanitized filename gets a unique safe output folder.
- [x] [P4] Same-day folder collision gets a unique suffix rather than overwrite.
- [x] [P4] Per-user job lock refuses duplicate concurrent jobs.
- [x] [P5] Security headers appear on login/welcome HTML.
  - Covered by `tests/test_security_headers_lifecycle.py`.
- [x] [P5] Security headers appear on authenticated app/API route.
  - Covered by mounted `/app` and `/app/api/ping` lifecycle tests.
- [x] [P5] Security headers appear on owner-checked download route.
  - Covered on `/downloads/...` success and 403 responses.
- [x] [P5] Security headers appear on the first request after startup.
  - Covered by the first-request `/welcome` lifecycle test.
- [x] [P5] Session cookie attributes are `HttpOnly` and `Secure`; if Gradio or
      the proxy prevents an automated assertion, the IT runbook has a manual
      release-gating smoke step with recorded sign-off.
  - Current state: automated tests assert `HttpOnly` and `SameSite=Lax` on all
    observed cookies, plus `Secure` when `IQS_MODE=1`.
- [x] [P6] `IQS_MODE=1` refuses Gemini/HF env vars.
  - Covered by `tests/test_iqs_external_keys.py` for Google GenAI, Gemini,
    HF, Hugging Face, and OpenAI key env vars.
- [x] [P6] `IQS_MODE=1` removes the Gemini API key textbox from the UI.
  - Covered by `tests/test_ui_iqs_mode.py`; IQS uses `gr.State("")` instead of
    rendering `elem_id="gemini-api-key"`.
- [x] [P6] Fake API keys are redacted from captured log output.
  - Covered by `tests/test_log_redaction.py` using watchdog file logging and
    real-shaped Gemini/HF/Bearer/password patterns.
- [ ] [P7] `pip-audit` on locked requirements exits 0.
  - Current state: dependency audit is documented, but this remains unchecked
    because `pip 26.0.1` has one no-fix CVE at audit time.
- [x] [P8] Watchdog refuses to relaunch if target env import preflight fails.
  - Covered by `tests/test_watchdog_preflight.py`; preflight is required before
    `start_server` is called.
- [x] [P8] Watchdog logs to `LECTURE_LOG_DIR`, not the project root.
  - Covered by `validate_log_dir` fallback/IQS tests and watchdog log-location
    docs; app output is captured to per-launch log files.
- [x] [P8] `start_on_boot.bat` does not reference `mbruy` or any specific
      Windows user profile path.
  - Covered by `tests/test_start_on_boot.py`; script uses `%USERPROFILE%` and
    `%~dp0`.
- [ ] [P0/P7] Fresh deployable package contains no `share_url.txt`,
      `auth/users.json`, `outputs/`, `*.log`, personal credentials, or
      `.git/refs/**/desktop.ini`.

## Final Gate Before IQS

- [ ] All MUST-FIX phases complete.
- [ ] Tests pass in the real `catalan-lecture` env.
- [ ] Startup smoke tests pass.
- [x] Docs describe only the approved deployment.
- [ ] Deployable package is built from a clean branch.
- [ ] No real user data, credentials, public URLs, runtime logs, or personal
      account identifiers remain in the code checkout or deployable package.
- [ ] Independent re-audit completed after fixes.
