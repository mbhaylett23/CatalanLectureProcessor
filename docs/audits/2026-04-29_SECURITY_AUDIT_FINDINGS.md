# Security Audit Findings

Date: 2026-04-24
Scope: local IQS hosting readiness for the Catalan Lecture Processor.
Verdict: NOT READY.

This is intentionally hostile. The goal is to remove every easy reason for IT
to reject the project.

## Blockers

### 1. Cross-user output exposure through Gradio file serving
- Severity: Critical
- Evidence: `run_desktop.py` launches Gradio with `allowed_paths=[OUTPUT_DIR]`.
- Problem: The app UI resolves history rows server-side per user, but Gradio is
  also told that the entire `outputs/` tree is safe to serve. A logged-in user
  who can guess or obtain another output path may be able to request it through
  Gradio's file endpoint instead of the history UI.
- Impact: Transcript, translation, summary, and slide leakage between users.
- Required fix: Remove broad `allowed_paths`. Serve downloads through a
  custom authenticated endpoint that checks `request.username` against the
  requested file, or only return files from a per-request Gradio temp/cache
  location that cannot enumerate other users.

### 2. Self-signup can allow account squatting
- Severity: Critical
- Evidence: `core/auth.py::signup_user` creates Firebase accounts through the
  public REST API when `ENABLE_SELF_SIGNUP=1`; login does not require a verified
  email claim.
- Problem: If self-signup is enabled, anyone can attempt to register an
  allowlisted email address before the real owner does. Possession of the email
  inbox is not proven by this app.
- Impact: Unauthorized access as an allowlisted user.
- Required fix: Disable self-signup for IQS, provision users through an admin
  flow, or move to institutional SSO / Firebase email verification and reject
  unverified accounts at login.

### 3. Upload limits happen too late
- Severity: High
- Evidence: `run_desktop.py` does not set Gradio `max_file_size`;
  `core/pipeline.py` copies the uploaded file before `_validate_audio`.
- Problem: Oversized files can hit Gradio, the disk, and local temp storage
  before app validation rejects them.
- Impact: Disk exhaustion, CPU/GPU abuse, denial of service.
- Required fix: Set Gradio `max_file_size`, reverse-proxy body limits, and
  validate file size before copying into the processing directory.

### 4. No queue or concurrency control for expensive GPU/CPU work
- Severity: High
- Evidence: `create_app()` does not call `app.queue(...)`; launch uses Gradio
  defaults.
- Problem: Multiple authenticated users can submit expensive jobs without an
  explicit queue size, per-user quota, or concurrency cap.
- Impact: Denial of service, GPU memory exhaustion, unbounded wait times.
- Required fix: Enable a bounded queue, set concurrency to 1 or another tested
  value, add per-user/IP job throttling, and enforce reverse-proxy rate limits.

### 5. Target runtime environment is not reproducible
- Severity: High
- Evidence: `LOCAL_HOSTING_GUIDE.md` documents `F:\conda_envs\catalan-lecture`,
  but that path does not exist on this computer. The current
  `C:\Users\Michael\.conda\envs\catalan-lecture` env is missing app
  dependencies such as Gradio/FastAPI/Firebase/Google GenAI and `python-pptx`.
  `pip check` reports `python-docx 1.2.0 requires lxml, which is not installed`.
- Problem: IT cannot validate a deployment that cannot be rebuilt or tested.
- Impact: Failed handoff, broken service, inconsistent behavior.
- Required fix: Build a clean env on this machine, export a locked environment
  file, and run the full test suite plus a real launch test from that env.

## High-Risk Findings

### 6. Gradio public tunnel remains a documented workflow
- Severity: High
- Evidence: `LOCAL_HOSTING_GUIDE.md` still tells the operator to send a
  `gradio.live` public URL to students; `share_url.txt` contains a public URL.
- Problem: A public third-party tunnel is not an internal IQS hosting model.
- Impact: Loss of network control and likely IT rejection.
- Required fix: For IQS mode, hard-disable public sharing and remove
  `share_url.txt`; document only VPN/reverse-proxy access.

### 7. Local JSON auth file lives in the synced project tree
- Severity: High
- Evidence: `core/auth.py` hardcodes `auth/users.json`; `SECURITY_HARDENING.md`
  says this file should live outside the synced project tree.
- Problem: Password hashes and salts are stored under Google Drive unless
  manually protected. There is no ACL setup, atomic write, or lock.
- Impact: Credential material leakage or corruption.
- Required fix: Add `AUTH_USERS_FILE` or similar, default it outside the repo,
  lock file ACLs to the service account, and use atomic writes.

### 8. Development bypass can bind to the network
- Severity: High
- Evidence: `ALLOW_INSECURE_NO_AUTH=1` disables auth; `LECTURE_PROCESSOR_BIND`
  can be set to `0.0.0.0`.
- Problem: The app blocks public Gradio sharing without auth, but does not block
  no-auth LAN exposure.
- Impact: Anyone on the reachable network can upload and download.
- Required fix: Refuse startup when `ALLOW_INSECURE_NO_AUTH=1` and bind is not
  loopback.

### 9. External AI services can receive lecture content
- Severity: High
- Evidence: Gemini and Hugging Face paths exist in `core/translator.py`,
  `core/cleaner.py`, and `core/summarizer.py`; the UI supports a Gemini key.
- Problem: Lecture transcripts can leave IQS infrastructure. This is a data
  processing issue, not just a feature flag.
- Impact: Privacy/compliance rejection if no DPA and policy approval exists.
- Required fix: Define an IQS-approved mode: local-only by default, or approved
  Google/Firebase contracts with clear user notice and logging.

### 10. Model and dependency supply chain is loose
- Severity: High
- Evidence: `requirements.txt` uses lower bounds, not exact pins; Hugging Face
  models are loaded by name without pinned revisions or hashes.
- Problem: Rebuilding later can pull different code/packages/model weights.
- Impact: Non-reproducible behavior and supply-chain risk.
- Required fix: Pin package versions, export hashes/lockfiles, pin model
  revisions, and pre-cache models in an approved location.

## Medium-Risk Findings

### 11. Login brute-force controls are local and weak
- Severity: Medium
- Evidence: failed login tracking is an in-memory dict keyed by username.
- Problem: It resets on restart, is not shared between processes, has no IP or
  global throttle, and can be bypassed by username cycling.
- Required fix: Use reverse-proxy/IP rate limits plus persistent app-side
  throttling, or delegate auth to institutional SSO.

### 12. Password/security knobs can be weakened by environment variables
- Severity: Medium
- Evidence: `MIN_PASSWORD_LENGTH`, `PASSWORD_HASH_ITERATIONS`, and login limits
  are parsed directly from env with no lower bounds.
- Problem: A bad deployment can silently lower the policy.
- Required fix: Clamp minimum accepted values and log/fail on unsafe values.

### 13. File type validation is extension-only
- Severity: Medium
- Evidence: `_validate_audio` accepts based on filename extension.
- Problem: Malformed or disguised files still reach audio/media parsing stacks.
- Required fix: Use magic-byte/media probing, reject suspicious containers, and
  keep ffmpeg/media tooling patched and sandboxed where possible.

### 14. Output retention has no policy
- Severity: Medium
- Evidence: processed outputs stay under `outputs/` indefinitely.
- Problem: Transcript and slide history accumulates sensitive data.
- Required fix: Define retention, cleanup jobs, backup policy, and user-visible
  data deletion expectations.

### 15. Logs and local artifacts are not controlled
- Severity: Medium
- Evidence: `watchdog.log` and `share_url.txt` are present in the project root;
  logs may contain URLs, usernames, errors, and operational detail.
- Problem: These are easy to sync, share, or commit accidentally.
- Required fix: Add them to `.gitignore`, move logs outside the repo, rotate
  logs, and scrub tokens/URLs.

### 16. No explicit CSRF or hardened cookie/session policy
- Severity: Medium
- Evidence: custom `/signup` form has no CSRF token; session behavior depends
  on Gradio defaults.
- Problem: IT reviewers may object to relying on framework defaults for auth
  cookies and form actions.
- Required fix: Prefer SSO/reverse-proxy auth. If forms remain, add CSRF
  protection and document cookie settings.

### 17. No Content Security Policy
- Severity: Medium
- Evidence: security middleware sets basic headers but not CSP; pages include
  inline scripts.
- Problem: XSS impact is larger than necessary.
- Required fix: Remove inline scripts or add nonce-based CSP; at minimum define
  a restrictive CSP compatible with Gradio.

### 18. Old docs still recommend insecure or obsolete deployment paths
- Severity: Medium
- Evidence: `LOCAL_HOSTING_GUIDE.md`, `TODO_CODEX_HANDOFF.md`, and older docs
  still describe public share links, old F-drive env paths, weak password
  examples, and pre-hardening auth behavior.
- Problem: IT reads docs as part of the product. Contradictory docs look like
  poor engineering discipline.
- Required fix: Update or archive stale docs before handoff.

### 19. Repo and workspace contain user data next to code
- Severity: Medium
- Evidence: local root contains audio/video/zip/pdf files and `outputs/`.
- Problem: The app, tests, and deployment live beside real content. This
  increases accidental serving, backup, or commit risk.
- Required fix: Move input/output/data outside the code checkout.

### 20. Watchdog can restart an unsafe configuration
- Severity: Medium
- Evidence: `watchdog.py` blindly runs `run_desktop.py` using inherited env and
  suppresses stdout/stderr.
- Problem: Bad env flags can be perpetuated, and failures are hidden.
- Required fix: Use a service manager with an explicit environment file, safe
  preflight checks, structured logs, and no inherited insecure flags.

## Lower-Risk Findings

### 21. Hard-coded allowlist is not a production identity strategy
- Severity: Low
- Evidence: default emails are hardcoded in `core/auth.py`.
- Problem: It mixes code release with access control and exposes personal data.
- Required fix: Move allowlist to managed config or SSO groups.

### 22. Management CLI still permits passwords on command line
- Severity: Low
- Evidence: `manage_users.py add/reset --password`.
- Problem: Passwords can land in shell history or process listings.
- Required fix: Remove `--password` or require explicit unsafe flag for local
  emergency use only.

### 23. Git metadata is polluted by Google Drive `desktop.ini`
- Severity: Low
- Evidence: `.git/refs/**/desktop.ini` breaks `git fetch --prune` and
  `git log --all`.
- Problem: Repository operations are unreliable.
- Required fix: Remove those files from `.git/refs` and avoid hosting active
  Git internals in a folder that inserts metadata files.

## Positive Controls Already Added

- Auth is required by default unless explicitly bypassed.
- Public Gradio sharing is disabled by default.
- Self-signup is disabled by default.
- Passwords use PBKDF2 with stronger default iterations than the legacy code.
- Path traversal helpers exist and current history selection is server-side.
- Temporary pipeline directories are removed after processing.
- Basic security headers are present.
- `pip-audit -r requirements.txt` reported no known vulnerabilities on
  2026-04-24.

These are useful. They are not enough for IT approval.

## Required IT-Ready Bar

Before this is sent to IQS IT, the project needs:

1. No public tunnel path in production.
2. Institutional auth or verified Firebase auth, preferably with MFA/SSO.
3. No broad Gradio file serving of `outputs/`.
4. Upload, queue, concurrency, CPU/GPU, and disk quotas.
5. Runtime env lockfile and clean rebuild on this computer.
6. Data storage outside Google Drive project checkout with ACLs and retention.
7. Explicit external AI data-processing stance.
8. Clean docs that describe only the approved deployment.
9. Full tests passing in the real deployment env.
10. A short operations runbook for IT: ports, firewall, logs, service account,
    backups, update process, and rollback.
