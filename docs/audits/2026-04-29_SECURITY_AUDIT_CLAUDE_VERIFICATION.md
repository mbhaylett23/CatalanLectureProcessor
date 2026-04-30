# Claude Security Review Verification

Date: 2026-04-25
Reviewer: Codex, checking Claude's hostile review against the live workspace.
Verdict: Claude is mostly right. The project remains NOT READY for IQS IT.

## Confirmed Critical / High Findings

The following Claude findings were verified directly in the workspace:

1. `share_url.txt` exists and contains a `gradio.live` URL.
   - This file is not ignored by `.gitignore`.
   - It is untracked, but it is still sitting beside the source code in a
     synced Google Drive workspace.

2. `auth/users.json` exists in the project tree.
   - It contains `testuser`.
   - It contains `joana.buisel`.
   - Both records have password hashes and salts.
   - Neither record has an `iterations` field, so current verification falls
     back to `LEGACY_PASSWORD_HASH_ITERATIONS = 100_000`.

3. `outputs/` contains multiple real-looking user/output folders.
   - Current top-level children include three Firebase-UID-looking folders and
     one date/audio-name folder.
   - This makes the broad Gradio `allowed_paths=[OUTPUT_DIR]` issue concrete,
     not theoretical.

4. `run_desktop.py` still passes `allowed_paths=[OUTPUT_DIR]`.
   - The per-user history UI is not a complete authorization boundary while
     Gradio can serve files from the whole output tree.

5. `ui/app.py` falls back to `OUTPUT_DIR` when `username` is falsy.
   - `_get_user_history("")` lists the whole output tree.
   - `_resolve_history_selection("", row_idx)` resolves against `OUTPUT_DIR`.
   - This makes `ALLOW_INSECURE_NO_AUTH=1` much worse than "no login"; it
     becomes broad history exposure.

6. `core/auth.py` has a personal Gmail in `_DEFAULT_ALLOWED_EMAILS`.
   - This should not be part of a production institutional allowlist.
   - Claude is right that Codex previously understated this.

7. JSON usernames without `@` bypass the allowlist in JSON auth mode.
   - `_should_enforce_email_allowlist()` only enforces for Firebase or usernames
     containing `@`.
   - The current `joana.buisel` and `testuser` records are exactly that case.

8. Firebase self-signup has no app-side rate limit or email verification gate.
   - `/signup` is registered as a FastAPI route when self-signup is enabled.
   - `signup_user()` calls Firebase `signUp` and does not require verified
     email before later login.

9. The ASGI response-rewriting block in `run_desktop.py` is fragile and should
   be deleted, not patched around.
   - It rewrites `/` responses by wrapping `build_middleware_stack`.
   - It sends `http.response.start` from the body branch for non-HTML bodies.
   - This is not acceptable for an IT-facing deployment.

10. Upload validation is after the temp copy.
    - `core/pipeline.py` calls `shutil.copy2()` before `_validate_audio()`.
    - `app.launch()` has no `max_file_size`.

11. There is no explicit app queue or per-user job lock.
    - `create_app()` does not call `queue()`.

12. The target runtime environment on this computer is incomplete.
    - `F:\conda_envs\catalan-lecture\python.exe` does not exist.
    - `C:\Users\Michael\.conda\envs\catalan-lecture` is missing `gradio`,
      `fastapi`, `firebase_admin`, `google`, `google.genai`, and `pptx`.
    - `pip check` reports: `python-docx 1.2.0 requires lxml`.

13. `start_on_boot.bat` is hardcoded to `C:\Users\mbruy\...`.
    - This does not match the current machine user/path assumptions.

14. `.git/refs/**/desktop.ini` files exist and break some Git operations.
    - Confirmed under `.git/refs`, `.git/refs/heads`, `.git/refs/tags`,
      `.git/refs/remotes`, and `.git/refs/remotes/origin`.

## Corrections / Nuance

- Claude referred to commit `bc2dedd` as "recent". It is not current `HEAD`
  (`HEAD` is `3580369`), but `bc2dedd` is in local history. The security point
  still stands: an ignored local `auth/users.json` still contains `testuser`.

- Claude's suggested custom download route needs careful implementation. Gradio
  auth state may not be trivially available from a plain FastAPI route. The
  safer design is to either:
  - keep all protected downloads inside Gradio event handlers without broad
    `allowed_paths`, or
  - implement first-party session/auth middleware where route auth is explicit
    and testable.

- Claude's CSRF criticism is less important than rate limiting and verified
  identity for `/signup`. There is no authenticated state to steal on signup.

## Additional Anger

The current state is worse than "needs hardening": it contains live operational
debris (`share_url.txt`), credential material (`auth/users.json`), real output
data (`outputs/`), stale deployment docs, and an environment that cannot run the
app. That is exactly the combination that makes IT lose confidence fast.

Do not send this repository snapshot to IQS IT. First produce a clean deployment
branch or package that excludes local data, excludes public tunnel artifacts,
uses a reproducible environment, and fails closed under unsafe configuration.

## Minimum Next Patch Set

1. Remove `share_url.txt`; add `share_url.txt` and `watchdog.log` to `.gitignore`.
2. Move or delete `auth/users.json`; remove `testuser`; rotate any real local
   JSON credentials; reject missing `iterations`.
3. Remove personal Gmail defaults; require explicit `ALLOWED_EMAILS` or SSO in
   IQS mode.
4. Delete `allowed_paths=[OUTPUT_DIR]`; redesign downloads with explicit owner
   authorization.
5. Make history functions reject falsy usernames.
6. Refuse `ALLOW_INSECURE_NO_AUTH=1` unless binding to loopback.
7. Add Gradio `max_file_size`; validate uploads before copy.
8. Add queue/concurrency/per-user job gates.
9. Remove the ASGI body-rewriting middleware.
10. Rebuild the `catalan-lecture` env and run the full suite plus a launch
    smoke test.
11. Move output/auth/log storage outside the Google Drive code checkout.
12. Replace stale docs with one `IQS_HOSTING.md`.
