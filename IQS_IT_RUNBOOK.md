# IQS IT Runbook

Operator card for the Catalan Lecture Processor in `IQS_MODE=1`.

## Service

- App: Catalan Lecture Processor
- Purpose: campus/VPN-only lecture audio processing
- Bind: `127.0.0.1:7860`
- Public endpoint: IQS TLS reverse proxy on `443`
- Auth: Firebase email/password plus `ALLOWED_EMAILS`
- Self-signup: forbidden in `IQS_MODE=1`
- Service owner: TBD by IT
- Technical owner: TBD by IT
- Retention owner: TBD by IT
- Backup owner: TBD by IT

## Required Environment

```bat
set IQS_MODE=1
set LECTURE_PROCESSOR_BIND=127.0.0.1
set LECTURE_PROCESSOR_PORT=7860
set LECTURE_OUTPUT_DIR=C:\LectureProcessor\outputs
set LECTURE_LOG_DIR=C:\LectureProcessor\logs
set LECTURE_UPLOAD_TMP_DIR=C:\LectureProcessor\upload_tmp
set ALLOWED_EMAILS=<comma-separated approved email list>
set FIREBASE_WEB_API_KEY=<Firebase web API key>
set FIREBASE_SERVICE_ACCOUNT_FILE=<protected service-account JSON path>
```

Forbidden in `IQS_MODE=1`:

```text
ALLOW_INSECURE_NO_AUTH=1
ENABLE_PUBLIC_SHARE=1
ENABLE_SELF_SIGNUP=1
ENABLE_LOCAL_JSON_AUTH=1
GOOGLE_GENAI_API_KEY
GEMINI_API_KEY
HF_TOKEN
HUGGINGFACE_API_KEY
OPENAI_API_KEY
```

## Reverse Proxy

TLS/cert source: per IT. Access must be campus/VPN-only.

Minimal Caddy pattern:

```caddy
lectureprocessor.iqs.example {
    tls <IT-managed-cert-or-issuer>
    request_body {
        max_size 250MB
    }
    reverse_proxy 127.0.0.1:7860
}
```

Minimal Nginx pattern:

```nginx
server {
    listen 443 ssl;
    server_name lectureprocessor.iqs.example;
    ssl_certificate     <cert>;
    ssl_certificate_key <key>;
    client_max_body_size 250m;
    proxy_read_timeout 600s;
    proxy_send_timeout 600s;
    location / {
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto https;
        proxy_pass http://127.0.0.1:7860;
    }
}
```

## Storage And ACLs

- Code directory: deployed clean checkout, read/execute for service account.
- Outputs: `LECTURE_OUTPUT_DIR`; write only for service account and approved admins.
- Logs: `LECTURE_LOG_DIR`; write only for service account and approved admins.
- Upload temp: `LECTURE_UPLOAD_TMP_DIR`; service-account write, routine cleanup.
- Model cache: service-account read/write, no student access.
- Firebase service account JSON: protected path, service-account read only.
- Local JSON auth is forbidden in IQS mode.

## Logs

- Watchdog: `LECTURE_LOG_DIR\watchdog.log`, rotating 50 MB with 5 backups.
- App launches: `LECTURE_LOG_DIR\app-YYYYMMDD-HHMMSS.log`, latest 10 kept.
- Retention: `LECTURE_LOG_DIR\retention-YYYYMMDD.log`.
- Redaction covers Bearer tokens, assignment-style secret fields, Google API
  keys, Hugging Face tokens, public tunnel URLs, and token-shaped long strings
  in secret-bearing lines.
- Do not grep logs for raw passwords, API keys, auth tokens, or transcript text.

## Scheduled Jobs

Retention janitor, weekly Sunday 03:00 local:

- Program:
  `F:\conda_envs\catalan-lecture\python.exe`
- Arguments:
  `scripts\run_retention.py --retention-days 30`
- Start in:
  `G:\My Drive\PythonCode\TranslationProject`
- Output log:
  `LECTURE_LOG_DIR\retention-YYYYMMDD.log`

Dry-run before enabling:

```bat
cd /d "G:\My Drive\PythonCode\TranslationProject"
"F:\conda_envs\catalan-lecture\python.exe" scripts\run_retention.py --dry-run --retention-days 30
```

Task Scheduler checklist:

1. Run whether user is logged on or not.
2. Run with the least-privilege service account.
3. Set the required environment variables in the task or wrapper.
4. Record the first dry-run and first real-run summaries in the IT ticket.

## Start, Restart, Update, Rollback

Start/restart:

```bat
cd /d <deployed project directory>
start_on_boot.bat
```

Stop: end the watchdog task/process first, then stop any child app process.

Update:

1. Deploy from a clean branch/tag.
2. Confirm no outputs, logs, credentials, or local auth files are in the package.
3. Install from the lock file:
   `"F:\conda_envs\catalan-lecture\python.exe" -m pip install -r requirements-lock.txt`
4. Keep model revisions unchanged unless `core/config.py` changes.
5. Run the in-office pytest and startup smoke checklist before exposing via proxy.

Rollback:

1. Stop watchdog/app.
2. Revert to the previous approved tag/package.
3. Reinstall from that package's lock file.
4. Restart and repeat smoke checks.

## Backup And Restore

- Firebase project owner: TBD by IT.
- Firebase user state lives in the Firebase project; document project ID and
  owner in the IT ticket.
- Back up protected local config: service-account JSON path, Task Scheduler
  export, reverse-proxy config, and environment wrapper.
- Back up output/log storage per IQS retention and data-protection policy.
- `manage_users.py` creates or resets users through Firebase Admin when
  configured; it does not accept passwords on the command line.
- Restore drill owner and cadence: TBD by IT.
