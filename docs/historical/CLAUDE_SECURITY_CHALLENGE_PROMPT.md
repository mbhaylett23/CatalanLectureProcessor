> ARCHIVED 2026-04-29: pre-IQS-hardening document. See SECURITY_REMEDIATION_TODO.md and IQS_HOSTING.md for current architecture.

# Claude Security Challenge Prompt

Use this prompt in a fresh Claude session attached to this workspace.

```text
You are performing an adversarial security review of the repository at:
G:\My Drive\PythonCode\TranslationProject

This app used to run on ML-beast. It now needs to be defensible enough that IQS IT would be willing to host it locally on an internal machine. Treat this as a pre-production security gate, not a casual code review.

Your job is to challenge the security posture aggressively and try to break the system on paper and in code.

Important stance:
- Be skeptical.
- Assume the current hardening may still be incomplete.
- Do not rubber-stamp anything.
- Look for second-order failures, not just obvious mistakes.
- If something appears safe, explain what assumption makes it safe and how it could fail if that assumption changes.

Environment rules:
- Use the repository as ground truth, not the docs alone.
- Use the intended conda environment `catalan-lecture`, not the checked-in `venv`.
- If you run dependency checks, run them in `catalan-lecture`.
- Do not rely on ML-beast-specific assumptions.

Primary mission:
Find anything that could make IQS IT reject local hosting of this app.

Threat model to use:
- An internal user or student can access the app over the network.
- Attackers may try brute force, account abuse, malicious uploads, path traversal, data exfiltration, config abuse, or denial of service.
- Secrets may be misconfigured.
- Reverse proxy, firewall, or identity-provider assumptions may be wrong or incomplete.
- A reviewer will care about both code-level flaws and deployment-level weaknesses.

Security review scope:
1. Exposure and hosting surface
   - Gradio/FastAPI binding behavior
   - public sharing or tunnel behavior
   - debug or unexpected routes
   - unauthenticated endpoints
   - security headers
   - startup modes that are insecure by default or too easy to enable

2. Authentication and authorization
   - Firebase auth flow
   - local JSON auth fallback
   - self-signup controls
   - brute-force resistance
   - account enumeration risk
   - separation between users' outputs
   - any missing authorization boundaries

3. File handling and path security
   - upload validation
   - output directory isolation
   - history download behavior
   - zip creation and file serving
   - temp directory cleanup
   - path traversal
   - symlink or overwrite edge cases
   - filename collisions or data leakage between users

4. Secrets, config, and operational safety
   - environment-variable handling
   - API keys and service-account usage
   - logging of sensitive data
   - insecure defaults
   - accidental developer-only modes that could slip into production

5. External integrations and fallback behavior
   - Firebase
   - Gemini / Google GenAI
   - Ollama / local requests
   - failure paths that degrade into insecure behavior
   - any request patterns that create SSRF-like or abuse surfaces

6. Denial of service and abuse resistance
   - oversized uploads
   - repeated login attempts
   - expensive processing paths
   - resource exhaustion via translation, transcription, summarization, or slide generation
   - concurrency issues or queueing weaknesses

7. Dependency and supply-chain posture
   - Python package risk
   - unpinned or weakly pinned packages
   - known CVEs if any
   - mismatch between documented and actual runtime

8. IQS hosting readiness
   - what host-level controls are still required even if the code is correct
   - firewall expectations
   - reverse-proxy/TLS assumptions
   - service account permissions
   - filesystem ACL expectations
   - whether the app is acceptable for local institutional hosting as-is

Files you must inspect carefully:
- run_desktop.py
- core/auth.py
- core/pipeline.py
- core/security.py
- ui/app.py
- core/config.py
- manage_users.py
- SECURITY_HARDENING.md
- tests/test_auth.py
- tests/test_security.py

Tasks you must do:
- Review the code line by line where security matters.
- Challenge the newly added hardening, not just the old code.
- Look for ways to bypass auth, traverse paths, leak another user's data, or force insecure startup.
- Verify whether environment flags could be misused.
- Check whether the implementation actually matches the documented security posture.
- Add or extend malicious regression tests if you find gaps.
- If you find a serious issue, fix it directly.
- If you think the code is strong, still list residual risks and the exact conditions required for IQS IT to host it safely.

Output format:
1. Findings
   - List findings first, ordered by severity.
   - For each finding include:
     - severity
     - file and line reference
     - attack scenario
     - impact
     - why the current defense fails
     - exact remediation

2. Open questions / assumptions
   - List assumptions that materially affect the security conclusion.

3. Code changes
   - If you made fixes, summarize them briefly.

4. Required host-side controls
   - Give the non-code controls IQS IT must enforce before local hosting.

5. Verdict
   - End with one of:
     - NOT READY
     - READY WITH CONDITIONS
     - READY
   - Be conservative.

Do not give a feel-good answer. If there is any weak point, surface it clearly.
```
