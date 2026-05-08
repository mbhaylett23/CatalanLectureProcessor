# ProjectPulse

- **Status**: IQS hardening branch is ready for handoff with agent docs consolidated and a Tailscale launch helper added.
- **Last worked on**: Picked up after Claude stopped, reviewed pending workspace changes, and prepared the handoff commit/push.
- **Next steps**:
  - Run pytest and startup smoke tests in-office.
  - Validate `scripts/launch_tailscale.bat` on the intended Tailscale host.
  - IT to verify service account, reverse proxy, firewall, and backup/restore.
- **Blockers**: Tests and Tailscale launch validation still need the target machine/environment.
- **Key files**: `AGENTS.md`, `CLAUDE.md`, `scripts/launch_tailscale.bat`, `IQS_HOSTING.md`, `run_desktop.py`
