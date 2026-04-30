# ProjectPulse

- **Status**: IQS hardening code/docs are near handoff; remaining gates are in-office tests and IT-owned deployment operations.
- **Last worked on**: Added signup IP throttling, output retention janitor/CLI, in-process unit test files, refreshed IQS docs/runbook/security record, and archived stale root docs.
- **Next steps**:
  - Run pytest and startup smoke tests Monday in-office.
  - Move remaining real media/output artifacts out of the code checkout.
  - IT to verify service account, reverse proxy, firewall, and backup/restore.
- **Blockers**: Tests intentionally not run while remote; deployment ops require IT/user action.
- **Key files**: `core/auth.py`, `run_desktop.py`, `core/retention.py`, `IQS_HOSTING.md`, `IQS_IT_RUNBOOK.md`
