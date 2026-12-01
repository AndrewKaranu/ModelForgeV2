"""Cancel and retry runs the way a client does, by sending back what it last saw."""

from collections.abc import Callable

from modelforge.job_ledger import JobLedger
from modelforge.run_contracts import CancelRunRequest, JobRun, RetryRunRequest


def confirmed(ledger: JobLedger, run_id: str, attempt_id: str | None = None) -> dict:
    """What a client that has loaded everything sends. `attempt_id` replaces the current attempt."""
    run = ledger.get(run_id)
    last = ledger.events(run_id, run.last_sequence - 1, 1).events[0]
    return {"expected_attempt_id": attempt_id or run.attempt_id, "expected_event": last.model_dump(mode="json")}


def cancel(ledger: JobLedger, run_id: str, attempt_id: str | None = None) -> JobRun:
    return ledger.cancel(run_id, CancelRunRequest(**confirmed(ledger, run_id, attempt_id)))


def retry(ledger: JobLedger, run_id: str, attempt_id: str | None = None, **start: str) -> JobRun:
    return ledger.retry(run_id, RetryRunRequest(**confirmed(ledger, run_id, attempt_id), **start))


def confirmed_over_http(get: Callable[[str], dict], route: str) -> dict:
    """The same as `confirmed`, when there's only the API. `get` returns a path's JSON."""
    run = get(route)
    last = get(f"{route}/events?after={run['last_sequence'] - 1}&limit=1")["events"][0]
    return {"expected_attempt_id": run["attempt_id"], "expected_event": last}
