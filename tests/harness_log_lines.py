"""PyMTLF log lines that the experiment harness matches (testing.md, category 4).

The deployments under nwdaf-resources/deployments rebuild the closed-loop milestones from
these strings, so renaming one silently blinds the acceptance run. Each pattern is the one the
harness (or the ml-status milestone list) uses; tests assert them with assert_logged().
"""

import re

HARNESS_LOG_LINES: dict[str, str] = {
    # ml-status milestones on the FL server (PyMTLF-C).
    "process_started": r"Federated process started process_id=\S+ scopes=",
    "preparation_complete": r"Federated preparation complete process_id=\S+ participants=",
    "round_aggregated": r"Federated round aggregated process_id=\S+ round=\d+ artifact=",
    "final_validation_evaluated": r"Federated final validation evaluated process_id=\S+ ",
    "model_published": r"Federated model published publication_id=\S+ model_id=\d+ ",
    "scope_adopted": r"Federated model scope adopted model_id=\d+ scope=\S+ complete=",
    "cutover_complete": r"Federated model cutover complete model_id=\d+ family=\S+",
    "process_failed": r"Federated process failed process_id=\S+",
    # Model Monitor routes (distributed_fl/scripts/run.py: monitor_routes, active_monitor_routes).
    "monitor_active": (
        r"ML Model Monitor subscription active "
        r"subscription_id=([^\s]+) registration_id=([^\s]+) correlation_id=([^\s]+)"
    ),
    "monitor_removed": r"ML Model Monitor subscription removed subscription_id=([^\s]+)",
    "accuracy_report_processed": r"ML Model accuracy report processed .* evaluated=\[True\]",
    # FL clients (PyMTLF-A and PyMTLF-B).
    "client_local_result_ready": r"FL client local result ready ",
    "client_final_validation_ready": r"FL client final validation ready ",
    "client_preparation_terminal": (
        r"FL client preparation terminal subscription_id=\S+ state=\S+ records=\d+ samples=\d+"
    ),
}


def assert_logged(text: str, *names: str) -> None:
    """Assert that every named harness log line appears in the captured log text."""
    missing = [name for name in names if not re.search(HARNESS_LOG_LINES[name], text)]
    assert not missing, f"harness log lines not logged: {missing}\n{text}"
