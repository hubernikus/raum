"""With RAUM_FAIL_ON_SKIP=1 (set in the bench image), any skipped test fails the run.

The parity and interop tests skip where the reference libraries are missing (the slim CI image);
where they are installed, a skip would mean parity silently stopped being checked.
"""

import os

import pytest

skipped: list[str] = []


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Record every skipped test, but not an expected failure."""
    if report.skipped and not hasattr(report, "wasxfail"):
        skipped.append(report.nodeid)


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Fail the session when RAUM_FAIL_ON_SKIP=1 and a test was skipped."""
    if os.environ.get("RAUM_FAIL_ON_SKIP") == "1" and skipped:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        print(f"\nRAUM_FAIL_ON_SKIP=1 but these tests skipped: {', '.join(skipped)}")  # noqa: T201
