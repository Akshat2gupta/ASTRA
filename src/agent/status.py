"""Outcome of a check. Only PASS counts as success; everything else fails closed."""

PASS = "pass"
FAIL = "fail"  # the check ran and found a problem with the change
ERROR = "error"  # the check could not reach a verdict (crash, timeout, unparseable results)
SKIPPED = "skipped"  # the check was disabled by the operator


def combine(statuses: list[str]) -> str:
    """Overall status of several mandatory checks."""
    if not statuses:
        return SKIPPED
    if FAIL in statuses:
        return FAIL
    if all(s == PASS for s in statuses):
        return PASS
    return ERROR
