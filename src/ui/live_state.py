"""Freshness of current webcam results, using the renderer's source-age limit."""

from math import isfinite
from numbers import Real


def coherent_live_snapshot(processor):
    """Read current analysis, source age and tracking from the same publication.

    The processor's public methods acquire their own lock. A worker can publish
    between those methods, so validate the Analysis and error identities around
    the reads. Two bounded attempts avoid waiting indefinitely on an active
    stream. On contention, retain session diagnostics and throughput, but never
    label an unverified analysis or tracking observation as current.

    Return ((analysis, fps, error), diagnostics, tracking_result, coherent).
    Coherence does not imply freshness; callers must still check source age.
    """
    if processor is None:
        return (None, 0.0, None), None, None, False
    last_snapshot, diagnostic = (None, 0.0, None), None
    for _ in range(2):
        before = processor.snapshot()
        diagnostic = processor.metrics_snapshot()
        tracked = processor.tracking_snapshot()
        last_snapshot = processor.snapshot()
        if before[0] is last_snapshot[0] and before[2] is last_snapshot[2]:
            return last_snapshot, diagnostic, tracked, True
    return (None, last_snapshot[1], last_snapshot[2]), diagnostic, None, False


def current_result_is_fresh(latest, diagnostic, error=None):
    """Never turn an expired or unmeasured result into a current observation."""
    if latest is None or not diagnostic or error or diagnostic.get("ended"):
        return False
    if diagnostic.get("latest_result_is_fresh") is False:
        return False
    age = diagnostic.get("latest_result_age_ms")
    limit = diagnostic.get("max_result_age_ms")
    if any(isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
           for value in (age, limit)):
        return False
    return limit > 0 and 0 <= age <= limit
