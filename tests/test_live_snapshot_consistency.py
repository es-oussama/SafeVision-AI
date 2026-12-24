"""Controlled publication races in current UI reads; no camera, model or threads."""

from collections import Counter

import pytest

from src.ui.live_state import coherent_live_snapshot, current_result_is_fresh


class AnalysisIdentity:
    def __eq__(self, other):
        raise AssertionError("An Analysis can contain arrays; publication validation must use identity.")


class PublishingProcessor:
    """Publish whole results at controlled public API boundaries."""

    def __init__(self, states, publications=None):
        self.states = states
        self.current = 0
        self.publications = publications or {}
        self.calls = Counter()
        self.order = []

    def state(self, method):
        self.calls[method] += 1
        self.order.append(method)
        self.current = self.publications.get((method, self.calls[method]), self.current)
        return self.states[self.current]

    def snapshot(self):
        state = self.state("snapshot")
        return state["analysis"], state["fps"], state["error"]

    def metrics_snapshot(self):
        return self.state("metrics")["diagnostic"]

    def tracking_snapshot(self):
        return self.state("tracking")["tracking"]


def publication(*, age=10., error=None, ended=False, analysis=None, tracking=None, fps=6.):
    return {"analysis": analysis if analysis is not None else AnalysisIdentity(),
            "fps": fps, "error": error,
            "tracking": tracking if tracking is not None else object(),
            "diagnostic": {"latest_result_age_ms": age, "max_result_age_ms": 1500.,
                           "latest_result_is_fresh": age <= 1500. and not ended and not error,
                           "ended": ended, "frames_analyzed": 17}}


def test_no_processor_has_no_current_analysis_or_diagnostic():
    assert coherent_live_snapshot(None) == ((None, 0., None), None, None, False)


def test_stable_publication_returns_one_coherent_analysis_age_and_tracking():
    state = publication()
    processor = PublishingProcessor([state])
    snapshot, diagnostic, tracked, coherent = coherent_live_snapshot(processor)
    assert snapshot[0] is state["analysis"] and snapshot[1:] == (6., None)
    assert diagnostic is state["diagnostic"] and tracked is state["tracking"] and coherent
    assert processor.order == ["snapshot", "metrics", "tracking", "snapshot"]
    assert current_result_is_fresh(snapshot[0], diagnostic, snapshot[2])


@pytest.mark.parametrize("publication_boundary", [("metrics", 1), ("tracking", 1), ("snapshot", 2)])
def test_publication_mid_read_retries_instead_of_marking_expired_old_analysis_fresh(publication_boundary):
    expired, current = publication(age=4000.), publication(age=30., fps=7.)
    processor = PublishingProcessor([expired, current], {publication_boundary: 1})
    snapshot, diagnostic, tracked, coherent = coherent_live_snapshot(processor)
    assert coherent and snapshot[0] is current["analysis"]
    assert snapshot[0] is not expired["analysis"]
    assert diagnostic is current["diagnostic"] and tracked is current["tracking"]
    assert snapshot[1] == 7. and current_result_is_fresh(snapshot[0], diagnostic, snapshot[2])
    assert processor.calls == {"snapshot": 4, "metrics": 2, "tracking": 2}


def test_continuous_publication_is_bounded_and_cannot_resurrect_an_unverified_positive_result():
    old, new, newest = publication(age=4000.), publication(), publication(fps=8.)
    processor = PublishingProcessor([old, new, newest], {("metrics", 1): 1, ("metrics", 2): 2})
    snapshot, diagnostic, tracked, coherent = coherent_live_snapshot(processor)
    assert not coherent and snapshot == (None, 8., None) and tracked is None
    # Session diagnostics remain available, but their freshness cannot certify an old Analysis.
    assert diagnostic is newest["diagnostic"] and diagnostic["latest_result_is_fresh"]
    assert not current_result_is_fresh(snapshot[0], diagnostic, snapshot[2])
    assert processor.calls == {"snapshot": 4, "metrics": 2, "tracking": 2}


def test_new_error_during_read_invalidates_the_first_attempt_even_without_new_analysis():
    current = publication()
    failed = publication(error="Analysis failed", analysis=current["analysis"], tracking=current["tracking"])
    processor = PublishingProcessor([current, failed], {("tracking", 1): 1})
    snapshot, diagnostic, tracked, coherent = coherent_live_snapshot(processor)
    assert coherent and snapshot[0] is current["analysis"] and snapshot[2] == "Analysis failed"
    assert diagnostic is failed["diagnostic"] and tracked is failed["tracking"]
    assert not current_result_is_fresh(snapshot[0], diagnostic, snapshot[2])
    assert processor.calls["metrics"] == 2


def test_error_flapping_never_returns_current_analysis_after_bounded_attempts():
    current = publication()
    failed = publication(error="Analysis failed", analysis=current["analysis"], tracking=current["tracking"])
    processor = PublishingProcessor([current, failed], {("tracking", 1): 1, ("tracking", 2): 0})
    snapshot, diagnostic, tracked, coherent = coherent_live_snapshot(processor)
    assert not coherent and snapshot[0] is None and tracked is None
    assert not current_result_is_fresh(snapshot[0], diagnostic, snapshot[2])
    assert processor.calls["metrics"] == 2


def test_stop_interleaved_with_reads_cannot_retain_analysis_or_tracks():
    active = publication()
    ended = {"analysis": None, "fps": 0., "error": None, "tracking": None,
             "diagnostic": {"ended": True, "latest_result_age_ms": 0., "max_result_age_ms": 1500.,
                            "latest_result_is_fresh": False}}
    processor = PublishingProcessor([active, ended], {("tracking", 1): 1})
    snapshot, diagnostic, tracked, coherent = coherent_live_snapshot(processor)
    assert coherent and snapshot == (None, 0., None) and tracked is None
    assert diagnostic is ended["diagnostic"]
    assert not current_result_is_fresh(snapshot[0], diagnostic)


def test_coherent_snapshot_still_requires_source_freshness():
    expired = publication(age=9000.)
    snapshot, diagnostic, _, coherent = coherent_live_snapshot(PublishingProcessor([expired]))
    assert coherent and snapshot[0] is expired["analysis"]
    assert not current_result_is_fresh(snapshot[0], diagnostic, snapshot[2])
