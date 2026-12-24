"""Session-isolated ByteTrack person IDs and conservative temporal review events.

IDs describe observed track fragments, not verified people, identity, or ReID.
ByteTrack associates boxes using motion/IoU in two confidence stages. It never
supplies missing PPE or turns an undetected item into proven non-compliance.
"""

from collections import deque
from dataclasses import asdict, dataclass, replace
from importlib import metadata as package_metadata, util
from itertools import count
from math import isclose, isfinite
from threading import RLock
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from src.model_registry import freeze_metadata
from src.utils import configure_runtime


class TrackingUnavailableError(RuntimeError):
    """A real tracker could not be loaded; callers can disable tracking explicitly."""


@dataclass(frozen=True)
class TemporalEvidence:
    """Confirmation of current observations, never a retained PPE assignment.

    A pending/uncertain phase cannot carry a previously positive assessment as
    current. Partial visibility and small scale remain separate context flags;
    they do not invalidate a currently unambiguous pair of PPE associations.
    """

    phase: str
    candidate_status: str | None
    consecutive_observations: int
    observed_span_seconds: float
    uncertainty_flags: tuple[str, ...] = ()
    context_flags: tuple[str, ...] = ()
    equipment_source: str = "current_frame_only"

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class TrackObservation:
    local_id: int
    session_track_id: str
    detection_id: str
    bbox: tuple[float, float, float, float]
    confidence: float
    status: str | None
    is_low_confidence: bool
    temporal: TemporalEvidence | None = None

    @property
    def display_id(self):
        return f"T{self.local_id:04d}"

    def as_dict(self):
        return {**asdict(self), "display_id": self.display_id}


@dataclass(frozen=True)
class ReviewEvent:
    event_id: str
    session_id: str
    session_track_id: str
    local_id: int
    timestamp_seconds: float
    first_observed_seconds: float
    status: str
    consecutive_observations: int
    scope: str = "temporally_confirmed_equipment_not_detected_human_review_not_proven_non_compliance"

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class TrackingResult:
    session_id: str
    source: str
    frame_index: int
    timestamp_seconds: float
    tracks: tuple[TrackObservation, ...]
    new_events: tuple[ReviewEvent, ...]
    cumulative_person_detections: int
    observed_track_count: int
    elapsed_ms: float
    low_confidence_available: bool
    parameters: dict

    @property
    def track_ids(self):
        return {track.detection_id: track.session_track_id for track in self.tracks
                if not track.is_low_confidence}

    @property
    def active_track_count(self):
        return len(self.tracks)

    def as_dict(self):
        return {"session_id": self.session_id, "source": self.source,
                "algorithm": "Ultralytics ByteTrack", "frame_index": self.frame_index,
                "timestamp_seconds": self.timestamp_seconds,
                "scope": "observed_person_track_fragments_not_verified_unique_workers_no_ReID",
                "cumulative_person_detections": self.cumulative_person_detections,
                "observed_track_count": self.observed_track_count,
                "active_track_count": self.active_track_count, "elapsed_ms": self.elapsed_ms,
                "low_confidence_available": self.low_confidence_available,
                "parameters": self.parameters,
                "tracks": [track.as_dict() for track in self.tracks],
                "new_events": [event.as_dict() for event in self.new_events]}


class _Boxes:
    """Minimal NumPy result protocol consumed by the installed BYTETracker."""

    def __init__(self, rows):
        self.rows = np.asarray(rows, dtype=np.float32).reshape(-1, 6)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return _Boxes(self.rows[index])

    @property
    def conf(self):
        return self.rows[:, 4]

    @property
    def cls(self):
        return self.rows[:, 5]

    @property
    def xyxy(self):
        return self.rows[:, :4]

    @property
    def xywh(self):
        result = self.xyxy.copy()
        result[:, :2] = (self.rows[:, :2] + self.rows[:, 2:4]) / 2
        result[:, 2:4] = self.rows[:, 2:4] - self.rows[:, :2]
        return result


def _new_byte_tracker(args):
    # matching.py attempts an implicit installation if lap is absent. Check it
    # first, and configure offline runtime before importing that module.
    configure_runtime()
    if util.find_spec("lap") is None:
        raise TrackingUnavailableError("ByteTrack requires the explicitly installed local dependency lap==0.5.12; tracking is unavailable.")
    try:
        from ultralytics.trackers.byte_tracker import BYTETracker

        class IsolatedBYTETracker(BYTETracker):
            def reset_id(self):
                # Never reset STrack/BaseTrack global counters used by another session.
                self._ids = count(1)

            def init_track(self, results, img=None):
                tracks = super().init_track(results, img)
                for track in tracks:
                    track.next_id = self._ids.__next__
                return tracks

        return IsolatedBYTETracker(args)
    except (ImportError, AttributeError) as exc:
        raise TrackingUnavailableError(f"The installed ByteTrack backend cannot be loaded: {exc}") from exc


class SessionTracker:
    """One tracker per video/camera session, never attached to a cached detector.

    Lost-track expiry uses source/monotonic seconds, including sampled-video
    gaps, rather than assuming a fixed analyzed FPS. A long gap can create a
    new ID for the same person. Events require repeated high-confidence review
    observations; low-confidence recovery never creates a compliance event.

    Camera-only adaptive resolution can normalize tracker input boxes to the
    first source canvas when the aspect ratio stays within 1% (codec rounding).
    Public observations and PPE assignments always use the current source
    pixels. A changed model or materially different aspect ratio still needs a
    new session; this is no appearance-based identity guarantee.
    """

    def __init__(self, confidence=.25, low_confidence=.10, lost_seconds=2.,
                 confirmation_seconds=.5, min_review_observations=3,
                 cooldown_seconds=10., session_id=None, source="video", max_events=200,
                 recovery_seconds=None, min_recovery_observations=3, temporal_evidence=False,
                 adaptive_resolution=False):
        values = (confidence, low_confidence, lost_seconds, confirmation_seconds, cooldown_seconds)
        if not all(isfinite(float(value)) for value in values):
            raise ValueError("Tracker parameters must be finite.")
        if not 0 < confidence <= 1 or not 0 < low_confidence <= 1:
            raise ValueError("Tracking confidence must be in (0, 1].")
        if lost_seconds <= 0 or confirmation_seconds < 0 or cooldown_seconds < 0:
            raise ValueError("Tracking durations must be non-negative and lost_seconds positive.")
        if not isinstance(min_review_observations, int) or min_review_observations < 2:
            raise ValueError("At least two review observations are required.")
        if not isinstance(max_events, int) or max_events < 1:
            raise ValueError("max_events must be positive.")
        if recovery_seconds is not None and (not isfinite(float(recovery_seconds)) or float(recovery_seconds) < .5):
            raise ValueError("Confirmed recovery must span at least 0.5 seconds.")
        if not isinstance(min_recovery_observations, int) or min_recovery_observations < 3:
            raise ValueError("Confirmed recovery requires at least three observations.")
        if not isinstance(temporal_evidence, bool):
            raise ValueError("Temporal evidence must be enabled or disabled with a boolean.")
        if not isinstance(adaptive_resolution, bool):
            raise ValueError("Adaptive resolution must be enabled or disabled with a boolean.")
        self.session_id = str(session_id or uuid4())
        self.source = str(source)
        self.confidence = float(confidence)
        self.low_confidence = min(float(low_confidence), self.confidence / 2)
        self.lost_seconds = float(lost_seconds)
        self.confirmation_seconds = float(confirmation_seconds)
        self.min_review_observations = min_review_observations
        self.cooldown_seconds = float(cooldown_seconds)
        # None preserves the historical single-compliant-observation rearming
        # contract. Production streams select confirmed recovery explicitly.
        self.recovery_seconds = float(recovery_seconds) if recovery_seconds is not None else None
        self.min_recovery_observations = min_recovery_observations
        self.temporal_evidence_enabled = temporal_evidence
        self.adaptive_resolution = adaptive_resolution
        self._temporal_confirmation_seconds = max(.5, self.confirmation_seconds)
        self._temporal_min_observations = max(3, min_review_observations)
        self._temporal_recovery_seconds = (self.recovery_seconds if self.recovery_seconds is not None
                                            else self._temporal_confirmation_seconds)
        self._temporal_min_recovery_observations = (min_recovery_observations if self.recovery_seconds is not None
                                                    else self._temporal_min_observations)
        self.parameters = freeze_metadata({
            "track_high_thresh": self.confidence, "track_low_thresh": self.low_confidence,
            "new_track_thresh": self.confidence, "match_thresh": .8, "fuse_score": True,
            "lost_seconds": self.lost_seconds, "expiry_clock": "provided_timestamp_seconds",
            "confirmation_seconds": self.confirmation_seconds,
            "min_review_observations": min_review_observations,
            "cooldown_seconds": self.cooldown_seconds, "max_retained_events": max_events,
            "recovery_seconds": self.recovery_seconds,
            "min_recovery_observations": min_recovery_observations if self.recovery_seconds is not None else 1,
            "event_recovery_policy": ("per_reason_episode_until_confirmed_compliant_recovery"
                                      if self.recovery_seconds is not None else "legacy_single_compliant_observation"),
            "cooldown_scope": "per_reason" if self.recovery_seconds is not None else "per_track",
            "instantaneous_status_smoothing": False,
            "adaptive_resolution_enabled": adaptive_resolution,
            "coordinate_policy": ("tracker_boxes_normalized_to_first_source_canvas_current_observations_unchanged"
                                  if adaptive_resolution else "fixed_source_pixel_dimensions"),
            "aspect_ratio_relative_tolerance": .01 if adaptive_resolution else 0.,
            "temporal_evidence_enabled": temporal_evidence,
            "temporal_evidence_policy": ("confirm_current_observations_without_retaining_ppe"
                                         if temporal_evidence else "disabled"),
            "temporal_confirmation_seconds": self._temporal_confirmation_seconds,
            "temporal_min_observations": self._temporal_min_observations,
            "temporal_recovery_seconds": self._temporal_recovery_seconds,
            "temporal_min_recovery_observations": self._temporal_min_recovery_observations,
            "ultralytics": package_metadata.version("ultralytics"),
            "lap": package_metadata.version("lap") if util.find_spec("lap") else None,
            "appearance_ReID": False,
        })
        args = SimpleNamespace(track_high_thresh=self.confidence, track_low_thresh=self.low_confidence,
                               new_track_thresh=self.confidence, track_buffer=1_000_000_000,
                               match_thresh=.8, fuse_score=True)
        self._tracker = _new_byte_tracker(args)
        self._lock = RLock()
        self._last_timestamp = None
        self._last_seen = {}
        self._local_ids = {}
        self._review = {}
        self._temporal_state = {}
        self._distinct = 0
        self._cumulative = 0
        self._events = deque(maxlen=max_events)
        self._event_count = 0
        self._updates = 0
        self._latest = None
        self._dimensions = None
        self._current_dimensions = None
        self._resolution_change_count = 0
        self._model_signature = None

    def _expire(self, timestamp):
        stale = {raw_id for raw_id, observed in self._last_seen.items()
                 if timestamp - observed > self.lost_seconds}
        if not stale:
            return
        for pool_name in ("tracked_stracks", "lost_stracks"):
            keep = []
            for track in getattr(self._tracker, pool_name):
                if track.track_id in stale:
                    track.mark_removed()
                else:
                    keep.append(track)
            setattr(self._tracker, pool_name, keep)
        for raw_id in stale:
            local_id = self._local_ids.pop(raw_id, None)
            self._last_seen.pop(raw_id, None)
            if local_id is not None:
                self._review.pop(local_id, None)
                self._temporal_state.pop(local_id, None)

    def _temporal_observation(self, observation, person, timestamp):
        """Attach a cautious confirmation phase without changing current status.

        The only state retained between observations is a candidate's run and
        whether a new positive observation requires recovery confirmation. No
        equipment box, equipment ID, or old compliant status is retained here.
        """
        state = self._temporal_state.setdefault(observation.local_id, {
            "candidate": None, "first": None, "observations": 0, "needs_recovery": False})
        context = tuple(name for name in ("partial", "small") if person is not None and getattr(person, name))
        uncertain = tuple(name for name, condition in (
            ("low_confidence", observation.is_low_confidence),
            ("status_unavailable", observation.status is None),
            ("ambiguous", person is not None and person.ambiguous)) if condition)
        if uncertain:
            state.update(candidate=None, first=None, observations=0, needs_recovery=True)
            evidence = TemporalEvidence("uncertain", None, 0, 0., uncertain, context)
            return replace(observation, temporal=evidence)
        current = observation.status
        if current != state["candidate"] or state["first"] is None:
            state.update(candidate=current, first=timestamp, observations=0)
        state["observations"] += 1
        span = max(0., timestamp - state["first"])
        if current == "detected_compliant":
            seconds, minimum = self._temporal_recovery_seconds, self._temporal_min_recovery_observations
            if state["observations"] >= minimum and span >= seconds:
                phase = "confirmed_current"
                state["needs_recovery"] = False
            else:
                phase = "pending_recovery" if state["needs_recovery"] else "pending_confirmation"
        else:
            state["needs_recovery"] = True
            phase = ("confirmed_review" if state["observations"] >= self._temporal_min_observations
                     and span >= self._temporal_confirmation_seconds else "pending_review")
        evidence = TemporalEvidence(phase, current, state["observations"], span, (), context)
        return replace(observation, temporal=evidence)

    def _review_event(self, observation, timestamp):
        if self.recovery_seconds is not None:
            return self._confirmed_recovery_event(observation, timestamp)
        state = self._review.setdefault(observation.local_id, {
            "reason": None, "first": None, "observations": 0,
            "reported": False, "last_event": float("-inf")})
        reason = observation.status
        if observation.is_low_confidence or reason is None:
            state.update(first=None, observations=0)
            return None
        if reason == "detected_compliant":
            state.update(reason=None, first=None, observations=0, reported=False)
            return None
        if reason != state["reason"]:
            state.update(reason=reason, first=timestamp, observations=0, reported=False)
        if state["first"] is None:
            state["first"] = timestamp
        state["observations"] += 1
        if (not state["reported"] and state["observations"] >= self.min_review_observations
                and timestamp - state["first"] >= self.confirmation_seconds
                and timestamp - state["last_event"] >= self.cooldown_seconds):
            self._event_count += 1
            event = ReviewEvent(f"{self.session_id}:E{self._event_count:06d}", self.session_id,
                                observation.session_track_id, observation.local_id, timestamp,
                                state["first"], reason, state["observations"])
            state.update(reported=True, last_event=timestamp)
            self._events.append(event)
            return event
        return None

    def _confirmed_recovery_event(self, observation, timestamp):
        """Debounce event rearming only; never retain/invent an instantaneous PPE.

        Each review reason is reported once during a continuing episode. A
        genuinely different reason still needs its own confirmation, then may
        be reported independently of another reason's cooldown. Unknown/weak
        observations interrupt confirmation but cannot prove recovery.
        """
        state = self._review.setdefault(observation.local_id, {
            "reason": None, "first": None, "observations": 0,
            "reported_reasons": set(), "last_events": {},
            "recovery_first": None, "recovery_observations": 0})
        reason = observation.status
        if observation.is_low_confidence or reason is None:
            state.update(first=None, observations=0, recovery_first=None, recovery_observations=0)
            return None
        if reason == "detected_compliant":
            state.update(reason=None, first=None, observations=0)
            if state["recovery_first"] is None:
                state["recovery_first"] = timestamp
            state["recovery_observations"] += 1
            if (state["recovery_observations"] >= self.min_recovery_observations
                    and timestamp - state["recovery_first"] >= self.recovery_seconds):
                state["reported_reasons"].clear()
            return None
        state.update(recovery_first=None, recovery_observations=0)
        if reason != state["reason"]:
            state.update(reason=reason, first=timestamp, observations=0)
        if state["first"] is None:
            state["first"] = timestamp
        state["observations"] += 1
        if (reason not in state["reported_reasons"]
                and state["observations"] >= self.min_review_observations
                and timestamp - state["first"] >= self.confirmation_seconds
                and timestamp - state["last_events"].get(reason, float("-inf")) >= self.cooldown_seconds):
            self._event_count += 1
            event = ReviewEvent(f"{self.session_id}:E{self._event_count:06d}", self.session_id,
                                observation.session_track_id, observation.local_id, timestamp,
                                state["first"], reason, state["observations"])
            state["reported_reasons"].add(reason)
            state["last_events"][reason] = timestamp
            self._events.append(event)
            return event
        return None

    def update(self, analysis, timestamp_seconds):
        timestamp = float(timestamp_seconds)
        if not isfinite(timestamp) or timestamp < 0:
            raise ValueError("Tracking timestamp must be finite and non-negative.")
        if not isclose(float(analysis.confidence), self.confidence, abs_tol=1e-7):
            raise ValueError("The analysis confidence changed; create a new tracking session.")
        started = perf_counter()
        with self._lock:
            if self._last_timestamp is not None and timestamp < self._last_timestamp:
                raise ValueError("Tracking timestamps must be non-decreasing.")
            dimensions = (analysis.inference.width, analysis.inference.height)
            if self.adaptive_resolution and not all(isfinite(float(value)) and value > 0 for value in dimensions):
                raise ValueError("Adaptive source dimensions must be finite and positive.")
            model = getattr(analysis, "model_info", None) or {}
            signature = (model.get("sha256"), model.get("input_size"), model.get("checkpoint"))
            if self._updates and signature != self._model_signature:
                raise ValueError("Source resolution or producing model changed; create a new tracking session.")
            if self._updates and dimensions != self._dimensions:
                if not self.adaptive_resolution:
                    raise ValueError("Source resolution or producing model changed; create a new tracking session.")
                if not isclose(dimensions[0] / dimensions[1], self._dimensions[0] / self._dimensions[1],
                               rel_tol=.01, abs_tol=0.):
                    raise ValueError("Source aspect ratio changed beyond the 1% codec-rounding tolerance; stop and start a new tracking session.")
            if self._dimensions is None:
                self._dimensions = dimensions
            if self._current_dimensions is not None and dimensions != self._current_dimensions:
                self._resolution_change_count += 1
            self._current_dimensions, self._model_signature = dimensions, signature
            self._last_timestamp = timestamp
            self._expire(timestamp)
            raw = getattr(analysis, "tracking_detections", None)
            has_low = raw is not None
            provided_low = getattr(analysis.inference, "tracking_confidence", self.low_confidence)
            if has_low and provided_low > self.low_confidence + 1e-7:
                raise ValueError("The tracker low threshold is below the detector candidate threshold.")
            candidates = tuple(item for item in (raw if has_low else analysis.inference.detections)
                               if item.class_id == 1 and item.confidence > self.low_confidence)
            if self.adaptive_resolution and dimensions != self._dimensions:
                scale = (self._dimensions[0] / dimensions[0], self._dimensions[1] / dimensions[1]) * 2
                boxes = _Boxes([(*(value * factor for value, factor in zip(item.bbox, scale)),
                                 item.confidence, item.class_id) for item in candidates])
            else:
                boxes = _Boxes([(*item.bbox, item.confidence, item.class_id) for item in candidates])
            tracked = self._tracker.update(boxes)
            people = {person.person.id: person for person in analysis.compliance.people}
            self._cumulative += len(people)
            self._updates += 1
            observations, new_events, seen_locals = [], [], set()
            for row in tracked:
                raw_id, input_index = int(row[4]), int(row[-1])
                if not 0 <= input_index < len(candidates):
                    raise RuntimeError("ByteTrack returned an invalid detection index.")
                detection = candidates[input_index]
                if raw_id not in self._local_ids:
                    self._distinct += 1
                    self._local_ids[raw_id] = self._distinct
                local_id = self._local_ids[raw_id]
                self._last_seen[raw_id] = timestamp
                person = people.get(detection.id)
                low = person is None or detection.confidence < self.confidence
                observation = TrackObservation(local_id, f"{self.session_id}:T{local_id:04d}",
                    detection.id, tuple(float(v) for v in detection.bbox), float(detection.confidence),
                    person.status if person and not low else None, low)
                if self.temporal_evidence_enabled:
                    observation = self._temporal_observation(observation, person, timestamp)
                observations.append(observation)
                seen_locals.add(local_id)
                event_observation = observation
                if (self.temporal_evidence_enabled and person is not None and person.ambiguous
                        and observation.status == "detected_compliant"):
                    # Ambiguous positive associations cannot prove recovery.
                    # Keep the public current status unchanged and preserve
                    # the historical event policy when temporal evidence is off.
                    event_observation = replace(observation, status=None)
                event = self._review_event(event_observation, timestamp)
                if event is not None:
                    new_events.append(event)
            # No observation is no evidence about PPE. Break confirmation runs.
            for local_id, state in self._review.items():
                if local_id not in seen_locals:
                    state.update(first=None, observations=0, recovery_first=None, recovery_observations=0)
            for local_id, state in self._temporal_state.items():
                if local_id not in seen_locals:
                    state.update(candidate=None, first=None, observations=0, needs_recovery=True)
            # Track new unconfirmed IDs too, so timestamp expiry can retire them.
            for track in self._tracker.tracked_stracks:
                self._last_seen.setdefault(track.track_id, timestamp)
            self._latest = TrackingResult(self.session_id, self.source, self._updates - 1, timestamp,
                tuple(observations), tuple(new_events), self._cumulative, self._distinct,
                (perf_counter() - started) * 1000, has_low, self.parameters)
            return self._latest

    def metrics_snapshot(self):
        with self._lock:
            return {"session_id": self.session_id, "source": self.source,
                    "cumulative_person_detections": self._cumulative,
                    "observed_track_count": self._distinct, "review_event_count": self._event_count,
                    "retained_review_event_count": len(self._events),
                    "active_track_count": self._latest.active_track_count if self._latest else 0,
                    "updates": self._updates, "parameters": self.parameters,
                    "reference_dimensions": self._dimensions,
                    "current_dimensions": self._current_dimensions,
                    "resolution_change_count": self._resolution_change_count,
                    "scope": "observed_person_track_fragments_not_verified_unique_workers_no_ReID"}

    def events_snapshot(self):
        with self._lock:
            return [event.as_dict() for event in self._events]


def annotate_tracks(rgb, analysis, tracking_result, language="fr"):
    """Render stable labels on high-confidence people, preserving source analysis."""
    from src.visualization import annotate

    labels = {observation.detection_id: observation.display_id
              for observation in tracking_result.tracks if not observation.is_low_confidence}
    people = tuple(replace(person, person=replace(person.person, id=labels.get(person.person.id, person.person.id)))
                   for person in analysis.compliance.people)
    return annotate(rgb, replace(analysis.compliance, people=people), language)
