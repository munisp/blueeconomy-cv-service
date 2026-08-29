"""Hull-name OCR with multi-frame voting and AIS-lexicon corroboration.

Hull reads are opportunistic (distance, angle, low light, weathered paint) —
the honest pattern is: OCR tracked vessel crops over multiple frames -> vote
-> Levenshtein match against the AIS name lexicon. A hull read corroborates
AIS identity; it NEVER overrides it (CV_STACK_BRIEF §5).
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from ..textmatch import best_lexicon_match, normalize_vessel_name

log = logging.getLogger(__name__)

# Hull names: letters/digits/spaces/&.-, 2-30 chars, at least 2 letters.
_NAME_RE = re.compile(r"^[A-Z0-9][A-Z0-9 &.'-]{1,28}[A-Z0-9]$")

# Substrings that indicate OCR of draft marks, warnings, IMO lines, etc. —
# not vessel names.
_STOPWORDS = (
    "IMO",
    "DRAFT",
    "NO SMOKING",
    "SAFETY",
    "WARNING",
    "MMSI",
    "CALL SIGN",
    "WATCH",
    "DECK",
    "METER",
    "METRE",
)


def is_plausible_name(text: str) -> bool:
    normalized = normalize_vessel_name(text)
    if not _NAME_RE.match(normalized):
        return False
    if sum(c.isalpha() for c in normalized) < 2:
        return False
    return not any(sw in normalized for sw in _STOPWORDS)


@dataclass(frozen=True)
class HullVoteResult:
    name: str | None
    confidence: float
    frames_voted: int
    ais_lexicon_match: str | None
    status: str  # "corroborated" | "unmatched" | "insufficient-evidence"


@dataclass
class _TrackVotes:
    votes: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))


class HullNameVoter:
    """Accumulates per-track OCR observations across frames and votes."""

    def __init__(
        self,
        *,
        min_frames: int = 3,
        min_vote_share: float = 0.5,
        max_levenshtein: int = 2,
    ):
        self._min_frames = min_frames
        self._min_vote_share = min_vote_share
        self._max_levenshtein = max_levenshtein
        self._tracks: dict[int, _TrackVotes] = {}

    def add_observation(self, track_id: int, texts: list[tuple[str, float]]) -> None:
        """Record OCR lines (text, confidence) from one tracked crop."""
        votes = self._tracks.setdefault(track_id, _TrackVotes())
        seen_this_frame: set[str] = set()
        for text, conf in texts:
            if not is_plausible_name(text):
                continue
            name = normalize_vessel_name(text)
            if name in seen_this_frame:
                continue  # one vote per name per frame
            seen_this_frame.add(name)
            votes.votes[name].append(float(conf))

    def result(self, track_id: int, ais_lexicon: list[str]) -> HullVoteResult:
        """Vote over accumulated frames, then Levenshtein-match against the
        AIS name lexicon (corroboration only)."""
        votes = self._tracks.get(track_id)
        if votes is None:
            return HullVoteResult(None, 0.0, 0, None, "insufficient-evidence")
        # Score each candidate: frames it appeared in, weighted by confidence.
        ranked = sorted(
            votes.votes.items(),
            key=lambda kv: (len(kv[1]), sum(kv[1])),
            reverse=True,
        )
        if not ranked:
            return HullVoteResult(None, 0.0, 0, None, "insufficient-evidence")
        best_name, best_confs = ranked[0]
        frames_voted = len(best_confs)
        total_frames = sum(len(v) for v in votes.votes.values())
        share = frames_voted / total_frames if total_frames else 0.0
        if frames_voted < self._min_frames or share < self._min_vote_share:
            return HullVoteResult(
                None, float(np.mean(best_confs)), frames_voted, None,
                "insufficient-evidence",
            )
        match, _ = best_lexicon_match(best_name, ais_lexicon, self._max_levenshtein)
        return HullVoteResult(
            name=best_name,
            confidence=float(np.mean(best_confs)),
            frames_voted=frames_voted,
            ais_lexicon_match=match,
            status="corroborated" if match else "unmatched",
        )

    def drop_track(self, track_id: int) -> None:
        self._tracks.pop(track_id, None)
