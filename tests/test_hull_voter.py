"""Hull-name multi-frame voting + AIS-lexicon corroboration tests."""

from cvservice.ocr.hull import HullNameVoter, is_plausible_name
from cvservice.textmatch import best_lexicon_match, levenshtein, normalize_vessel_name


class TestLevenshtein:
    def test_basic(self):
        assert levenshtein("kitten", "sitting") == 3
        assert levenshtein("", "abc") == 3
        assert levenshtein("same", "same") == 0

    def test_best_match_within_distance(self):
        entry, dist = best_lexicon_match(
            "NNS THUDER", ["NNS THUNDER", "SEA EAGLE"], max_distance=1
        )
        assert entry == "NNS THUNDER"
        assert dist == 1

    def test_beyond_distance_returns_none(self):
        entry, _ = best_lexicon_match("XXXX", ["NNS THUNDER"], max_distance=2)
        assert entry is None

    def test_tie_is_ambiguous(self):
        entry, _ = best_lexicon_match("ABC", ["ABD", "ABE"], max_distance=1)
        assert entry is None  # tie -> no match, never a guess


class TestNamePlausibility:
    def test_plausible(self):
        assert is_plausible_name("NNS THUNDER")
        assert is_plausible_name("MT LAGOS STAR")

    def test_rejects_draft_marks_and_noise(self):
        assert not is_plausible_name("IMO 9074729")
        assert not is_plausible_name("NO SMOKING")
        assert not is_plausible_name("123456")
        assert not is_plausible_name("X")


class TestHullNameVoter:
    def test_majority_vote_corroborates_ais(self):
        voter = HullNameVoter(min_frames=3)
        obs = [
            [("NNS THUNDER", 0.9)],
            [("NNS THUNDER", 0.85)],
            [("NNS THUNOER", 0.6)],   # OCR slip -> different candidate
            [("NNS THUNDER", 0.88)],
        ]
        for o in obs:
            voter.add_observation(7, o)
        result = voter.result(7, ["NNS THUNDER"])
        assert result.name == "NNS THUNDER"
        assert result.frames_voted == 3
        assert result.status == "corroborated"
        assert result.ais_lexicon_match == "NNS THUNDER"

    def test_unmatched_when_not_in_lexicon(self):
        voter = HullNameVoter(min_frames=2)
        for _ in range(3):
            voter.add_observation(1, [("GHOST SHIP", 0.9)])
        result = voter.result(1, ["NNS THUNDER"])
        assert result.status == "unmatched"
        assert result.ais_lexicon_match is None

    def test_insufficient_evidence(self):
        voter = HullNameVoter(min_frames=3)
        voter.add_observation(2, [("NNS THUNDER", 0.9)])
        result = voter.result(2, ["NNS THUNDER"])
        assert result.status == "insufficient-evidence"
        assert result.name is None

    def test_no_majority_insufficient(self):
        voter = HullNameVoter(min_frames=2, min_vote_share=0.6)
        voter.add_observation(3, [("ALPHA", 0.9)])
        voter.add_observation(3, [("BRAVO", 0.9)])
        result = voter.result(3, [])
        assert result.status == "insufficient-evidence"

    def test_normalize(self):
        assert normalize_vessel_name("  nns-thunder! ") == "NNS THUNDER"
