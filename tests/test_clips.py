"""Clip selection in the quiz (no repeats) and clips for free-query sources."""
import sys

import pytest

pytest.importorskip("langchain_chroma")
import trivia_gen as tg  # noqa: E402

POOL = {
    "A": {"chunk_id": "S04E10_L61-76", "shortcode": "A", "ig_url": "u/A", "audio_lang": "es",
          "season": "4", "title": "T"},
    "B": {"chunk_id": "S04E10_L61-76", "shortcode": "B", "ig_url": "u/B", "audio_lang": "en",
          "season": 4, "title": "T"},
    "C": {"chunk_id": "S05E01_L1-9", "shortcode": "C", "ig_url": "u/C", "audio_lang": "en",
          "season": 5, "title": "U"},
    "D": {"chunk_id": "S05E01_L10-19", "shortcode": "D", "ig_url": "u/D", "audio_lang": "en",
          "season": 5, "title": "U"},
}


@pytest.fixture(autouse=True)
def pool(monkeypatch):
    monkeypatch.setattr(tg, "_quiz_pool", POOL)


def test_no_repeats_until_the_pool_is_exhausted():
    seen, got = [], []
    for _ in range(2):                     # two full rounds of the English clips
        round_ids = []
        for _ in range(3):
            entry, reset = tg.pick_quiz_chunk("en", seen)
            assert reset is False or not round_ids
            seen = [tg.clip_id(entry["shortcode"])] if reset else seen + [tg.clip_id(entry["shortcode"])]
            round_ids.append(entry["shortcode"])
        assert sorted(round_ids) == ["B", "C", "D"]
        got += round_ids
    entry, reset = tg.pick_quiz_chunk("en", seen)      # everything seen: starts over
    assert reset is True and entry["shortcode"] in "BCD"


def test_clip_of_a_chunk_prefers_the_language_of_the_query():
    assert tg.clip_for_chunk(4, "T", 61, 76, "es")["shortcode"] == "A"
    assert tg.clip_for_chunk("4", "T", "61", "76", "en")["shortcode"] == "B"
    assert tg.clip_for_chunk(5, "U", 1, 9, "es")["shortcode"] == "C"      # only English exists
    assert tg.clip_for_chunk(5, "U", 2, 9, "en") is None                   # other lines
    assert tg.clip_for_chunk(None, "U", 1, 9, "en") is None


def test_real_pool_every_clip_matches_its_own_chunk(monkeypatch):
    monkeypatch.setattr(tg, "_quiz_pool", None)
    pool = tg.load_quiz_pool()
    import re
    for v in pool.values():
        a, b = re.search(r"_L(\d+)-(\d+)$", v["chunk_id"]).groups()
        clip = tg.clip_for_chunk(v["season"], v["title"], a, b, v["audio_lang"])
        assert clip and clip["audio_lang"] == v["audio_lang"]
