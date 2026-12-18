"""Posts with several videos: ids, expansion and downloads (yt-dlp simulated)."""
import json
import subprocess
import types

import pytest

from spanish_align import media

POST = "https://www.instagram.com/criminalsimpsons/p/Df5H-46Ghj8/?img_index=4"
VIDEO = {"formats": [{"vcodec": "avc1"}, {"vcodec": "none"}]}      # audio-only is not the video
IMAGE = {"formats": []}


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "POSTS_CACHE", tmp_path / "posts")
    monkeypatch.setattr(media, "MEDIA_DIR", tmp_path / "media")


def fake_yt_dlp(info, calls):
    def run(cmd, **kw):
        calls.append(cmd)
        return types.SimpleNamespace(stdout=json.dumps(info), stderr="", returncode=0)
    return run


def test_ids_of_reels_and_slides():
    assert media.shortcode_from_url("https://www.instagram.com/reel/CXYZ123/") == "CXYZ123"
    assert media.shortcode_from_url("https://www.instagram.com/reel/CXYZ123/?igsh=abc") == "CXYZ123"
    assert media.shortcode_from_url(POST) == "Df5H-46Ghj8~4"
    assert media.shortcode_from_url("https://www.instagram.com/p/Df5H-46Ghj8/") == "Df5H-46Ghj8"
    assert media.shortcode_from_url("https://www.instagram.com/p/A_b_4/?img_index=2") == "A_b_4~2"
    assert media.url_from_shortcode("Df5H-46Ghj8~4") == \
        "https://www.instagram.com/p/Df5H-46Ghj8/?img_index=4"
    assert media.url_from_shortcode("CXYZ123").endswith("/reel/CXYZ123/")
    assert media.embed_url(POST) == "https://www.instagram.com/p/Df5H-46Ghj8/embed/?img_index=4"
    assert media.embed_url("https://www.instagram.com/reel/X1/") == \
        "https://www.instagram.com/reel/X1/embed"


def test_carousel_keeps_the_videos_only_and_one_call():
    calls = []
    info = {"entries": [IMAGE, VIDEO, IMAGE, VIDEO, VIDEO]}
    run = fake_yt_dlp(info, calls)
    got = media.expand_post(POST, run=run)
    base = "https://www.instagram.com/p/Df5H-46Ghj8/"
    assert got == [f"{base}?img_index={i}" for i in (2, 4, 5)]
    assert media.expand_post(POST, run=run) == got and len(calls) == 1      # cached
    assert [media.shortcode_from_url(u) for u in got] == [f"Df5H-46Ghj8~{i}" for i in (2, 4, 5)]


def test_stops_at_the_last_slide_and_at_the_limit():
    run = fake_yt_dlp({"entries": [VIDEO] * 12}, [])
    assert len(media.expand_post(POST, run=run)) == 9
    assert len(media.expand_post(POST.replace("Df5H", "Other"), max_index=3,
                                 run=fake_yt_dlp({"entries": [VIDEO] * 12}, []))) == 3


def test_single_item_posts_and_reels():
    one = media.expand_post("https://www.instagram.com/p/AAA/", run=fake_yt_dlp(VIDEO, []))
    assert one == ["https://www.instagram.com/p/AAA/"]
    assert media.expand_post("https://www.instagram.com/p/BBB/", run=fake_yt_dlp(IMAGE, [])) == []
    boom = pytest.fail
    reel = "https://www.instagram.com/reel/CCC/"
    assert media.expand_post(reel, run=boom) == [reel]          # no request for reels


def test_unreadable_post_raises():
    run = lambda *a, **k: types.SimpleNamespace(stdout="", stderr="login required", returncode=1)
    with pytest.raises(RuntimeError, match="login required"):
        media.expand_post(POST, run=run)


def test_download_asks_only_for_its_slide(monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    media.download_clip(POST)
    assert calls[0][:5] == ["yt-dlp", "-f", "mp4", "--playlist-items", "4"]
    assert calls[0][calls[0].index("-o") + 1].endswith("Df5H-46Ghj8~4.mp4")
    media.download_clip("https://www.instagram.com/reel/CCC/")
    assert "--playlist-items" not in calls[1]


def test_ingest_command_processes_every_video(monkeypatch, capsys):
    from spanish_align import cli
    seen = []
    monkeypatch.setattr(cli, "expand_post", lambda url, n: {
        POST: [f"https://www.instagram.com/p/Df5H-46Ghj8/?img_index={i}" for i in (2, 3)],
        "https://www.instagram.com/reel/R/": ["https://www.instagram.com/reel/R/"],
        "https://www.instagram.com/p/IMG/": []}[url])
    monkeypatch.setattr(cli, "ingest", lambda url, **kw: seen.append((url, kw["scope"])))
    args = types.SimpleNamespace(
        scope=None, url=None, keep_video=False, redo=False, max_index=9,
        urls=None)
    lines = [f"{POST} S05", "https://www.instagram.com/reel/R/", "https://www.instagram.com/p/IMG/"]
    monkeypatch.setattr(cli.Path, "read_text", lambda self, *a, **k: "\n".join(lines))
    args.urls = "x.txt"
    cli.cmd_ingest(args)
    assert [(media.shortcode_from_url(u), s) for u, s in seen] == [
        ("Df5H-46Ghj8~2", "S05"), ("Df5H-46Ghj8~3", "S05"), ("R", None)]
    assert "the post has no videos" in capsys.readouterr().out
