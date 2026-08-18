"""Tests for the single download and the temp directory that always dies.

Two properties carry this module, and both are invisible when broken:

**Exactly one yt-dlp invocation per video.** A second, audio-only fetch doubles
the network cost and can land on a different rendition, and nothing downstream
would ever notice. `CountingRunner` counts invocations by tool, so the assertion
is on the calls rather than on the wall clock.

**The temp directory is gone on every exit path, and nothing else is.** These
tests inject an exception at each of the three points the orchestrator can fail
between -- the fetch, transcription, frame sampling -- and check both halves:
`tmp_dir` is gone, *and* the partial bundle's `transcript.md` and `frames/` are
still on disk byte-for-byte. Cleanup handed the wrong path passes the first half
and is a data-loss bug on the path least likely to be exercised by hand.

The download is faked, not performed. `FakeYtDlp` parses the real
`download_command` output template and copies a generated video into place, so
the arguments under test are the arguments production uses; ffprobe and ffmpeg
run for real against that file, because "what height did we actually get" and
"is this 16 kHz mono" are questions about pixels and samples, not about
plumbing.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest
from fixtures import media as fixtures

from yt2k.media import (
    AUDIO_NAME,
    VIDEO_STEM,
    Media,
    MediaError,
    MediaToolNotFound,
    audio_command,
    download_command,
    extract_audio,
    fetched_media,
    probe_height,
    run_command,
    ytdlp_argv,
)
from yt2k.types import VideoRef

# --------------------------------------------------------------------------- #
# Doubles
# --------------------------------------------------------------------------- #


def tool_of(argv: Sequence[str]) -> str:
    """Which tool an argument list invokes.

    yt-dlp is reached either as its console script or as `python -m yt_dlp`,
    depending on what is on PATH, so "was this a download?" is a question about
    the first two arguments rather than about argv[0].
    """
    joined = " ".join(argv[:2])
    for name in ("yt-dlp", "yt_dlp"):
        if name in joined:
            return "yt-dlp"
    return Path(argv[0]).name


class CountingRunner:
    """Records every command, and counts them by tool.

    Delegates to whatever `inner` is -- the real `run_command` for ffmpeg and
    ffprobe, a fake for the download -- so a test can count invocations without
    also having to simulate the tools.
    """

    def __init__(self, inner=run_command) -> None:
        self.inner = inner
        self.calls: list[list[str]] = []

    def __call__(self, argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(argv))
        return self.inner(argv)

    def count(self, tool: str) -> int:
        return sum(1 for argv in self.calls if tool_of(argv) == tool)

    def argv_for(self, tool: str) -> list[list[str]]:
        return [argv for argv in self.calls if tool_of(argv) == tool]


class FakeYtDlp:
    """Stands in for the download; everything else runs for real.

    Reads the `-o` template out of the command line it is given and writes the
    source video to the path that template names, which is what makes the test
    exercise `download_command`'s own arguments rather than a restatement of
    them.
    """

    def __init__(self, source: Path, *, returncode: int = 0, stderr: str = "") -> None:
        self.source = source
        self.returncode = returncode
        self.stderr = stderr

    def __call__(self, argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if tool_of(argv) != "yt-dlp":
            return run_command(argv)
        if self.returncode == 0:
            template = Path(argv[argv.index("-o") + 1])
            destination = template.with_name(
                template.name.replace("%(ext)s", self.source.suffix.lstrip("."))
            )
            shutil.copyfile(self.source, destination)
        return subprocess.CompletedProcess(
            list(argv), self.returncode, stdout="", stderr=self.stderr
        )


class Boom(RuntimeError):
    """The injected failure. A distinct type so a test cannot pass on a real one."""


def digest_tree(root: Path) -> dict[str, str]:
    """Every file under `root`, by relative path, with its sha256.

    Compared before and after a failure, this is the "byte-identical" half of
    the cleanup assertion -- a bundle that survived deletion but was rewritten
    would pass an existence check and fail this one.
    """
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    """A partial bundle: what is already on disk when a later stage fails.

    Deliberately a sibling of the media temp root rather than somewhere far
    away. Cleanup that walks upwards, or that rebuilds a path from the video id,
    finds this.
    """
    root = tmp_path / "library" / "some-channel" / "a-talk"
    (root / "frames").mkdir(parents=True)
    (root / "transcript.md").write_text("# Transcript\n\n[00:00] Hello.\n", encoding="utf-8")
    (root / "frames" / "t000012.jpg").write_bytes(b"\xff\xd8\xff\xe0 not really a jpeg")
    return root


@pytest.fixture
def tmp_root(tmp_path: Path) -> Path:
    """Where per-video media directories are created. Outside the library root."""
    return tmp_path / "media-tmp"


@pytest.fixture
def source_video(tmp_path: Path) -> Path:
    """A real 180-tall H.264 file for the fake download to hand back."""
    try:
        return fixtures.synthetic_video(tmp_path / "source", height=180)
    except fixtures.FixtureUnavailable as exc:  # pragma: no cover -- machine-dependent
        pytest.skip(str(exc))


# --------------------------------------------------------------------------- #
# Command construction
# --------------------------------------------------------------------------- #


def test_download_command_caps_the_height(video_ref: VideoRef, tmp_path: Path):
    argv = download_command(video_ref, max_height=720, dest=tmp_path)
    selector = argv[argv.index("-f") + 1]
    assert "height<=720" in selector
    assert selector.count("height<=720") == 2, "every branch of the selector must be capped"


def test_download_selector_has_no_uncapped_fallback(video_ref: VideoRef, tmp_path: Path):
    """A trailing `/b` would hand back 2160p whenever the cap matched nothing.

    Silently exceeding the cap is worse than failing: the cap bounds disk and
    decode time, and `Media.height` would then record a number nobody asked for.
    """
    argv = download_command(video_ref, max_height=1080, dest=tmp_path)
    selector = argv[argv.index("-f") + 1]
    for branch in selector.split("/"):
        assert "height<=1080" in branch, f"uncapped branch {branch!r} in {selector!r}"


def test_download_command_refuses_to_expand_a_playlist(video_ref: VideoRef, tmp_path: Path):
    """`&list=` on a watch URL pulls the whole playlist without this flag."""
    assert "--no-playlist" in download_command(video_ref, max_height=1080, dest=tmp_path)


def test_download_command_writes_only_into_dest(video_ref: VideoRef, tmp_path: Path):
    argv = download_command(video_ref, max_height=1080, dest=tmp_path)
    template = Path(argv[argv.index("-o") + 1])
    assert template.parent == tmp_path
    assert template.name == f"{VIDEO_STEM}.%(ext)s"


#: A YouTube-shaped format ladder, in the order yt-dlp's selector expects to
#: receive it: ascending quality, audio-only first. `build_format_selector`
#: returns a function that takes "best" to mean the *last* match, because in the
#: real flow the list has already been sorted -- hand it a descending list and
#: every assertion below inverts while still looking plausible.
FORMAT_LADDER = [
    {"format_id": "140", "ext": "m4a", "vcodec": "none", "acodec": "mp4a.40.2",
     "abr": 128, "tbr": 128, "url": "u", "protocol": "https"},
    {"format_id": "18", "ext": "mp4", "width": 640, "height": 360, "fps": 30,
     "tbr": 600, "vcodec": "avc1.42001E", "acodec": "mp4a.40.2", "url": "u",
     "protocol": "https"},
    {"format_id": "136", "ext": "mp4", "width": 1280, "height": 720, "fps": 30,
     "tbr": 2000, "vcodec": "avc1.4d401f", "acodec": "none", "url": "u",
     "protocol": "https"},
    {"format_id": "137", "ext": "mp4", "width": 1920, "height": 1080, "fps": 30,
     "tbr": 4000, "vcodec": "avc1.640028", "acodec": "none", "url": "u",
     "protocol": "https"},
]


def select(selector: str) -> list[str]:
    """What the installed yt-dlp would download, given `selector`.

    Offline, against yt-dlp's own parser and selection function rather than
    against a restatement of what they do. A selector string is a small
    language; asserting on the text of one only proves it was spelled the way
    the test expected it to be spelled.
    """
    from yt_dlp import YoutubeDL

    chosen = YoutubeDL({"quiet": True, "simulate": True}).build_format_selector(selector)
    return [
        f["format_id"]
        for f in chosen({"formats": FORMAT_LADDER, "incomplete_formats": False})
    ]


def selector_for(video_ref: VideoRef, max_height: int, tmp_path: Path) -> str:
    argv = download_command(video_ref, max_height=max_height, dest=tmp_path)
    return argv[argv.index("-f") + 1]


def test_the_selector_parses_as_yt_dlp_reads_it(video_ref: VideoRef, tmp_path: Path):
    """A malformed selector is a `SyntaxError` from `build_format_selector`, and
    at run time it is a failure per video that nothing here would have caught."""
    assert select(selector_for(video_ref, 1080, tmp_path))


@pytest.mark.parametrize(
    ("cap", "expected"),
    [
        (1080, ["137+140"]),  # best video under the cap, merged with best audio
        (720, ["136+140"]),  # 1080p exists and is not taken
        (360, ["18"]),  # no separate video stream this low: the combined format
        (240, []),  # nothing satisfies the cap -- yt-dlp exits, no download
    ],
)
def test_the_cap_decides_what_yt_dlp_would_download(
    cap: int, expected: list[str], video_ref: VideoRef, tmp_path: Path
):
    """The cap tested through yt-dlp's own selection, not through the string.

    The 240 row is the one worth reading twice: an empty selection is yt-dlp
    exiting with "Requested format is not available", which `fetched_media`
    turns into a per-video `MediaError`. A selector with a bare `/b` fallback
    would return the 1080p rendition there instead, silently.
    """
    assert select(selector_for(video_ref, cap, tmp_path)) == expected


def test_ytdlp_argv_is_runnable():
    """Either the console script or `python -m yt_dlp`; both must actually work."""
    result = run_command([*ytdlp_argv(), "--version"])
    assert result.returncode == 0
    assert result.stdout.strip()


def test_audio_command_asks_for_what_whisper_wants(tmp_path: Path):
    argv = audio_command(tmp_path / "video.mp4", tmp_path / AUDIO_NAME)
    assert argv[argv.index("-ar") + 1] == "16000"
    assert argv[argv.index("-ac") + 1] == "1"
    assert argv[argv.index("-c:a") + 1] == "pcm_s16le"
    assert "-vn" in argv


# --------------------------------------------------------------------------- #
# One download per video
# --------------------------------------------------------------------------- #


def test_exactly_one_download_per_video(
    video_ref: VideoRef, source_video: Path, tmp_root: Path
):
    """Fetch *and* audio extraction together must invoke yt-dlp exactly once.

    The regression this catches is the old audio-only fetch coming back as
    `yt-dlp -x` inside `extract_audio`, which works, costs twice the bandwidth,
    and can transcribe a different rendition from the one the frames come from.
    """
    runner = CountingRunner(FakeYtDlp(source_video))
    with fetched_media(video_ref, max_height=1080, tmp_root=tmp_root, runner=runner) as media:
        audio = extract_audio(media, runner=runner)
        assert audio.exists()
        # A second fetch that went around the runner rather than through it
        # would still have to leave its output somewhere. Two files, both
        # accounted for.
        assert sorted(p.name for p in media.tmp_dir.iterdir()) == [
            AUDIO_NAME,
            media.video.name,
        ]

    assert runner.count("yt-dlp") == 1
    assert runner.count("ffmpeg") == 1, "audio must come from ffmpeg, not a second fetch"


def test_audio_is_extracted_from_the_downloaded_file(
    video_ref: VideoRef, source_video: Path, tmp_root: Path
):
    """Not from the URL: the ffmpeg input must be the file already on disk."""
    runner = CountingRunner(FakeYtDlp(source_video))
    with fetched_media(video_ref, max_height=1080, tmp_root=tmp_root, runner=runner) as media:
        extract_audio(media, runner=runner)
        ffmpeg_argv = runner.argv_for("ffmpeg")[0]
        assert ffmpeg_argv[ffmpeg_argv.index("-i") + 1] == str(media.video)
        assert video_ref.url not in ffmpeg_argv


def test_extracted_audio_is_16k_mono_pcm_inside_tmp_dir(
    video_ref: VideoRef, source_video: Path, tmp_root: Path
):
    """Asserted against the samples, not against the arguments that asked for them."""
    with fetched_media(
        video_ref, max_height=1080, tmp_root=tmp_root, runner=FakeYtDlp(source_video)
    ) as media:
        audio = extract_audio(media)
        assert audio.parent == media.tmp_dir
        probe = run_command(
            [
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=sample_rate,channels,codec_name",
                "-of", "json", str(audio),
            ]
        )
        stream = json.loads(probe.stdout)["streams"][0]

    assert stream["sample_rate"] == "16000"
    assert stream["channels"] == 1
    assert stream["codec_name"] == "pcm_s16le"


# --------------------------------------------------------------------------- #
# Height
# --------------------------------------------------------------------------- #


def test_height_records_what_was_obtained_not_what_was_asked_for(
    video_ref: VideoRef, source_video: Path, tmp_root: Path
):
    """A video whose best format is 180p under a 1080 cap records 180.

    Provenance has to say what was used. Taking the number from `max_height`
    passes every other test in this file.
    """
    with fetched_media(
        video_ref, max_height=1080, tmp_root=tmp_root, runner=FakeYtDlp(source_video)
    ) as media:
        assert media.height == 180


def test_probe_height_reads_the_file(tmp_path: Path):
    try:
        video = fixtures.synthetic_video(tmp_path, height=240, seconds=1.0)
    except fixtures.FixtureUnavailable as exc:  # pragma: no cover -- machine-dependent
        pytest.skip(str(exc))
    assert probe_height(video) == 240


def test_probe_height_rejects_a_file_with_no_video_stream(tmp_path: Path):
    audio_only = fixtures.tone_wav(tmp_path)
    with pytest.raises(MediaError, match="no video stream height"):
        probe_height(audio_only)


# --------------------------------------------------------------------------- #
# Teardown: the success path
# --------------------------------------------------------------------------- #


def test_tmp_dir_is_removed_on_the_success_path(
    video_ref: VideoRef, source_video: Path, tmp_root: Path, bundle: Path
):
    """The fourth of M4's four cases. The bundle is checked here too: cleanup
    that deletes too much does not wait for a failure to do it."""
    before = digest_tree(bundle)

    with fetched_media(
        video_ref, max_height=1080, tmp_root=tmp_root, runner=FakeYtDlp(source_video)
    ) as media:
        captured = media.tmp_dir
        assert captured.is_dir()
        assert media.video.parent == captured
        extract_audio(media)

    assert not captured.exists()
    assert list(tmp_root.iterdir()) == []
    assert digest_tree(bundle) == before


def test_tmp_root_is_created_if_absent(
    video_ref: VideoRef, source_video: Path, tmp_root: Path
):
    assert not tmp_root.exists()
    with fetched_media(
        video_ref, max_height=1080, tmp_root=tmp_root, runner=FakeYtDlp(source_video)
    ):
        pass
    assert tmp_root.is_dir()


def test_two_videos_do_not_share_a_directory(
    video_ref: VideoRef, source_video: Path, tmp_root: Path
):
    """Per-video, so a second video cannot delete the first one's download."""
    seen = []
    for _ in range(2):
        with fetched_media(
            video_ref, max_height=1080, tmp_root=tmp_root, runner=FakeYtDlp(source_video)
        ) as media:
            seen.append(media.tmp_dir)
    assert seen[0] != seen[1]


def test_teardown_removes_only_its_own_directory(
    video_ref: VideoRef, source_video: Path, tmp_root: Path
):
    """Another video's directory under the same root must survive."""
    tmp_root.mkdir(parents=True)
    neighbour = tmp_root / "yt2k-other-video-abcdef"
    neighbour.mkdir()
    (neighbour / "video.mp4").write_bytes(b"not mine")

    with fetched_media(
        video_ref, max_height=1080, tmp_root=tmp_root, runner=FakeYtDlp(source_video)
    ):
        pass

    assert (neighbour / "video.mp4").read_bytes() == b"not mine"


# --------------------------------------------------------------------------- #
# Teardown: the failure paths
# --------------------------------------------------------------------------- #


def test_tmp_dir_is_removed_when_the_download_fails(
    video_ref: VideoRef, source_video: Path, tmp_root: Path, bundle: Path
):
    """The directory exists before the fetch runs, so this is the ordering test.

    A `mkdtemp` inside the `try` would leak here, and a fetch that fails is the
    single most likely thing to happen in this module.
    """
    before = digest_tree(bundle)
    runner = FakeYtDlp(source_video, returncode=1, stderr="ERROR: video unavailable")

    with (
        pytest.raises(MediaError, match="video unavailable"),
        fetched_media(video_ref, max_height=1080, tmp_root=tmp_root, runner=runner),
    ):
        pytest.fail("the body must not run when the download failed")

    assert list(tmp_root.iterdir()) == []
    assert digest_tree(bundle) == before


@pytest.mark.parametrize("stage", ["transcribe", "frames"])
def test_tmp_dir_is_removed_when_a_later_stage_raises(
    stage: str, video_ref: VideoRef, source_video: Path, tmp_root: Path, bundle: Path
):
    """The orchestrator holds this open across transcription and frame sampling.

    Both are inside the `with`, so both are simulated the same way: raise where
    that stage would, then assert the directory is gone and the bundle is not.
    """
    before = digest_tree(bundle)
    captured: dict[str, Path] = {}

    with pytest.raises(Boom), fetched_media(
        video_ref, max_height=1080, tmp_root=tmp_root, runner=FakeYtDlp(source_video)
    ) as media:
        captured["tmp_dir"] = media.tmp_dir
        if stage == "transcribe":
            raise Boom("whisper died")
        extract_audio(media)  # transcription got as far as its input
        raise Boom("frame sampling died")

    assert not captured["tmp_dir"].exists()
    assert list(tmp_root.iterdir()) == []
    assert digest_tree(bundle) == before
    assert (bundle / "transcript.md").is_file()
    assert (bundle / "frames" / "t000012.jpg").is_file()


def test_a_failure_inside_the_body_is_not_swallowed(
    video_ref: VideoRef, source_video: Path, tmp_root: Path
):
    """Cleanup must not replace the exception that is on its way out.

    `shutil.rmtree(..., ignore_errors=True)` is what buys this; a bare rmtree in
    the `finally` can raise over the top of the real failure and leave the
    orchestrator recording the wrong `failed_stage`.
    """
    with pytest.raises(Boom, match="the real problem"), fetched_media(
        video_ref, max_height=1080, tmp_root=tmp_root, runner=FakeYtDlp(source_video)
    ) as media:
        # The body removed the directory itself: teardown now has nothing to
        # delete, which must not become an error of its own.
        shutil.rmtree(media.tmp_dir)
        raise Boom("the real problem")


def test_download_that_writes_nothing_is_an_error(
    video_ref: VideoRef, tmp_root: Path
):
    """Exit 0 with no output file. Yielding a `Media` pointing at nothing would
    surface three stages later as an unreadable video."""

    def silent_success(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(list(argv), 0, stdout="", stderr="")

    with pytest.raises(MediaError, match="wrote no video"), fetched_media(
        video_ref, max_height=1080, tmp_root=tmp_root, runner=silent_success
    ):
        pytest.fail("unreachable")

    assert list(tmp_root.iterdir()) == []


def test_merge_intermediates_do_not_confuse_the_lookup(
    video_ref: VideoRef, source_video: Path, tmp_root: Path
):
    """yt-dlp leaves `video.f299.mp4` beside `video.mp4` when a merge is kept.

    The finished file is the one whose stem is exactly `video`; picking the
    first glob match instead would hand the frame stage a video-only fragment
    with no audio, which transcribes to silence.
    """

    def with_leftovers(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if tool_of(argv) != "yt-dlp":
            return run_command(argv)
        template = Path(argv[argv.index("-o") + 1])
        shutil.copyfile(source_video, template.with_name(f"{VIDEO_STEM}.mp4"))
        shutil.copyfile(source_video, template.with_name(f"{VIDEO_STEM}.f299.mp4"))
        return subprocess.CompletedProcess(list(argv), 0, stdout="", stderr="")

    with fetched_media(
        video_ref, max_height=1080, tmp_root=tmp_root, runner=with_leftovers
    ) as media:
        assert media.video.name == f"{VIDEO_STEM}.mp4"


# --------------------------------------------------------------------------- #
# Tool problems
# --------------------------------------------------------------------------- #


def test_a_missing_tool_is_named(tmp_path: Path):
    with pytest.raises(MediaToolNotFound, match="not installed or not on PATH"):
        run_command([str(tmp_path / "definitely-not-a-tool"), "--version"])


def test_extract_audio_without_a_downloaded_file(tmp_path: Path):
    media = Media(video=tmp_path / "gone.mp4", tmp_dir=tmp_path, height=1080)
    with pytest.raises(MediaError, match="no downloaded video"):
        extract_audio(media)


def test_ffmpeg_failure_names_the_tool(tmp_path: Path):
    """A corrupt input must fail loudly here rather than produce a zero-byte wav."""
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"this is not a video")
    media = Media(video=broken, tmp_dir=tmp_path, height=180)
    with pytest.raises(MediaError, match="ffmpeg audio extraction"):
        extract_audio(media)


def test_media_is_frozen(tmp_path: Path):
    """`Media` names a directory that is about to be deleted. Rebinding `tmp_dir`
    on a live instance is how teardown ends up pointed somewhere else."""
    media = Media(video=tmp_path / "v.mp4", tmp_dir=tmp_path, height=720)
    with pytest.raises(AttributeError):
        media.tmp_dir = tmp_path.parent  # type: ignore[misc]
