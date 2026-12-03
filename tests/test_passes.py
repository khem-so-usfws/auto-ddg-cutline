"""Capture passes come from EXIF times and steer selection toward one pass."""

from __future__ import annotations

import struct
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from auto_ddg_cutline.passes import (
    CapturePasses,
    PassSettings,
    capture_time,
    group_passes,
    owned_covers,
    read_passes,
)
from auto_ddg_cutline.selection import Routes, add_capture_passes
from auto_ddg_cutline.selection_report import (
    capture_note,
    pass_flags,
    write_selection_report,
)

SETTINGS: PassSettings = PassSettings(gap_seconds=60, moved_warning_seconds=120)


def exif_block(stamp: str, subsec: str | None, order: str) -> bytes:
    """Build a TIFF EXIF block with DateTimeOriginal in the Exif IFD.

    Args:
        stamp: "YYYY:MM:DD HH:MM:SS" capture time.
        subsec: Optional SubSecTimeOriginal digits.
        order: "<" for Intel or ">" for Motorola byte order.

    Returns:
        Bytes starting at the TIFF header.
    """
    header: bytes = (b"II*\x00" if order == "<" else b"MM\x00*") + struct.pack(
        order + "I", 8
    )
    # IFD0 at 8 holds one entry: the Exif IFD pointer.
    exif_offset: int = 8 + 2 + 12 + 4
    ifd0: bytes = (
        struct.pack(order + "H", 1)
        + struct.pack(order + "HHII", 0x8769, 4, 1, exif_offset)
        + struct.pack(order + "I", 0)
    )
    text: bytes = stamp.encode() + b"\x00"
    entries: list[tuple[int, bytes]] = [(0x9003, text)]
    if subsec is not None:
        entries.append((0x9291, subsec.encode() + b"\x00"))
    data_offset: int = exif_offset + 2 + 12 * len(entries) + 4
    table: bytes = struct.pack(order + "H", len(entries))
    payload: bytes = b""
    for tag, value in entries:
        if len(value) <= 4:
            inline: bytes = value.ljust(4, b"\x00")
            table += struct.pack(order + "HHI", tag, 2, len(value)) + inline
        else:
            table += struct.pack(
                order + "HHII", tag, 2, len(value), data_offset + len(payload)
            )
            payload += value
    table += struct.pack(order + "I", 0)
    return header + ifd0 + table + payload


def jpeg_with_exif(path: Path, block: bytes) -> None:
    """Write a real JPEG and insert an EXIF APP1 segment after SOI.

    Args:
        path: Destination file.
        block: TIFF EXIF block.
    """
    ok: bool
    encoded: np.ndarray
    ok, encoded = cv2.imencode(".jpg", np.full((8, 8, 3), 80, dtype=np.uint8))
    assert ok
    raw: bytes = encoded.tobytes()
    body: bytes = b"Exif\x00\x00" + block
    segment: bytes = b"\xff\xe1" + struct.pack(">H", len(body) + 2) + body
    path.write_bytes(raw[:2] + segment + raw[2:])


@pytest.mark.parametrize("order", ["<", ">"])
def test_capture_time_reads_original_time_and_subseconds(
    tmp_path: Path, order: str
) -> None:
    """Both byte orders give DateTimeOriginal with its fraction of a second."""
    photo: Path = tmp_path / "IMG_1.JPG"
    jpeg_with_exif(photo, exif_block("2026:06:14 09:30:05", "25", order))
    plain: Path = tmp_path / "IMG_2.JPG"
    assert cv2.imwrite(str(plain), np.zeros((8, 8, 3), dtype=np.uint8))

    assert capture_time(photo) == datetime(2026, 6, 14, 9, 30, 5, 250000)
    assert capture_time(plain) is None
    assert capture_time(tmp_path / "missing.JPG") is None


def test_passes_split_at_long_gaps_in_time_order() -> None:
    """Gaps longer than the setting start a pass; missing times have none."""
    times: list[datetime | None] = [
        datetime(2026, 6, 14, 9, 0, 0),
        datetime(2026, 6, 14, 9, 0, 3),
        None,
        datetime(2026, 6, 14, 9, 5, 0),
        datetime(2026, 6, 14, 9, 0, 6),
    ]

    passes: CapturePasses = group_passes(times, SETTINGS)

    assert passes.passes == (1, 1, None, 2, 1)
    assert passes.count == 2
    assert passes.cross_pass(0, 3) and not passes.cross_pass(0, 2)
    assert passes.describe_pair(1, 3) == {
        "passes": [1, 2],
        "seconds_apart": 297.0,
        "cross_pass": True,
        "birds_may_have_moved": True,
    }


def test_refinement_keeps_the_initial_pass_numbers(tmp_path: Path) -> None:
    """Saved pass numbers win over regrouping the checked subset."""
    photos: list[Path] = [tmp_path / "a.JPG", tmp_path / "b.JPG"]

    passes: CapturePasses = read_passes(photos, SETTINGS, fixed=[1, 1])

    assert passes.passes == (1, 1)
    with pytest.raises(ValueError, match="do not match"):
        read_passes(photos, SETTINGS, fixed=[1])


def test_each_area_goes_to_the_pass_with_more_views() -> None:
    """Coverage stays with the owning pass, ties go to the earlier pass."""
    passes: CapturePasses = CapturePasses((None,) * 5, (1, 2, 2, 1, None), SETTINGS)
    covers: list[set[str]] = [
        {"ledge", "tie"},
        {"ledge", "tie"},
        {"ledge"},
        {"rock"},
        {"ledge", "rock"},
    ]

    filtered: list[set[str]]
    owned: dict[int, int]
    filtered, owned = owned_covers(covers, passes, frozenset())

    assert filtered == [{"tie"}, {"ledge"}, {"ledge"}, {"rock"}, {"ledge", "rock"}]
    assert owned == {1: 2, 2: 1}
    # An excluded photo cannot tip ownership.
    filtered, _ = owned_covers(covers, passes, frozenset({2}))
    assert "ledge" in filtered[0]


def overlap(confidence: int) -> SimpleNamespace:
    """Stand in for overlap evidence with a given held-out agreement.

    Args:
        confidence: Supported held-out checks out of 10.

    Returns:
        An object with the fields Routes reads.
    """
    return SimpleNamespace(
        first=[1], second=[1], held_out_supported=confidence, held_out_count=10
    )


def test_routes_avoid_a_cross_pass_bridge_when_one_pass_can_connect() -> None:
    """The stronger bridge loses when it belongs to the other pass."""
    overlaps: dict[tuple[int, int], Any] = {
        (0, 1): overlap(10),
        (1, 3): overlap(10),
        (0, 2): overlap(5),
        (2, 3): overlap(5),
    }
    frames: list[Any] = [None] * 4
    plain: Routes = Routes(frames, {}, overlaps, frozenset())
    timed: Routes = Routes(
        frames,
        {},
        overlaps,
        frozenset(),
        passes=CapturePasses((None,) * 4, (1, 2, 1, 1), SETTINGS),
    )

    assert plain.paths(0, 3, {0, 3}) == (0, 1, 3)
    assert timed.paths(0, 3, {0, 3}) == (0, 2, 3)


def test_plan_records_passes_and_flags_cutlines() -> None:
    """Draft pairs get capture details and the report explains them."""
    times: tuple[datetime | None, ...] = (
        datetime(2026, 6, 14, 9, 0, 0),
        datetime(2026, 6, 14, 9, 4, 0),
    )
    passes: CapturePasses = CapturePasses(times, (1, 2), SETTINGS)
    plan: dict[str, Any] = {
        "photos": [{"index": 0, "name": "A.JPG"}, {"index": 1, "name": "B.JPG"}],
        "overlap_pairs": [{"photos": [0, 1], "handoff": {}}, {"photos": [0, 1]}],
        "summary": {},
    }

    add_capture_passes(plan, passes, {1: 3, 2: 4})

    capture: dict[str, Any] = plan["overlap_pairs"][0]["capture"]
    assert capture["cross_pass"] and capture["birds_may_have_moved"]
    assert "capture" not in plan["overlap_pairs"][1]
    assert plan["photos"][1] == {
        "index": 1,
        "name": "B.JPG",
        "capture_time": "2026-06-14T09:04:00",
        "pass": 2,
    }
    assert plan["summary"] == {
        "capture_passes": 2,
        "cross_pass_handoffs": 1,
        "moved_bird_warnings": 1,
    }
    assert plan["capture_passes"]["owned_areas_by_pass"] == {"1": 3, "2": 4}
    note: str = capture_note(capture)
    assert "pass 1 to pass 2" in note and "240 s apart" in note
    flags: str = "".join(pass_flags(plan, plan["photos"]))
    assert "Found 2 capture passes" in flags and "Pass 2: 1 photos from B.JPG" in flags


def test_launcher_passes_only_changed_pass_settings(tmp_path: Path) -> None:
    """Default timings stay implicit; changed ones reach the worker."""
    pytest.importorskip("tkinter")
    from auto_ddg_cutline.windows_launcher import AnalysisOptions, job_arguments

    reuse: Path = tmp_path / "run.json"
    base: AnalysisOptions = AnalysisOptions(
        tmp_path, tmp_path, None, reuse=reuse, local_sfm=False
    )
    changed: AnalysisOptions = AnalysisOptions(
        tmp_path,
        tmp_path,
        None,
        reuse=reuse,
        local_sfm=False,
        pass_gap=0,
        moved_bird_warning=300,
    )

    assert "--pass-gap" not in job_arguments(base)
    assert job_arguments(changed)[-4:] == [
        "--pass-gap",
        "0",
        "--moved-bird-warning",
        "300",
    ]


def test_selection_counts_a_shared_area_from_its_owning_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two equal views of one area: the pass that owns it supplies the count."""
    from test_selection import observation, overlap as full_overlap, views

    from auto_ddg_cutline.benchmark import RunReport
    from auto_ddg_cutline.colmap_model import Photo
    from auto_ddg_cutline.selection import Rules, build_selection_plan
    from auto_ddg_cutline.selection_evidence import CELL_COUNT

    frames: list[Any] = views(2)
    photos: list[Photo] = [
        Photo(frame.path, frame.width, frame.height, f"{index}.png", "digest")
        for index, frame in enumerate(frames)
    ]
    cells: tuple[Any, ...] = tuple(observation(cell) for cell in range(CELL_COUNT))
    shared: Any = full_overlap(cells, cells)
    monkeypatch.setattr(
        "auto_ddg_cutline.selection.indexed_matches",
        lambda _db, _photos, pairs: {pair: shared.preview_points for pair in pairs},
    )
    monkeypatch.setattr(
        "auto_ddg_cutline.selection.analyze_overlap", lambda *_args: shared
    )

    def plan(passes: CapturePasses | None) -> dict[str, Any]:
        """Run automatic selection with or without capture passes."""
        return build_selection_plan(
            tmp_path / "matches.db",
            photos,
            frames,
            [{"images": [photo.path.name for photo in photos], "inliers": 100}],
            Rules(),
            RunReport(tmp_path / "run.json", {}, False),
            passes=passes,
        )

    # The later photo comes from the first pass, so ownership changes the pick.
    times: tuple[datetime | None, ...] = (
        datetime(2026, 6, 14, 9, 9, 0),
        datetime(2026, 6, 14, 9, 0, 0),
    )
    timed: dict[str, Any] = plan(CapturePasses(times, (2, 1), SETTINGS))

    assert plan(None)["counting_set"] == [0]
    assert timed["counting_set"] == [1]
    assert timed["photos"][0]["pass"] == 2
    assert timed["capture_passes"]["owned_areas_by_pass"] == {"1": 2 * CELL_COUNT}
    assert timed["summary"]["capture_passes"] == 2
    write_selection_report(tmp_path, timed, frames)
    page: str = (tmp_path / "selection-plan.html").read_text(encoding="utf-8")
    assert "Counting sections by capture pass" in page
    assert 'class="pass-timeline"' in page and "<th>Pass 2</th>" in page
    assert "Pass of each photo: 1" in page


def chain(seconds: list[float], links: dict[tuple[int, int], int]) -> CapturePasses:
    """Group photos taken at these offsets with these verified overlaps.

    Args:
        seconds: Capture offsets from the first photo.
        links: Inlier counts keyed by (lower, higher) photo index.

    Returns:
        The passes found from time and overlap together.
    """
    start: datetime = datetime(2026, 6, 14, 9, 0, 0)
    times: list[datetime | None] = [
        start + timedelta(seconds=offset) for offset in seconds
    ]
    return group_passes(times, SETTINGS, links)


def test_overlap_keeps_a_pass_together_across_a_long_pause() -> None:
    """A hover longer than the gap setting does not split continuous photos."""
    passes: CapturePasses = chain(
        [0, 3, 300, 303], {(0, 1): 90, (1, 2): 80, (2, 3): 90}
    )

    assert passes.passes == (1, 1, 1, 1)


def test_quick_return_over_the_same_terrain_starts_a_new_pass() -> None:
    """A photo that matches the start of the pass, not its last photos, revisits."""
    offsets: list[float] = [10.0 * index for index in range(10)] + [95.0, 100.0]
    links: dict[tuple[int, int], int] = {(i, i + 1): 90 for i in range(9)}
    links |= {(0, 10): 120, (9, 10): 30, (10, 11): 90, (1, 11): 100}

    passes: CapturePasses = chain(offsets, links)

    assert passes.passes == (1,) * 10 + (2, 2)
    assert passes.boundaries[1] == {
        "pass": 2,
        "photo": 10,
        "reason": "revisits terrain",
        "revisits_photo": 0,
    }
    names: list[str] = [f"IMG_{index}.JPG" for index in range(12)]
    described: dict[str, Any] = passes.describe(names)
    assert described["passes"][1]["started_because"] == (
        "revisits terrain first seen in IMG_0.JPG"
    )


def test_time_gap_splits_only_without_overlap() -> None:
    """No matches and a long gap split; no matches and a short gap continue."""
    passes: CapturePasses = chain([0, 3, 6, 200], {(0, 1): 90})

    assert passes.passes == (1, 1, 1, 2)
    assert passes.boundaries[1]["reason"] == (
        "194 s gap (usual 3.0 s) and no overlap with the photos before it"
    )


def test_short_break_in_rapid_shooting_ends_a_pass_without_overlap() -> None:
    """A 13 s break after 0.4 s intervals splits, as in colony 270-015."""
    offsets: list[float] = [0.4 * index for index in range(10)]
    offsets += [offsets[-1] + 13.4 + 0.4 * index for index in range(10)]
    links: dict[tuple[int, int], int] = {(i, i + 1): 4000 for i in range(19) if i != 9}
    # A weak cross-pass link far back is not enough to keep the pass.
    links[(3, 10)] = 45

    passes: CapturePasses = chain(offsets, links)

    assert passes.passes == (1,) * 10 + (2,) * 10
    assert passes.boundaries[1]["reason"].startswith("13 s gap (usual 0.4 s)")
