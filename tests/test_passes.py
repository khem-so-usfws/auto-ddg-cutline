"""Capture passes and sections come from EXIF times and overlaps."""

from __future__ import annotations

import struct
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from auto_ddg_cutline.benchmark import RunReport
from auto_ddg_cutline.passes import (
    CapturePasses,
    PassSettings,
    capture_time,
    detect_overviews,
    group_passes,
    owned_covers,
    pair_scale,
    read_passes,
)
from auto_ddg_cutline.selection import Routes, add_capture_passes, plan_pass_sections
from auto_ddg_cutline.selection_report import (
    capture_note,
    pass_flags,
    write_selection_report,
)

SETTINGS: PassSettings = PassSettings()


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


def test_pauses_alone_split_passes_without_overlap_evidence() -> None:
    """Without matches, a pause against the shooting rhythm starts a pass."""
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
    }
    with pytest.raises(ValueError, match="greater than 1"):
        PassSettings(1.0)


def test_refinement_keeps_the_initial_pass_numbers(tmp_path: Path) -> None:
    """Saved pass numbers win over regrouping the checked subset."""
    photos: list[Path] = [tmp_path / "a.JPG", tmp_path / "b.JPG"]

    passes: CapturePasses = read_passes(photos, SETTINGS, fixed=[1, 1])

    assert passes.passes == (1, 1) and passes.sections == ()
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


def test_plan_records_passes_overviews_and_flags_cutlines() -> None:
    """Draft pairs get capture details and the report explains them."""
    times: tuple[datetime | None, ...] = (
        datetime(2026, 6, 14, 9, 0, 0),
        datetime(2026, 6, 14, 9, 4, 0),
        datetime(2026, 6, 14, 8, 59, 0),
    )
    evidence: dict[str, Any] = {
        "source": "detected",
        "pairs": 4,
        "smaller_neighbours": 4,
        "median_neighbour_size": 0.3,
    }
    passes: CapturePasses = CapturePasses(
        times,
        (1, 2, None),
        SETTINGS,
        overviews=((2, evidence),),
        overview_passes=((2, 1),),
    )
    plan: dict[str, Any] = {
        "photos": [
            {"index": 0, "name": "A.JPG", "state": "included"},
            {"index": 1, "name": "B.JPG", "state": "included"},
            {"index": 2, "name": "O.JPG", "state": "analyst excluded"},
        ],
        "overlap_pairs": [{"photos": [0, 1], "handoff": {}}, {"photos": [0, 1]}],
        "summary": {},
    }

    add_capture_passes(plan, passes, {1: 3, 2: 4}, frozenset({2}))

    capture: dict[str, Any] = plan["overlap_pairs"][0]["capture"]
    assert capture == {"passes": [1, 2], "seconds_apart": 240.0, "cross_pass": True}
    assert "capture" not in plan["overlap_pairs"][1]
    assert plan["photos"][2]["state"] == "overview" and plan["photos"][2]["overview"]
    assert plan["summary"] == {
        "capture_passes": 2,
        "cross_pass_handoffs": 1,
        "overview_photos": 1,
    }
    assert plan["capture_passes"]["overview_photos"][0]["before_pass"] == 1
    assert plan["capture_passes"]["owned_areas_by_pass"] == {"1": 3, "2": 4}
    note: str = capture_note(capture)
    assert "pass 1 to pass 2, 240 s apart" in note
    flags: str = "".join(pass_flags(plan, plan["photos"]))
    assert "Found 2 capture passes" in flags and "Pass 2: 1 photos from B.JPG" in flags
    assert "O.JPG</a> before pass 1: shows 4 of 4" in flags


def test_launcher_turns_passes_off_only_when_asked(tmp_path: Path) -> None:
    """Passes are on by default; the checkbox adds the worker's off switch."""
    pytest.importorskip("tkinter")
    from auto_ddg_cutline.windows_launcher import AnalysisOptions, job_arguments

    reuse: Path = tmp_path / "run.json"
    base: AnalysisOptions = AnalysisOptions(
        tmp_path, tmp_path, None, reuse=reuse, local_sfm=False
    )
    off: AnalysisOptions = AnalysisOptions(
        tmp_path, tmp_path, None, reuse=reuse, local_sfm=False, capture_passes=False
    )

    assert "--no-capture-passes" not in job_arguments(base)
    assert job_arguments(off)[-1] == "--no-capture-passes"


def test_selection_counts_a_shared_area_from_its_owning_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two equal views of one area: the pass that owns it supplies the count."""
    from test_selection import observation, overlap as full_overlap, views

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

    def plan(passes: CapturePasses | None, rules: Rules = Rules()) -> dict[str, Any]:
        """Run automatic selection with or without capture passes."""
        return build_selection_plan(
            tmp_path / "matches.db",
            photos,
            frames,
            [{"images": [photo.path.name for photo in photos], "inliers": 100}],
            rules,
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
    # An overview named in the rules is never counted, even when it would be.
    ruled: dict[str, Any] = plan(None, Rules(overview=frozenset({0})))
    assert ruled["counting_set"] == [1]
    assert ruled["rules"]["overview"] == [0] and ruled["rules"]["exclude"] == []


def chain(
    seconds: list[float],
    links: dict[tuple[int, int], int],
    overviews: dict[int, dict[str, Any]] | None = None,
) -> CapturePasses:
    """Group photos taken at these offsets with these verified overlaps.

    Args:
        seconds: Capture offsets from the first photo.
        links: Inlier counts keyed by (lower, higher) photo index.
        overviews: Overview photos to leave out of passes.

    Returns:
        The passes found from time and overlap together.
    """
    start: datetime = datetime(2026, 6, 14, 9, 0, 0)
    times: list[datetime | None] = [
        start + timedelta(seconds=offset) for offset in seconds
    ]
    return group_passes(times, SETTINGS, links, overviews)


def test_overlap_keeps_a_pass_together_across_a_long_pause() -> None:
    """A hover far longer than the usual interval does not split linked photos."""
    passes: CapturePasses = chain(
        [0, 3, 300, 303], {(0, 1): 90, (1, 2): 80, (2, 3): 90}
    )

    assert passes.passes == (1, 1, 1, 1) and passes.sections == (1, 1, 1, 1)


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
    assert described["sections_from_passes"][1]["photos"] == [10, 11]


def test_no_overlap_starts_a_section_and_a_pause_starts_a_pass() -> None:
    """New terrain at the usual rhythm is the next rock; after a pause, a new pass."""
    passes: CapturePasses = chain([0, 3, 6, 200], {(0, 1): 90})

    assert passes.passes == (1, 1, 1, 2)
    assert passes.sections == (1, 1, 2, 3)
    assert passes.section_starts[1]["reason"] == "no overlap with the photos before it"
    assert passes.boundaries[1]["reason"] == (
        "194 s pause (usual 3.0 s) and no overlap with the photos before it"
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
    assert passes.boundaries[1]["reason"].startswith("13 s pause (usual 0.4 s)")


def test_overviews_are_found_from_scale_and_left_out_of_passes() -> None:
    """A photo seeing three neighbours at a third of their size is an overview."""
    scales: dict[tuple[int, int], float] = {
        (0, 1): 3.0,
        (0, 2): 3.2,
        (0, 3): 2.8,
        (1, 2): 1.0,
        (2, 3): 1.05,
        # Two small views are not enough to call photo 4 an overview.
        (4, 1): 3.0,
        (4, 2): 3.0,
    }

    found: dict[int, dict[str, Any]] = detect_overviews(scales)

    assert set(found) == {0}
    assert found[0]["smaller_neighbours"] == 3
    passes: CapturePasses = chain(
        [0, 2, 2.4, 2.8], {(1, 2): 900, (2, 3): 900, (0, 1): 600}, found
    )
    assert passes.passes == (None, 1, 1, 1)
    assert passes.overview_passes == ((0, 1),)


def test_pair_scale_recovers_a_zoom() -> None:
    """A similarity fit reports how much larger the second view is."""
    grid: np.ndarray = np.array(
        [(x, y) for x in range(0, 400, 40) for y in range(0, 300, 40)], np.float64
    )

    scale: float | None = pair_scale(grid, grid * 2.5 + 30)

    assert scale is not None and abs(scale - 2.5) < 1e-6
    assert pair_scale(grid[:5], grid[:5]) is None


def pass_routes(overlaps: dict[tuple[int, int], Any]) -> Routes:
    """Routes over four photos whose every checked pair gets a cutline.

    Args:
        overlaps: Overlap evidence by photo pair.

    Returns:
        Routes with the cutline planner replaced by an always-successful check.
    """
    routes: Routes = Routes([None] * 4, {}, overlaps, frozenset())
    routes.check = lambda pair: object()  # type: ignore[method-assign]
    return routes


def test_sections_follow_passes_and_join_where_passes_overlap(tmp_path: Path) -> None:
    """Overlapping passes share one section; separate ones are not failures."""
    times: tuple[datetime | None, ...] = tuple(
        datetime(2026, 6, 14, 9, 0, 0) + timedelta(seconds=offset)
        for offset in (0, 1, 60, 61)
    )
    passes: CapturePasses = CapturePasses(
        times, (1, 1, 2, 2), SETTINGS, sections=(1, 1, 2, 2)
    )
    report: RunReport = RunReport(tmp_path / "run.json", {}, False)
    joined: Routes = pass_routes(
        {(0, 1): overlap(9), (2, 3): overlap(9), (1, 2): overlap(6)}
    )

    sections, chosen, unresolved, _, joins = plan_pass_sections(
        joined, {0, 1, 2, 3}, passes, report
    )

    assert len(sections) == 1 and sections[0]["passes"] == [1, 2]
    assert sections[0]["order"] == [0, 1, 2, 3]
    assert joins == [{"sections": [1, 2], "photos": [1, 2], "cross_pass": True}]
    assert chosen == {(0, 1), (1, 2), (2, 3)} and unresolved == []

    apart: Routes = pass_routes({(0, 1): overlap(9), (2, 3): overlap(9)})
    sections, _, unresolved, _, joins = plan_pass_sections(
        apart, {0, 1, 2, 3}, passes, report
    )

    assert [section["order"] for section in sections] == [[0, 1], [2, 3]]
    assert unresolved == [] and joins == []
