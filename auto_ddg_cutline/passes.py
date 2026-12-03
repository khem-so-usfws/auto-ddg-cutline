"""Group photos into capture passes and sections from EXIF times and overlaps.

A colony is often photographed on more than one circuit, and one circuit can
cover several rocks. Photos from different passes can show the same ledge from
very different angles. This module reads capture times without extra
dependencies, recognizes overview photos taken from further away, splits the
rest into passes and continuous sections, and gives each documented area to
one pass so the counting set avoids mixing views.
"""

from __future__ import annotations

import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any, Final, TypeVar

import cv2
import numpy as np
from numpy.typing import NDArray

DEFAULT_PAUSE_FACTOR: Final[float] = 5.0
# A pause must also last this long, so jitter in rapid shooting never splits.
MIN_PAUSE_SECONDS: Final[float] = 2.0
# The usual shooting interval is the median of this many preceding intervals.
ROLLING_INTERVALS: Final[int] = 10
# Inliers for two photos to count as overlapping, as in strong shortlist links.
MIN_LINK_INLIERS: Final[int] = 24
# A photo can follow a blurred or sky-only frame and still continue its run.
LOOKBACK_PHOTOS: Final[int] = 3
# Matching a photo at least this far back in the pass means the terrain repeats.
REVISIT_BACK_PHOTOS: Final[int] = 8
# An overview shows most of its neighbours at under this fraction of their size.
OVERVIEW_SCALE: Final[float] = 0.5
OVERVIEW_MIN_PAIRS: Final[int] = 3
OVERVIEW_SHARE: Final[float] = 0.75
MIN_SCALE_MATCHES: Final[int] = 12
SCALE_RANSAC_PX: Final[float] = 8.0
# EXIF lives in an APP1 segment of at most 64 KiB, after any APP0 or ICC
# profile segments, so read enough to pass a few of those.
JPEG_HEADER_BYTES: Final[int] = 512 * 1024
TIFF_HEADER_BYTES: Final[int] = 1024 * 1024
EXIF_IFD_POINTER: Final[int] = 0x8769
DATE_TIME_ORIGINAL: Final[int] = 0x9003
DATE_TIME_DIGITIZED: Final[int] = 0x9004
DATE_TIME: Final[int] = 0x0132
SUBSEC_ORIGINAL: Final[int] = 0x9291
SUBSEC_DIGITIZED: Final[int] = 0x9292
SUBSEC_TIME: Final[int] = 0x9290
ASCII_TYPE: Final[int] = 2
LONG_TYPE: Final[int] = 4
EXIF_TIME_FORMAT: Final[str] = "%Y:%m:%d %H:%M:%S"

Item = TypeVar("Item")


@dataclass(frozen=True)
class PassSettings:
    """How long a break must be, relative to the shooting rhythm, to end a pass.

    Attributes:
        pause_factor: Without overlap, a gap longer than this many times the
            usual shooting interval (and at least MIN_PAUSE_SECONDS) starts a
            new pass.
    """

    pause_factor: float = DEFAULT_PAUSE_FACTOR

    def __post_init__(self) -> None:
        """Reject a factor that cannot describe a pause."""
        if not self.pause_factor > 1:
            raise ValueError("The pass pause factor must be greater than 1.")


@dataclass(frozen=True)
class CapturePasses:
    """Capture time, pass and section for every input photo.

    Attributes:
        times: EXIF capture time per photo, or None when it is missing.
        passes: One-based pass number per photo; None without a time or for
            an overview.
        settings: Pause factor used to build the passes.
        boundaries: The photo and reason that started each pass.
        sections: One-based continuous run per photo, numbered across passes;
            empty when sections were not built, such as in a refinement.
        section_starts: The photo, pass and reason that started each section.
        overviews: Overview photo indices with the evidence that marked them.
        overview_passes: The pass each overview photo was taken before.
    """

    times: tuple[datetime | None, ...]
    passes: tuple[int | None, ...]
    settings: PassSettings
    boundaries: tuple[dict[str, Any], ...] = ()
    sections: tuple[int | None, ...] = ()
    section_starts: tuple[dict[str, Any], ...] = ()
    overviews: tuple[tuple[int, dict[str, Any]], ...] = ()
    overview_passes: tuple[tuple[int, int | None], ...] = ()

    @property
    def count(self) -> int:
        """Number of passes found."""
        return len({number for number in self.passes if number is not None})

    @property
    def overview_indices(self) -> frozenset[int]:
        """Photos recognized or listed as overviews."""
        return frozenset(index for index, _ in self.overviews)

    def cross_pass(self, first: int, second: int) -> bool:
        """Check whether two photos are known to come from different passes.

        Args:
            first: Index of one photo.
            second: Index of the other photo.

        Returns:
            True only when both passes are known and differ.
        """
        a: int | None = self.passes[first]
        b: int | None = self.passes[second]
        return a is not None and b is not None and a != b

    def seconds_apart(self, first: int, second: int) -> float | None:
        """Measure the capture interval between two photos.

        Args:
            first: Index of one photo.
            second: Index of the other photo.

        Returns:
            Absolute seconds between captures, or None if a time is missing.
        """
        a: datetime | None = self.times[first]
        b: datetime | None = self.times[second]
        if a is None or b is None:
            return None
        return abs((b - a).total_seconds())

    def describe_pair(self, first: int, second: int) -> dict[str, Any]:
        """Summarize capture timing for one cutline pair.

        Args:
            first: Index of one photo.
            second: Index of the other photo.

        Returns:
            Pass numbers, the interval, and whether the line joins two passes.
        """
        apart: float | None = self.seconds_apart(first, second)
        return {
            "passes": [self.passes[first], self.passes[second]],
            "seconds_apart": None if apart is None else round(apart, 1),
            "cross_pass": self.cross_pass(first, second),
        }

    def describe(self, names: list[str]) -> dict[str, Any]:
        """Summarize passes, sections and overviews for selection-plan.json.

        Args:
            names: Photo filenames in index order.

        Returns:
            Settings, each pass and section with its photos and start reason,
            overview photos, and photos without times.
        """

        def reason(item: dict[str, Any]) -> str:
            """Spell out a start reason with the photo it refers to."""
            text: str = item["reason"]
            if "revisits_photo" in item:
                text += f' first seen in {names[item["revisits_photo"]]}'
            return text

        def by_time(indices: list[int]) -> list[int]:
            """Order photos as they were taken."""
            return sorted(indices, key=lambda i: (self.times[i] or datetime.max, i))

        members: dict[int, list[int]] = defaultdict(list)
        for index, number in enumerate(self.passes):
            if number is not None:
                members[number].append(index)
        reasons: dict[int, str] = {
            item["pass"]: reason(item) for item in self.boundaries
        }
        rows: list[dict[str, Any]] = []
        for number in sorted(members):
            indices: list[int] = by_time(members[number])
            stamps: list[datetime] = [
                time for time in (self.times[i] for i in indices) if time is not None
            ]
            rows.append(
                {
                    "pass": number,
                    "photos": indices,
                    "first_photo": names[indices[0]],
                    "start": min(stamps).isoformat(),
                    "end": max(stamps).isoformat(),
                    "started_because": reasons.get(number, ""),
                }
            )
        runs: dict[int, list[int]] = defaultdict(list)
        for index, number in enumerate(self.sections):
            if number is not None:
                runs[number].append(index)
        sections: list[dict[str, Any]] = [
            {
                "section": item["section"],
                "pass": item["pass"],
                "photos": by_time(runs[item["section"]]),
                "started_because": reason(item),
            }
            for item in self.section_starts
        ]
        before: dict[int, int | None] = dict(self.overview_passes)
        overviews: list[dict[str, Any]] = [
            {
                "photo": index,
                "name": names[index],
                "before_pass": before.get(index),
                **evidence,
            }
            for index, evidence in self.overviews
        ]
        return {
            "pause_factor": self.settings.pause_factor,
            "passes": rows,
            "sections_from_passes": sections,
            "overview_photos": overviews,
            "photos_without_capture_time": [
                index for index, time in enumerate(self.times) if time is None
            ],
        }


class ExifReader:
    """Read TIFF-structured EXIF entries from a byte buffer.

    Args:
        data: Bytes starting at the TIFF header.
    """

    def __init__(self, data: bytes) -> None:
        """Detect the byte order from the TIFF header."""
        if data[:4] not in (b"II*\x00", b"MM\x00*"):
            raise ValueError("Not a TIFF header.")
        self.data: bytes = data
        self.order: str = "<" if data[:2] == b"II" else ">"

    def unpack(self, form: str, offset: int) -> tuple[Any, ...]:
        """Decode a fixed structure at an offset.

        Args:
            form: struct format without the byte-order prefix.
            offset: Position within the TIFF buffer.

        Returns:
            The decoded values.
        """
        return struct.unpack_from(self.order + form, self.data, offset)

    def entries(self, offset: int) -> dict[int, tuple[int, int, int]]:
        """List one IFD's tags.

        Args:
            offset: Position of the IFD.

        Returns:
            Tag to (type, count, entry offset).
        """
        count: int = self.unpack("H", offset)[0]
        found: dict[int, tuple[int, int, int]] = {}
        for number in range(count):
            entry: int = offset + 2 + 12 * number
            tag: int
            kind: int
            values: int
            tag, kind, values = self.unpack("HHI", entry)
            found[tag] = (kind, values, entry)
        return found

    def text(self, entry: tuple[int, int, int] | None) -> str | None:
        """Read an ASCII tag value.

        Args:
            entry: Tag entry from `entries`, if present.

        Returns:
            The text without trailing NULs and spaces, or None.
        """
        if entry is None or entry[0] != ASCII_TYPE:
            return None
        kind: int
        count: int
        position: int
        kind, count, position = entry
        # Values up to four bytes are stored inside the entry itself.
        start: int = position + 8 if count <= 4 else self.unpack("I", position + 8)[0]
        raw: bytes = self.data[start : start + count]
        return raw.split(b"\x00", 1)[0].decode("ascii", "replace").strip() or None

    def long(self, entry: tuple[int, int, int] | None) -> int | None:
        """Read a single LONG tag value, such as an IFD pointer.

        Args:
            entry: Tag entry from `entries`, if present.

        Returns:
            The value, or None.
        """
        if entry is None or entry[0] != LONG_TYPE:
            return None
        return int(self.unpack("I", entry[2] + 8)[0])


def tiff_capture_time(data: bytes) -> datetime | None:
    """Find the best capture time in a TIFF-structured EXIF block.

    Args:
        data: Bytes starting at the TIFF header.

    Returns:
        DateTimeOriginal with sub-seconds when present, falling back to
        DateTimeDigitized and then DateTime, or None.
    """
    reader: ExifReader = ExifReader(data)
    main: dict[int, tuple[int, int, int]] = reader.entries(reader.unpack("I", 4)[0])
    exif: dict[int, tuple[int, int, int]] = {}
    pointer: int | None = reader.long(main.get(EXIF_IFD_POINTER))
    if pointer is not None:
        exif = reader.entries(pointer)
    for stamp_tag, subsec_tag, table in (
        (DATE_TIME_ORIGINAL, SUBSEC_ORIGINAL, exif),
        (DATE_TIME_DIGITIZED, SUBSEC_DIGITIZED, exif),
        (DATE_TIME, SUBSEC_TIME, main),
    ):
        stamp: str | None = reader.text(table.get(stamp_tag))
        if stamp is None:
            continue
        try:
            moment: datetime = datetime.strptime(stamp[:19], EXIF_TIME_FORMAT)
        except ValueError:
            continue
        digits: str = "".join(
            ch for ch in reader.text(exif.get(subsec_tag)) or "" if ch.isdigit()
        )
        if digits:
            # SubSecTime holds the leading digits of the fraction of a second.
            moment = moment.replace(microsecond=int(digits[:6].ljust(6, "0")))
        return moment
    return None


def capture_time(path: Path) -> datetime | None:
    """Read a photo's EXIF capture time from a JPEG or TIFF-based file.

    Args:
        path: Original photo.

    Returns:
        The camera's local capture time, or None when it cannot be read.
    """
    try:
        with path.open("rb") as stream:
            head: bytes = stream.read(2)
            if head == b"\xff\xd8":
                data: bytes = head + stream.read(JPEG_HEADER_BYTES)
                return jpeg_capture_time(data)
            if head in (b"II", b"MM"):
                return tiff_capture_time(head + stream.read(TIFF_HEADER_BYTES))
    except (OSError, ValueError, struct.error):
        return None
    return None


def jpeg_capture_time(data: bytes) -> datetime | None:
    """Walk JPEG markers to the EXIF APP1 segment.

    Args:
        data: Leading bytes of a JPEG file.

    Returns:
        The capture time, or None when no EXIF segment carries one.
    """
    position: int = 2
    while position + 4 <= len(data) and data[position] == 0xFF:
        marker: int = data[position + 1]
        if marker in (0xD9, 0xDA):
            # End of image or start of scan: metadata segments are over.
            return None
        length: int = struct.unpack_from(">H", data, position + 2)[0]
        body: bytes = data[position + 4 : position + 2 + length]
        if marker == 0xE1 and body.startswith(b"Exif\x00\x00"):
            return tiff_capture_time(body[6:])
        position += 2 + length
    return None


def group_passes(
    times: list[datetime | None],
    settings: PassSettings,
    links: dict[tuple[int, int], int] | None = None,
    overviews: dict[int, dict[str, Any]] | None = None,
) -> CapturePasses:
    """Split photos into passes and sections from capture order and overlaps.

    Photos are walked in capture order, skipping overviews. Matches decide
    wherever they give evidence, and breaks are judged against the camera's
    own rhythm rather than a fixed number of seconds:

    - A photo whose strongest match is a photo taken much earlier in the
      current pass, rather than one just before it, revisits terrain and
      starts a new pass.
    - A photo that overlaps one of the last few photos joins that photo's
      pass and section, even after a long hover.
    - A photo with no overlap to the last few photos starts a new pass when
      its gap is a pause: longer than `pause_factor` times the median of the
      preceding intervals and at least MIN_PAUSE_SECONDS. A shorter gap keeps
      the pass but starts a new section, such as the next rock.

    Args:
        times: Capture time per photo in input order.
        settings: Pause factor.
        links: Verified inlier counts keyed by (lower, higher) photo index.
            None splits by pauses alone.
        overviews: Overview photos and their evidence; they join no pass.

    Returns:
        Pass and section numbers counted from 1 in capture order, with the
        reason each started.
    """
    marked: dict[int, dict[str, Any]] = overviews or {}
    passes: list[int | None] = [None] * len(times)
    sections: list[int | None] = [None] * len(times)
    timed: list[int] = [
        index
        for _, index in sorted(
            (time, index) for index, time in enumerate(times) if time is not None
        )
    ]
    order: list[int] = [index for index in timed if index not in marked]
    members: dict[int, list[int]] = defaultdict(list)
    boundaries: list[dict[str, Any]] = []
    starts: list[dict[str, Any]] = []
    intervals: list[float] = []

    def link(first: int, second: int) -> int:
        """Look up verified inliers between two photos."""
        if links is None:
            return 0
        return links.get((min(first, second), max(first, second)), 0)

    def seconds(first: int, second: int) -> float:
        """Capture interval between two timed photos."""
        a: datetime | None = times[first]
        b: datetime | None = times[second]
        assert a is not None and b is not None
        return abs((b - a).total_seconds())

    def new_section(index: int, number: int, reason: str, **extra: Any) -> None:
        """Open a section in a pass at this photo."""
        section: int = len(starts) + 1
        starts.append(
            {"section": section, "pass": number, "photo": index, "reason": reason}
            | extra
        )
        sections[index] = section

    def new_pass(index: int, reason: str, **extra: Any) -> None:
        """Open a pass, and its first section, at this photo."""
        number: int = len(members) + 1
        boundaries.append({"pass": number, "photo": index, "reason": reason} | extra)
        members[number].append(index)
        passes[index] = number
        new_section(index, number, reason, **extra)

    def join(index: int, number: int, section: int | None) -> None:
        """Add a photo to an existing pass and section."""
        members[number].append(index)
        passes[index] = number
        sections[index] = section

    for position, index in enumerate(order):
        if position == 0:
            new_pass(index, "first photo")
            continue
        previous: int = order[position - 1]
        current: int = passes[previous] or len(members)
        gap: float = seconds(previous, index)
        history: list[float] = intervals[-ROLLING_INTERVALS:] or [gap]
        usual: float = median(history)
        pause: float = max(settings.pause_factor * usual, MIN_PAUSE_SECONDS)
        intervals.append(gap)
        recent: list[int] = order[max(0, position - LOOKBACK_PHOTOS) : position]
        linked: list[int] = [
            other for other in recent if link(index, other) >= MIN_LINK_INLIERS
        ]
        nearest: int = max((link(index, other) for other in linked), default=0)
        pool: list[int] = members[current]
        best: int = max(pool, key=lambda other: (link(index, other), other))
        back: int = len(pool) - 1 - pool.index(best)
        if (
            link(index, best) >= MIN_LINK_INLIERS
            and back >= REVISIT_BACK_PHOTOS
            and link(index, best) > nearest
            and seconds(best, index) > pause
        ):
            new_pass(index, "revisits terrain", revisits_photo=best)
        elif linked:
            anchor: int = linked[-1]
            join(index, passes[anchor] or current, sections[anchor])
        elif gap > pause:
            detail: str = (
                " and no overlap with the photos before it" if links is not None else ""
            )
            new_pass(index, f"{gap:.0f} s pause (usual {usual:.1f} s){detail}")
        elif links is None:
            join(index, current, sections[previous])
        else:
            # Same rhythm, new terrain: the pass moved on, such as to the next rock.
            join(index, current, None)
            new_section(index, current, "no overlap with the photos before it")

    # Each overview introduces the next pass taken after it, or the last pass.
    pass_starts: list[tuple[datetime, int]] = []
    for item in boundaries:
        started: datetime | None = times[item["photo"]]
        assert started is not None
        pass_starts.append((started, item["pass"]))
    overview_passes: list[tuple[int, int | None]] = []
    for index in sorted(marked):
        taken: datetime | None = times[index]
        after: int | None = None
        if taken is not None and pass_starts:
            later: list[int] = [n for start, n in pass_starts if start >= taken]
            after = later[0] if later else pass_starts[-1][1]
        overview_passes.append((index, after))
    return CapturePasses(
        tuple(times),
        tuple(passes),
        settings,
        tuple(boundaries),
        tuple(sections),
        tuple(starts),
        tuple(sorted(marked.items())),
        tuple(overview_passes),
    )


def pair_scale(first: NDArray[np.float64], second: NDArray[np.float64]) -> float | None:
    """Estimate how much larger the terrain looks in the second photo.

    Args:
        first: Matched points in the first photo.
        second: The same points in the second photo.

    Returns:
        The scale of a robust similarity fit from first to second, or None.
    """
    if len(first) < MIN_SCALE_MATCHES:
        return None
    matrix: NDArray[np.float64] | None
    matrix, _ = cv2.estimateAffinePartial2D(
        first, second, method=cv2.RANSAC, ransacReprojThreshold=SCALE_RANSAC_PX
    )
    if matrix is None:
        return None
    scale: float = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    return scale if np.isfinite(scale) and scale > 0 else None


def detect_overviews(
    scales: dict[tuple[int, int], float],
) -> dict[int, dict[str, Any]]:
    """Find photos taken from further away than the photos they match.

    An overview shows the same rocks smaller than each detail photo does, so
    most of its matched neighbours appear at a fraction of their own size.

    Args:
        scales: Scale from the first photo of each pair to the second.

    Returns:
        Overview photo indices with how many pairs supported the decision.
    """
    sizes: dict[int, list[float]] = defaultdict(list)
    for (first, second), scale in scales.items():
        # A neighbour looks 1/scale times its own size in the first photo.
        sizes[first].append(1 / scale)
        sizes[second].append(scale)
    found: dict[int, dict[str, Any]] = {}
    for index, values in sizes.items():
        smaller: int = sum(value < OVERVIEW_SCALE for value in values)
        if smaller >= OVERVIEW_MIN_PAIRS and smaller >= OVERVIEW_SHARE * len(values):
            found[index] = {
                "source": "detected",
                "pairs": len(values),
                "smaller_neighbours": smaller,
                "median_neighbour_size": round(median(values), 2),
            }
    return found


def read_passes(
    photos: list[Path],
    settings: PassSettings,
    *,
    fixed: list[int | None] | None = None,
    links: dict[tuple[int, int], int] | None = None,
    overviews: dict[int, dict[str, Any]] | None = None,
) -> CapturePasses:
    """Read capture times and assign passes and sections for a run.

    Args:
        photos: Original photos in input order.
        settings: Pause factor.
        fixed: Pass numbers carried from the initial analysis. A refinement
            only sees the checked photos, so regrouping them would split a
            pass wherever unchecked photos were skipped.
        links: Verified inlier counts keyed by (lower, higher) photo index.
        overviews: Overview photos and their evidence.

    Returns:
        Capture times, passes, sections and overviews for every photo.
    """
    times: list[datetime | None] = [capture_time(path) for path in photos]
    if fixed is not None:
        if len(fixed) != len(photos):
            raise ValueError("Saved pass numbers do not match the checked photos.")
        return CapturePasses(tuple(times), tuple(fixed), settings)
    return group_passes(times, settings, links, overviews)


def owning_pass(candidates: set[int], passes: tuple[int | None, ...]) -> int | None:
    """Choose the pass that owns an area seen by several photos.

    Args:
        candidates: Photos that can cover the area.
        passes: Pass number per photo.

    Returns:
        The pass with the most covering photos, the earlier pass on a tie,
        or None when no covering photo has a known pass.
    """
    counts: Counter[int] = Counter(
        number for number in (passes[i] for i in candidates) if number is not None
    )
    if not counts:
        return None
    return min(counts, key=lambda number: (-counts[number], number))


def owned_covers(
    covers: list[set[Item]],
    passes: CapturePasses,
    excluded: frozenset[int],
) -> tuple[list[set[Item]], dict[int, int]]:
    """Keep each area's coverage only in the pass that owns it.

    Photos without a capture time keep all their coverage, so missing EXIF
    never removes terrain from the selection.

    Args:
        covers: Areas each candidate photo can cover.
        passes: Pass number per photo.
        excluded: Photos the analyst excluded, which never own an area.

    Returns:
        Filtered coverage per photo and the number of areas owned by each pass.
    """
    candidates: dict[Item, set[int]] = defaultdict(set)
    for index, areas in enumerate(covers):
        if index not in excluded:
            for area in areas:
                candidates[area].add(index)
    owner: dict[Item, int | None] = {
        area: owning_pass(members, passes.passes)
        for area, members in candidates.items()
    }
    filtered: list[set[Item]] = []
    for index, areas in enumerate(covers):
        number: int | None = passes.passes[index]
        filtered.append(
            {
                area
                for area in areas
                if number is None or owner.get(area) in (None, number)
            }
        )
    owned: Counter[int] = Counter(
        number for number in owner.values() if number is not None
    )
    return filtered, dict(sorted(owned.items()))
