"""Group photos into helicopter passes from their EXIF capture times.

A colony is often photographed on more than one circuit of the island. Photos
from different passes can show the same ledge from very different angles and
minutes apart, after birds have moved. This module reads capture times without
extra dependencies, splits the folder into passes at long time gaps, and gives
each documented area to one pass so the counting set avoids mixing views.
"""

from __future__ import annotations

import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final, TypeVar

DEFAULT_PASS_GAP_SECONDS: Final[float] = 60.0
DEFAULT_MOVED_WARNING_SECONDS: Final[float] = 120.0
# Inliers for two photos to count as overlapping, as in strong shortlist links.
MIN_LINK_INLIERS: Final[int] = 24
# A photo can follow a blurred or sky-only frame and still continue its pass.
LOOKBACK_PHOTOS: Final[int] = 3
# Matching a photo at least this far back in the pass means the terrain repeats.
REVISIT_BACK_PHOTOS: Final[int] = 8
# Without overlap, a gap this many times the usual interval (and at least
# MIN_PAUSE_SECONDS) ends a pass even when it is shorter than the gap setting.
PAUSE_FACTOR: Final[float] = 5.0
MIN_PAUSE_SECONDS: Final[float] = 2.0
# EXIF lives in the first APP1 segment, which is at most 64 KiB.
JPEG_HEADER_BYTES: Final[int] = 128 * 1024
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
    """Thresholds for splitting passes and flagging slow handoffs.

    Attributes:
        gap_seconds: A capture gap longer than this starts a new pass.
        moved_warning_seconds: Cutline photos taken further apart than this
            get a warning that birds may have moved.
    """

    gap_seconds: float = DEFAULT_PASS_GAP_SECONDS
    moved_warning_seconds: float = DEFAULT_MOVED_WARNING_SECONDS

    def __post_init__(self) -> None:
        """Reject thresholds that cannot describe a survey."""
        if not self.gap_seconds > 0 or not self.moved_warning_seconds > 0:
            raise ValueError("Pass gap and moved-bird warning must be positive.")


@dataclass(frozen=True)
class CapturePasses:
    """Capture time and pass number for every input photo.

    Attributes:
        times: EXIF capture time per photo, or None when it is missing.
        passes: One-based pass number per photo, or None without a time.
        settings: Thresholds used to build the passes.
        boundaries: The photo and reason that started each pass.
    """

    times: tuple[datetime | None, ...]
    passes: tuple[int | None, ...]
    settings: PassSettings
    boundaries: tuple[dict[str, Any], ...] = ()

    @property
    def count(self) -> int:
        """Number of passes found."""
        return len({number for number in self.passes if number is not None})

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
            Pass numbers, the interval, and the two review flags.
        """
        apart: float | None = self.seconds_apart(first, second)
        return {
            "passes": [self.passes[first], self.passes[second]],
            "seconds_apart": None if apart is None else round(apart, 1),
            "cross_pass": self.cross_pass(first, second),
            "birds_may_have_moved": apart is not None
            and apart > self.settings.moved_warning_seconds,
        }

    def describe(self, names: list[str]) -> dict[str, Any]:
        """Summarize the passes for selection-plan.json.

        Args:
            names: Photo filenames in index order.

        Returns:
            Settings, each pass's photos and time span, and photos without times.
        """
        members: dict[int, list[int]] = defaultdict(list)
        for index, number in enumerate(self.passes):
            if number is not None:
                members[number].append(index)
        reasons: dict[int, str] = {
            item["pass"]: item["reason"]
            + (
                f' first seen in {names[item["revisits_photo"]]}'
                if "revisits_photo" in item
                else ""
            )
            for item in self.boundaries
        }
        rows: list[dict[str, Any]] = []
        for number in sorted(members):
            indices: list[int] = members[number]
            stamps: list[datetime] = [
                time for time in (self.times[i] for i in indices) if time is not None
            ]
            rows.append(
                {
                    "pass": number,
                    "photos": indices,
                    "first_photo": names[
                        min(indices, key=lambda i: (self.times[i] or datetime.max, i))
                    ],
                    "start": min(stamps).isoformat(),
                    "end": max(stamps).isoformat(),
                    "started_because": reasons.get(number, ""),
                }
            )
        return {
            "gap_seconds": self.settings.gap_seconds,
            "moved_warning_seconds": self.settings.moved_warning_seconds,
            "passes": rows,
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
) -> CapturePasses:
    """Split photos into passes from capture order, time gaps and overlaps.

    Photos are walked in capture order. Time alone is not exact: the
    helicopter can hover mid-pass or start the next circuit within seconds.
    So matches between photos decide wherever they give evidence:

    - A photo whose strongest match is a photo taken much earlier in the
      current pass, rather than one just before it, revisits terrain and
      starts a new pass, whatever the time gap.
    - A photo that overlaps one of the last few photos stays in that photo's
      pass, even after a long pause.
    - A photo with no overlap to the last few photos starts a new pass when
      the time gap is also a pause: five times the usual shooting interval
      (at least 2 s), or longer than the gap setting.

    Args:
        times: Capture time per photo in input order.
        settings: Pass gap and moved-bird thresholds.
        links: Verified inlier counts keyed by (lower, higher) photo index.
            None groups by time gaps alone.

    Returns:
        Pass numbers counted from 1 in capture order, None where a time is
        missing, and the reason each pass started.
    """
    passes: list[int | None] = [None] * len(times)
    order: list[int] = [
        index
        for _, index in sorted(
            (time, index) for index, time in enumerate(times) if time is not None
        )
    ]
    members: dict[int, list[int]] = defaultdict(list)
    boundaries: list[dict[str, Any]] = []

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

    def start(index: int, reason: str, revisits: int | None = None) -> None:
        """Open a new pass at this photo."""
        number: int = len(members) + 1
        boundary: dict[str, Any] = {"pass": number, "photo": index, "reason": reason}
        if revisits is not None:
            boundary["revisits_photo"] = revisits
        boundaries.append(boundary)
        members[number].append(index)
        passes[index] = number

    # The camera's usual shooting interval sets what counts as a pause. A
    # 13 s break is long when photos are taken every 0.4 s.
    intervals: list[float] = sorted(seconds(a, b) for a, b in zip(order, order[1:]))
    usual: float = intervals[len(intervals) // 2] if intervals else 0.0
    pause: float = min(
        settings.gap_seconds, max(PAUSE_FACTOR * usual, MIN_PAUSE_SECONDS)
    )

    for position, index in enumerate(order):
        if position == 0:
            start(index, "first photo")
            continue
        previous: int = order[position - 1]
        current: int = passes[previous] or len(members)
        recent: list[int] = order[max(0, position - LOOKBACK_PHOTOS) : position]
        linked: list[int] = [
            other for other in recent if link(index, other) >= MIN_LINK_INLIERS
        ]
        nearest: int = max((link(index, other) for other in linked), default=0)
        pool: list[int] = members[current]
        best: int = max(pool, key=lambda other: (link(index, other), other))
        back: int = len(pool) - 1 - pool.index(best)
        gap: float = seconds(previous, index)
        if (
            link(index, best) >= MIN_LINK_INLIERS
            and back >= REVISIT_BACK_PHOTOS
            and link(index, best) > nearest
            and seconds(best, index) > pause
        ):
            start(index, "revisits terrain", best)
        elif linked:
            number = passes[linked[-1]] or current
            members[number].append(index)
            passes[index] = number
        elif links is None and gap <= settings.gap_seconds:
            members[current].append(index)
            passes[index] = current
        elif gap > settings.gap_seconds or (links is not None and gap > pause):
            reason: str = f"{gap:.0f} s gap" + (
                f" (usual {usual:.1f} s) and no overlap with the photos before it"
                if links is not None
                else ""
            )
            start(index, reason)
        else:
            # No matches either way and a short gap: time says it continues.
            members[current].append(index)
            passes[index] = current
    return CapturePasses(tuple(times), tuple(passes), settings, tuple(boundaries))


def read_passes(
    photos: list[Path],
    settings: PassSettings,
    *,
    fixed: list[int | None] | None = None,
    links: dict[tuple[int, int], int] | None = None,
) -> CapturePasses:
    """Read capture times and assign passes for a run.

    Args:
        photos: Original photos in input order.
        settings: Pass gap and moved-bird thresholds.
        fixed: Pass numbers carried from the initial analysis. A refinement
            only sees the checked photos, so regrouping them would split a
            pass wherever unchecked photos were skipped.
        links: Verified inlier counts keyed by (lower, higher) photo index.

    Returns:
        Capture times and passes for every photo.
    """
    times: list[datetime | None] = [capture_time(path) for path in photos]
    if fixed is not None:
        if len(fixed) != len(photos):
            raise ValueError("Saved pass numbers do not match the checked photos.")
        return CapturePasses(tuple(times), tuple(fixed), settings)
    return group_passes(times, settings, links)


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
