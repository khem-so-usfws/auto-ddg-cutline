"""Carry DDG protect_group polygons into the other checked photos that show them."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal, TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

from .geometry import Coordinates, Frame
from .paired import IndexPair, PointPair
from .registration import project

TransferStatus: TypeAlias = Literal["transferred", "unsupported"]
MIN_OVERLAP_MATCHES: int = 12
MIN_LOCAL_INLIERS: int = 8
LOCAL_RADIUS_FRACTION: float = 0.10
MAX_TRANSFER_MARGIN_PX: float = 40.0
RANSAC_THRESHOLD_PX: float = 3.0


@dataclass(frozen=True)
class GroupTransfer:
    """One protect_group polygon mapped, or not, from its owner photo to another."""

    source: int
    target: int
    polygon: int
    status: TransferStatus
    reason: str
    points: Coordinates | None = None
    margin: float = 0.0
    local_matches: int = 0

    def describe(self, frames: list[Frame]) -> dict[str, Any]:
        """Summarize the transfer for selection-plan.json.

        Args:
            frames: Checked photos indexed like `source` and `target`.

        Returns:
            Photo names, polygon number, outcome, and supporting evidence.
        """
        entry: dict[str, Any] = {
            "source_photo": frames[self.source].path.name,
            "target_photo": frames[self.target].path.name,
            "polygon": self.polygon,
            "status": self.status,
            "reason": self.reason,
            "local_matches": self.local_matches,
        }
        if self.points is not None:
            entry["margin_px"] = round(self.margin, 2)
            entry["points"] = np.round(self.points, 2).tolist()
        return entry


def overlaps_image(points: Coordinates, width: int, height: int) -> bool:
    """Check whether a mapped outline's bounding box reaches into an image.

    Args:
        points: Outline in the target photo's pixels.
        width: Target photo width.
        height: Target photo height.

    Returns:
        Whether any part of the bounding box lies inside the photo.
    """
    low: Coordinates = points.min(axis=0)
    high: Coordinates = points.max(axis=0)
    return bool(high[0] >= 0 and high[1] >= 0 and low[0] < width and low[1] < height)


def finite_projection(points: Coordinates, matrix: Coordinates) -> Coordinates | None:
    """Project points only when none crosses the transform's horizon.

    Args:
        points: Source outline.
        matrix: Source-to-target perspective transform.

    Returns:
        The projected outline, or None if it is not finite and in front.
    """
    denominators: Coordinates = points @ matrix[2, :2] + matrix[2, 2]
    if np.min(denominators) * np.max(denominators) <= 0:
        return None
    mapped: Coordinates = project(points, matrix)
    return mapped if np.isfinite(mapped).all() else None


def transfer_polygon(
    polygon: Coordinates,
    matches: PointPair,
    source: Frame,
    target: Frame,
) -> tuple[TransferStatus, str, Coordinates | None, float, int] | None:
    """Map one polygon with matches near it, or explain why that is unsafe.

    Args:
        polygon: Outline in the source photo's native pixels.
        matches: Verified native matches, source first.
        source: Photo the analyst drew the polygon in.
        target: Another checked photo.

    Returns:
        None when the photos do not overlap near the group, otherwise the
        status, reason, mapped outline, extra clearance and local match count.
    """
    first: Coordinates
    second: Coordinates
    first, second = matches
    if len(first) < MIN_OVERLAP_MATCHES:
        return None
    overall: Coordinates | None
    overall, _ = cv2.findHomography(first, second, cv2.RANSAC, RANSAC_THRESHOLD_PX)
    if overall is None or not np.isfinite(overall).all():
        return None
    rough: Coordinates | None = finite_projection(polygon, overall)
    if rough is None or not overlaps_image(rough, target.width, target.height):
        return None

    # Terrain is not planar, so fit the transfer to matches around the group.
    low: Coordinates = polygon.min(axis=0)
    high: Coordinates = polygon.max(axis=0)
    radius: float = max(
        1.5 * float(np.linalg.norm(high - low)),
        LOCAL_RADIUS_FRACTION * max(source.width, source.height),
    )
    near: NDArray[np.bool_] = np.linalg.norm(first - (low + high) / 2, axis=1) <= radius
    count: int = int(near.sum())
    if count < MIN_LOCAL_INLIERS:
        return (
            "unsupported",
            f"only {count} verified matches near the group",
            None,
            0.0,
            count,
        )
    local: Coordinates | None
    inliers: NDArray[np.uint8] | None
    local, inliers = cv2.findHomography(
        first[near], second[near], cv2.RANSAC, RANSAC_THRESHOLD_PX
    )
    supported: int = 0 if inliers is None else int(inliers.sum())
    if local is None or supported < MIN_LOCAL_INLIERS:
        return (
            "unsupported",
            f"only {supported} consistent matches near the group",
            None,
            0.0,
            supported,
        )
    mapped: Coordinates | None = finite_projection(polygon, local)
    if mapped is None:
        return (
            "unsupported",
            "the local alignment folds the outline",
            None,
            0.0,
            supported,
        )
    kept: NDArray[np.bool_] = inliers.ravel().astype(bool)
    errors: Coordinates = np.linalg.norm(
        project(first[near][kept], local) - second[near][kept], axis=1
    )
    # Widen the protected area by the alignment error seen near the group.
    margin: float = float(np.ceil(np.quantile(errors, 0.9)))
    if margin > MAX_TRANSFER_MARGIN_PX:
        return (
            "unsupported",
            f"alignment near the group differs by {margin:.0f} px",
            None,
            margin,
            supported,
        )
    return "transferred", "", mapped, margin, supported


def transfer_groups(
    frames: list[Frame], matches: dict[IndexPair, PointPair]
) -> tuple[list[Frame], list[GroupTransfer]]:
    """Add each drawn group to every other checked photo whose view supports it.

    Args:
        frames: Checked photos; owner frames already carry their polygons.
        matches: Verified native matches keyed by (owner, other) index pairs,
            with the owner's points first.

    Returns:
        Frames with transferred polygons and margins, and every attempted transfer.
    """
    transfers: list[GroupTransfer] = []
    for source, frame in enumerate(frames):
        for number, polygon in enumerate(frame.protected_polygons):
            for target, other in enumerate(frames):
                pair: PointPair | None = matches.get((source, target))
                if target == source or pair is None:
                    continue
                outcome: (
                    tuple[TransferStatus, str, Coordinates | None, float, int] | None
                ) = transfer_polygon(polygon, pair, frame, other)
                if outcome is not None:
                    transfers.append(GroupTransfer(source, target, number, *outcome))
    added: dict[int, list[GroupTransfer]] = {}
    for transfer in transfers:
        if transfer.status == "transferred":
            added.setdefault(transfer.target, []).append(transfer)
    updated: list[Frame] = []
    for index, frame in enumerate(frames):
        extra: list[GroupTransfer] = added.get(index, [])
        if not extra:
            updated.append(frame)
            continue
        margins: tuple[float, ...] = frame.protected_margins or (0.0,) * len(
            frame.protected_polygons
        )
        updated.append(
            replace(
                frame,
                protected_polygons=(
                    *frame.protected_polygons,
                    *(item.points for item in extra if item.points is not None),
                ),
                protected_margins=(*margins, *(item.margin for item in extra)),
            )
        )
    return updated, transfers
