"""protect_group polygons protect every checked photo that shows the group."""

from __future__ import annotations

from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from auto_ddg_cutline.geometry import Coordinates, Frame
from auto_ddg_cutline.group_transfer import (
    GroupTransfer,
    TransferStatus,
    transfer_groups,
    transfer_polygon,
)
from auto_ddg_cutline.paired import IndexPair, PointPair

Outcome: TypeAlias = tuple[TransferStatus, str, Coordinates | None, float, int] | None

SHIFT: Coordinates = np.array([-120.0, 15.0])
GROUP: Coordinates = np.array([[200.0, 140.0], [240.0, 140.0], [240.0, 190.0]])


def frame(name: str, polygons: tuple[Coordinates, ...] = ()) -> Frame:
    """Build a native-scale 400 x 300 frame.

    Args:
        name: Photo filename.
        polygons: Groups drawn in this photo.

    Returns:
        A frame whose working grid equals its source pixels.
    """
    gray: NDArray[np.uint8] = np.zeros((300, 400), dtype=np.uint8)
    return Frame(Path(name), 400, 300, gray, np.empty((0, 2)), None, polygons)


def grid_matches(step: int) -> tuple[Coordinates, Coordinates]:
    """Spread verified matches over the photo under a known shift.

    Args:
        step: Grid spacing in pixels.

    Returns:
        Source points and the same terrain in the other photo.
    """
    xs: Coordinates
    ys: Coordinates
    xs, ys = np.meshgrid(np.arange(130, 390, step), np.arange(10, 290, step))
    first: Coordinates = np.column_stack((xs.ravel(), ys.ravel())).astype(float)
    return first, first + SHIFT


def test_group_maps_into_an_overlapping_photo_with_its_margin() -> None:
    """Dense nearby matches move the outline and add a small clearance."""
    result: Outcome = transfer_polygon(GROUP, grid_matches(20), frame("a"), frame("b"))

    assert result is not None
    status, reason, mapped, margin, local = result
    assert status == "transferred" and reason == ""
    assert mapped is not None and np.allclose(mapped, GROUP + SHIFT, atol=0.01)
    assert margin <= 1 and local >= 8


def test_sparse_matches_near_the_group_are_flagged_not_trusted() -> None:
    """A real overlap with few matches by the birds is reported as unsupported."""
    first: Coordinates
    second: Coordinates
    first, second = grid_matches(20)
    far: NDArray[np.bool_] = np.linalg.norm(first - GROUP.mean(axis=0), axis=1) > 120
    result = transfer_polygon(GROUP, (first[far], second[far]), frame("a"), frame("b"))

    assert result is not None and result[0] == "unsupported"
    assert "near the group" in result[1]


def test_photos_without_overlap_are_skipped() -> None:
    """Too few matches overall means the group is not in that photo."""
    first: Coordinates
    second: Coordinates
    first, second = grid_matches(20)
    assert (
        transfer_polygon(GROUP, (first[:5], second[:5]), frame("a"), frame("c")) is None
    )


def test_transferred_group_blocks_cutlines_in_the_other_photo() -> None:
    """The other photo's mask covers the carried outline plus clearance."""
    frames: list[Frame] = [frame("a.png", (GROUP,)), frame("b.png"), frame("c.png")]
    matches: dict[IndexPair, PointPair] = {(0, 1): grid_matches(20)}

    updated: list[Frame]
    transfers: list[GroupTransfer]
    updated, transfers = transfer_groups(frames, matches)

    assert [item.status for item in transfers] == ["transferred"]
    assert transfers[0].describe(updated)["target_photo"] == "b.png"
    mask: NDArray[np.uint8] | None = updated[1].protected_mask
    assert mask is not None
    x: int
    y: int
    x, y = np.rint(GROUP.mean(axis=0) + SHIFT).astype(int)
    assert mask[y, x] == 1
    assert updated[2].protected_mask is None
    assert updated[0].protected_margins == ()
