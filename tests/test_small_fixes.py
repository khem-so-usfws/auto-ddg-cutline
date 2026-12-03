"""Geometry filtering, edge clipping and other 0.1.6 corrections."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from auto_ddg_cutline.colmap import (
    PAIR_ID_BASE,
    VerifiedPair,
    indexed_matches,
    verified_pairs,
)
from auto_ddg_cutline.colmap_model import Photo
from auto_ddg_cutline.launcher_workflow import read_protected_polygons

PHOTOS: list[Photo] = [
    Photo(Path(f"IMG_{index}.JPG"), 100, 80, f"{index:06}.png", "x")
    for index in (1, 2, 3)
]


def write_database(path: Path) -> None:
    """Store one usable pair and one watermark pair, as COLMAP 4 does.

    Args:
        path: New SQLite database file.
    """
    keypoints: bytes = np.arange(40, dtype="<f4").reshape(20, 2).tobytes()
    matches: bytes = np.repeat(np.arange(20, dtype="<u4"), 2).tobytes()
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(
            "CREATE TABLE images (image_id INTEGER, name TEXT);"
            "CREATE TABLE keypoints (image_id INTEGER, rows INTEGER, cols INTEGER, data BLOB);"
            "CREATE TABLE two_view_geometries "
            "(pair_id INTEGER, rows INTEGER, cols INTEGER, data BLOB, config INTEGER);"
        )
        for image_id, photo in enumerate(PHOTOS, start=1):
            connection.execute(
                "INSERT INTO images VALUES (?, ?)", (image_id, photo.staged_name)
            )
            connection.execute(
                "INSERT INTO keypoints VALUES (?, 20, 2, ?)", (image_id, keypoints)
            )
        # Config 2 is CALIBRATED; 7 is WATERMARK and is skipped by the mapper.
        for low, high, config in ((1, 2, 2), (2, 3, 7)):
            connection.execute(
                "INSERT INTO two_view_geometries VALUES (?, 20, 2, ?, ?)",
                (low * PAIR_ID_BASE + high, matches, config),
            )
        connection.commit()


def test_watermark_geometries_are_not_overlaps(tmp_path: Path) -> None:
    """Only geometries the COLMAP mapper would use count as verified."""
    database: Path = tmp_path / "database.db"
    write_database(database)
    photos: dict[str, Photo] = {photo.staged_name: photo for photo in PHOTOS}

    pairs: list[VerifiedPair] = verified_pairs(database, photos)

    assert pairs == [{"images": ["IMG_1.JPG", "IMG_2.JPG"], "inliers": 20}]
    assert set(indexed_matches(database, PHOTOS, [(0, 1), (1, 2)])) == {(0, 1)}


def test_protect_group_on_the_photo_edge_is_clipped(tmp_path: Path) -> None:
    """A loose outline dragged past the border is kept inside the photo."""
    photo: Photo = Photo(tmp_path / "IMG_1.JPG", 100, 80, "000001.png", "x")
    shape: dict[str, object] = {
        "label": "protect_group",
        "shape_type": "polygon",
        "points": [[90, 10], [100, 10], [104.5, 82], [90, 70]],
    }
    photo.path.with_suffix(".json").write_text(
        json.dumps({"shapes": [shape]}), encoding="utf-8"
    )

    assert read_protected_polygons(photo) == [
        [[90.0, 10.0], [99.0, 10.0], [99.0, 79.0], [90.0, 70.0]]
    ]


def test_protect_group_with_nonfinite_points_is_rejected(tmp_path: Path) -> None:
    """Clipping never hides a corrupt outline."""
    photo: Photo = Photo(tmp_path / "IMG_1.JPG", 100, 80, "000001.png", "x")
    shape: dict[str, object] = {
        "label": "protect_group",
        "shape_type": "polygon",
        "points": [[1, 1], [20, 1], [None, 30]],
    }
    photo.path.with_suffix(".json").write_text(
        json.dumps({"shapes": [shape]}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="invalid points"):
        read_protected_polygons(photo)
