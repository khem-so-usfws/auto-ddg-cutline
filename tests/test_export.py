"""Refined cutline export never keeps a stale draft without saying so."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from auto_ddg_cutline.launcher_workflow import export_review
from auto_ddg_cutline.sidecars import REFINED_FLAG, StaleCutlineError

INITIAL_LINE: list[list[float]] = [[50.0, 0.0], [50.0, 79.0]]
REFINED_LINE: list[list[float]] = [[30.0, 0.0], [30.0, 79.0]]


def write_photos(folder: Path) -> list[dict[str, Any]]:
    """Create two small photos and the rows a selection plan stores for them.

    Args:
        folder: Folder that receives the photos.

    Returns:
        Photo rows with names, sizes and hashes.
    """
    folder.mkdir()
    rows: list[dict[str, Any]] = []
    for index in (0, 1):
        path: Path = folder / f"IMG_{index}.JPG"
        content: bytes = f"photo {index}".encode()
        path.write_bytes(content)
        rows.append(
            {
                "name": path.name,
                "id": f"{index + 1:06}.png",
                "width": 100,
                "height": 80,
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        )
    return rows


def views(line: list[list[float]]) -> list[dict[str, Any]]:
    """Use the same line and opposite keep sides in both photos.

    Args:
        line: Cutline in source pixels.

    Returns:
        One saved view per photo.
    """
    return [
        {
            "photo": index,
            "line": line,
            "keep_point": [10.0 if index == 0 else 90.0, 10.0],
            "keep_side": side,
            "keep_direction": side,
        }
        for index, side in ((0, "left"), (1, "right"))
    ]


def write_job(
    job: Path,
    rows: list[dict[str, Any]],
    line: list[list[float]],
    *,
    initial: list[list[float]] | None = None,
) -> Path:
    """Save a completed selection run with one exportable pair.

    Args:
        job: Folder for run.json and selection-plan.json.
        rows: Photo rows from `write_photos`.
        line: The pair's cutline.
        initial: The initial draft a refinement replaces, if any.

    Returns:
        The run manifest path.
    """
    job.mkdir()
    entry: dict[str, Any] = {"photos": [0, 1], "handoff": {"views": views(line)}}
    plan: dict[str, Any] = {
        "photos": rows,
        "counting_set": [0, 1],
        "export_pairs": [[0, 1]],
        "overlap_pairs": [entry],
    }
    if initial is not None:
        plan["refinement"] = True
        plan["counting_set_source"] = "analyst"
        entry["initial_handoff"] = {"views": views(initial)}
    (job / "selection-plan.json").write_text(json.dumps(plan), encoding="utf-8")
    manifest: Path = job / "run.json"
    manifest.write_text(
        json.dumps({"status": "complete", "output": "selection-plan"}),
        encoding="utf-8",
    )
    return manifest


def cutlines(sidecar: Path) -> list[dict[str, Any]]:
    """Read the cutline shapes from a DDG sidecar.

    Args:
        sidecar: LabelMe JSON beside a photo.

    Returns:
        Shapes labeled cutline, in file order.
    """
    shapes: list[dict[str, Any]] = json.loads(sidecar.read_bytes())["shapes"]
    return [shape for shape in shapes if shape.get("label") == "cutline"]


def test_refined_export_refuses_to_keep_a_stale_draft(tmp_path: Path) -> None:
    """A different existing pair stops the export and leaves sidecars untouched."""
    folder: Path = tmp_path / "photos"
    rows: list[dict[str, Any]] = write_photos(folder)
    initial: Path = write_job(tmp_path / "initial", rows, INITIAL_LINE)
    refined: Path = write_job(
        tmp_path / "refined", rows, REFINED_LINE, initial=INITIAL_LINE
    )
    assert export_review(folder, initial) == 0
    before: dict[Path, bytes] = {
        path: path.read_bytes() for path in folder.glob("*.json")
    }

    with pytest.raises(StaleCutlineError, match="IMG_0.JPG / IMG_1.JPG"):
        export_review(folder, refined)

    assert {path: path.read_bytes() for path in folder.glob("*.json")} == before


def test_unedited_initial_draft_is_replaced_in_place(tmp_path: Path) -> None:
    """Opt-in replacement swaps an untouched draft and marks it refined."""
    folder: Path = tmp_path / "photos"
    rows: list[dict[str, Any]] = write_photos(folder)
    initial: Path = write_job(tmp_path / "initial", rows, INITIAL_LINE)
    refined: Path = write_job(
        tmp_path / "refined", rows, REFINED_LINE, initial=INITIAL_LINE
    )
    sidecar: Path = folder / "IMG_0.json"
    group: dict[str, Any] = {
        "label": "protect_group",
        "shape_type": "polygon",
        "points": [[40, 30], [60, 30], [60, 50]],
    }
    sidecar.write_text(
        json.dumps({"shapes": [group], "imageWidth": 100, "imageHeight": 80}),
        encoding="utf-8",
    )
    assert export_review(folder, initial) == 0

    assert export_review(folder, refined, replace_unedited_drafts=True) == 0

    shapes: list[dict[str, Any]] = json.loads(sidecar.read_bytes())["shapes"]
    assert shapes[0] == group
    assert len(shapes) == 2 and shapes[1]["points"] == REFINED_LINE
    assert shapes[1]["flags"][REFINED_FLAG] is True
    assert cutlines(folder / "IMG_1.json")[0]["points"] == REFINED_LINE
    # Exporting the same refinement again is a no-op.
    assert export_review(folder, refined, replace_unedited_drafts=True) == 0
    assert len(cutlines(sidecar)) == 1


def test_edited_initial_draft_is_never_replaced(tmp_path: Path) -> None:
    """A line moved in DDG blocks replacement even when it is requested."""
    folder: Path = tmp_path / "photos"
    rows: list[dict[str, Any]] = write_photos(folder)
    initial: Path = write_job(tmp_path / "initial", rows, INITIAL_LINE)
    refined: Path = write_job(
        tmp_path / "refined", rows, REFINED_LINE, initial=INITIAL_LINE
    )
    assert export_review(folder, initial) == 0
    sidecar: Path = folder / "IMG_0.json"
    document: dict[str, Any] = json.loads(sidecar.read_bytes())
    document["shapes"][0]["points"][0] = [52.0, 0.0]
    sidecar.write_text(json.dumps(document), encoding="utf-8")
    edited: bytes = sidecar.read_bytes()

    with pytest.raises(StaleCutlineError):
        export_review(folder, refined, replace_unedited_drafts=True)

    assert sidecar.read_bytes() == edited


def test_refined_export_into_a_clean_copy_is_marked_refined(tmp_path: Path) -> None:
    """A photos-only copy receives the refined pair without any conflict."""
    folder: Path = tmp_path / "photos"
    rows: list[dict[str, Any]] = write_photos(folder)
    refined: Path = write_job(
        tmp_path / "refined", rows, REFINED_LINE, initial=INITIAL_LINE
    )

    assert export_review(folder, refined) == 0

    shape: dict[str, Any] = cutlines(folder / "IMG_1.json")[0]
    assert shape["points"] == REFINED_LINE and shape["flags"][REFINED_FLAG] is True
