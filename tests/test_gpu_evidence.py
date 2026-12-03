"""GPU failures are classified from SiftGPU's own log lines and kept as evidence."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from auto_ddg_cutline.benchmark import RunReport
from auto_ddg_cutline.colmap import (
    Colmap,
    ColmapError,
    ComputeDevice,
    Flags,
    MatchingCounts,
    run_on_device,
)
from auto_ddg_cutline.colmap_model import Photo
from auto_ddg_cutline.launcher_workflow import describe_probe, probe_gpu_extraction
from auto_ddg_cutline.milestone2 import match_cutline_pairs

BIND_TEXTURE: str = "CuTexImage::BindTexture:\tinvalid argument"
FLAGS: Flags = Flags(
    "--FeatureExtraction.max_image_size",
    "--FeatureExtraction.use_gpu",
    "--FeatureExtraction.num_threads",
    "--FeatureMatching.use_gpu",
    (),
    False,
    False,
)


def python_engine(folder: Path) -> Colmap:
    """Use the Python interpreter as a stand-in native executable.

    Args:
        folder: Folder whose name is used for the attempt label.

    Returns:
        A runner that streams the child's output like COLMAP.
    """
    return Colmap(Path(sys.executable), {"PATH": ""})


def test_siftgpu_texture_error_is_gpu_related(tmp_path: Path) -> None:
    """The texture bind line alone marks a native crash as a GPU failure."""
    error: ColmapError = ColmapError(
        "feature_extractor", f"{BIND_TEXTURE}\n", tmp_path / "x.log", 0xC0000409
    )

    assert error.gpu_related
    assert error.gpu_evidence == [BIND_TEXTURE]


def test_streamed_cuda_errors_are_kept_after_a_clean_exit(tmp_path: Path) -> None:
    """A zero exit with SiftGPU CUDA errors still records them for the manifest."""
    attempt: Path = tmp_path / "gpu"
    attempt.mkdir()
    engine: Colmap = python_engine(tmp_path)
    script: str = (
        f"print({BIND_TEXTURE!r}); print('Processed file [1/1]'); "
        "print('Elapsed time: 0.1 [minutes]')"
    )

    engine.run(["-c", script], attempt / "extract.log")

    assert engine.gpu_evidence == [
        {
            "command": "-c",
            "attempt": "gpu",
            "log_path": str(attempt / "extract.log"),
            "returncode": 0,
            "lines": [BIND_TEXTURE],
        }
    ]


def test_streamed_cuda_error_before_a_crash_raises_with_evidence(
    tmp_path: Path,
) -> None:
    """The error carries the streamed line even when it left the output tail."""
    engine: Colmap = python_engine(tmp_path)
    script: str = (
        f"import sys; print({BIND_TEXTURE!r}); "
        "[print('filler', i) for i in range(150)]; sys.exit(3)"
    )

    with pytest.raises(ColmapError) as failure:
        engine.run(["-c", script], tmp_path / "extract.log")

    assert failure.value.gpu_related
    assert BIND_TEXTURE in failure.value.gpu_evidence


def test_auto_retries_on_cpu_after_a_siftgpu_crash() -> None:
    """Auto mode falls back when the only clue is SiftGPU's texture error."""
    crash: ColmapError = ColmapError(
        "feature_extractor", BIND_TEXTURE, Path("extract.log"), 0xC0000409
    )
    devices: list[ComputeDevice] = []

    def attempt(device: ComputeDevice) -> str:
        """Fail on the GPU and succeed on the CPU."""
        devices.append(device)
        if device == "gpu":
            raise crash
        return "matched"

    assert run_on_device("auto", attempt)[:2] == ("matched", "cpu")
    assert devices == ["gpu", "cpu"]
    with pytest.raises(ColmapError):
        run_on_device("gpu", attempt)


def test_auto_retries_when_gpu_leaves_photos_without_features(
    tmp_path: Path,
) -> None:
    """Zero-feature photos plus CUDA errors trigger the CPU retry in auto mode."""
    photos: dict[str, Photo] = {
        f"{index:06}.png": Photo(
            tmp_path / f"IMG_{index}.JPG", 400, 300, f"{index:06}.png", "x"
        )
        for index in (1, 2, 3)
    }
    engine: Colmap = Colmap(tmp_path / "colmap", {})
    manifest: dict[str, Any] = {"status": "running"}
    report: RunReport = RunReport(tmp_path / "run.json", manifest, False)
    points: np.ndarray = np.arange(40, dtype=np.float64).reshape(20, 2)
    names: list[str] = [photo.path.name for photo in photos.values()]

    def extract(engine_: Colmap, flags: Flags, job: Path, device: str, *_: Any) -> Path:
        """Record a SiftGPU error only on the GPU attempt."""
        if device == "gpu":
            engine_.gpu_evidence.append({"lines": [BIND_TEXTURE]})
        return job / device / "database.db"

    def counts(database: Path, _: dict[str, Photo]) -> MatchingCounts:
        """Leave the last photo empty on the GPU."""
        empty: bool = database.parent.name == "gpu"
        found: dict[str, int] = {
            name: 0 if empty and name == names[-1] else 900 for name in names
        }
        return {"keypoints": found, "descriptors": found, "raw_matched_pairs": 2}

    with (
        patch("auto_ddg_cutline.milestone2.extract_and_match", side_effect=extract),
        patch(
            "auto_ddg_cutline.milestone2.ordered_matches",
            return_value={(0, 1): (points, points)},
        ),
        patch("auto_ddg_cutline.milestone2.matching_counts", side_effect=counts),
        patch(
            "auto_ddg_cutline.milestone2.verified_pairs",
            return_value=[{"images": names[:2], "inliers": 20}],
        ),
    ):
        match_cutline_pairs(engine, FLAGS, tmp_path, "auto", photos, 1, report)
    report.finish()

    attempts: list[dict[str, Any]] = manifest["matching_attempts"]
    assert [item["device"] for item in attempts] == ["gpu", "cpu"]
    assert attempts[0]["photos_without_descriptors"] == ["IMG_3.JPG"]
    assert attempts[0]["gpu_evidence"] == [{"lines": [BIND_TEXTURE]}]
    assert attempts[1]["photos_without_descriptors"] == []
    assert "CUDA errors" in manifest["gpu_fallback"]
    assert manifest["feature_extraction"]["gpu_first_octave_long_edge"] is None


def test_gpu_probe_extracts_a_real_photo_at_native_size(tmp_path: Path) -> None:
    """The probe reports the native edge, SiftGPU's doubled edge and features."""
    photo: Path = tmp_path / "IMG_1.png"
    assert cv2.imwrite(str(photo), np.full((300, 400, 3), 90, dtype=np.uint8))
    engine: Colmap = Colmap(tmp_path / "colmap", {})
    job: Path = tmp_path / "probe"
    job.mkdir()

    def counts(_: Path, staged: dict[str, Photo]) -> MatchingCounts:
        """Report features for the staged photo."""
        found: dict[str, int] = {item.path.name: 812 for item in staged.values()}
        return {"keypoints": found, "descriptors": found, "raw_matched_pairs": 0}

    with (
        patch("auto_ddg_cutline.launcher_workflow.find_colmap", return_value=engine),
        patch(
            "auto_ddg_cutline.launcher_workflow.inspect_flags",
            return_value=("COLMAP 4.0", FLAGS),
        ),
        patch(
            "auto_ddg_cutline.launcher_workflow.extract_and_match",
            return_value=job / "gpu" / "database.db",
        ) as extract,
        patch("auto_ddg_cutline.launcher_workflow.matching_counts", side_effect=counts),
    ):
        manifest: dict[str, Any] = probe_gpu_extraction("colmap", job, photo)
        assert extract.call_args.args[3] == "gpu"
        assert "GPU probe passed on IMG_1.png" in describe_probe(manifest)

        engine.gpu_evidence.append({"lines": [BIND_TEXTURE]})
        retry: Path = tmp_path / "retry"
        retry.mkdir()
        with pytest.raises(ValueError, match="gpu_evidence"):
            probe_gpu_extraction("colmap", retry, photo)

    assert manifest["extraction_long_edge"] == 400
    assert manifest["gpu_first_octave_long_edge"] == 800
    assert manifest["descriptors"] == 812 and manifest["status"] == "complete"
    saved: dict[str, Any] = json.loads((retry / "run.json").read_bytes())
    assert saved["status"] == "failure"
