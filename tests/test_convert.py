import os
import stat
import subprocess
import sys
from pathlib import Path


def _create_fake_colmap(tmp_path: Path, mode: str) -> Path:
    """Create an executable wrapper around a Python COLMAP stub."""
    stub_py = tmp_path / "fake_colmap_stub.py"
    stub_py.write_text(
        f"""import json
import sys
from pathlib import Path

MODE = {mode!r}
args = sys.argv[1:]
subcommand = args[0] if args else ""

if "--help" in args or "-h" in args:
    if MODE == "modern":
        if subcommand == "feature_extractor":
            print("  --FeatureExtraction.use_gpu arg (=1)")
        elif subcommand == "exhaustive_matcher":
            print("  --FeatureMatching.use_gpu arg (=1)")
    elif MODE == "legacy":
        if subcommand == "feature_extractor":
            sys.stdout.buffer.write(
                b"COLMAP (Sch\\xf6nberger)\\n  --SiftExtraction.use_gpu arg (=1)\\n"
            )
        elif subcommand == "exhaustive_matcher":
            sys.stdout.buffer.write(
                b"COLMAP (Sch\\xf6nberger)\\n  --SiftMatching.use_gpu arg (=1)\\n"
            )
    elif MODE == "empty_help":
        sys.exit(1)
    sys.exit(0)

log_path = Path({str(tmp_path / "invocations.jsonl")!r})
with log_path.open("a", encoding="utf-8") as handle:
    handle.write(json.dumps(args) + "\\n")

if subcommand == "feature_extractor":
    if MODE in ("modern", "empty_help") and "--SiftExtraction.use_gpu" in args:
        sys.stderr.write(
            "Failed to parse options - unrecognised option "
            "'--SiftExtraction.use_gpu'.\\n"
        )
        sys.exit(1)
    if MODE == "legacy" and "--FeatureExtraction.use_gpu" in args:
        sys.stderr.write(
            "Failed to parse options - unrecognised option "
            "'--FeatureExtraction.use_gpu'.\\n"
        )
        sys.exit(1)
elif subcommand == "exhaustive_matcher":
    if MODE in ("modern", "empty_help") and "--SiftMatching.use_gpu" in args:
        sys.stderr.write(
            "Failed to parse options - unrecognised option "
            "'--SiftMatching.use_gpu'.\\n"
        )
        sys.exit(1)
    if MODE == "legacy" and "--FeatureMatching.use_gpu" in args:
        sys.stderr.write(
            "Failed to parse options - unrecognised option "
            "'--FeatureMatching.use_gpu'.\\n"
        )
        sys.exit(1)
elif subcommand == "mapper":
    out_idx = args.index("--output_path") + 1
    sparse_zero = Path(args[out_idx]) / "0"
    sparse_zero.mkdir(parents=True, exist_ok=True)
elif subcommand == "image_undistorter":
    out_idx = args.index("--output_path") + 1
    sparse_dir = Path(args[out_idx]) / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    (sparse_dir / "cameras.bin").write_bytes(b"")
""",
        encoding="utf-8",
    )

    if sys.platform == "win32":
        wrapper = tmp_path / "fake_colmap.bat"
        wrapper.write_text(
            f'@echo off\r\n"{sys.executable}" "{stub_py}" %*\r\n',
            encoding="utf-8",
        )
    else:
        wrapper = tmp_path / "fake_colmap.sh"
        wrapper.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{stub_py}" "$@"\n',
            encoding="utf-8",
        )
        os.chmod(wrapper, os.stat(wrapper).st_mode | stat.S_IXUSR)
    return wrapper


def _run_convert(repo_root: Path, source_dir: Path, colmap_exe: Path, extra_args=None):
    cmd = [
        sys.executable,
        str(repo_root / "convert.py"),
        "-s",
        str(source_dir),
        "--colmap_executable",
        str(colmap_exe),
    ]
    if extra_args:
        cmd.extend(extra_args)
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def test_convert_uses_modern_feature_gpu_options(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    source_dir = tmp_path / "scene"
    (source_dir / "input").mkdir(parents=True)
    colmap_exe = _create_fake_colmap(tmp_path, mode="modern")

    result = _run_convert(repo_root, source_dir, colmap_exe)
    assert result.returncode == 0, result.stderr + result.stdout

    invocations = (tmp_path / "invocations.jsonl").read_text(encoding="utf-8")
    assert "--FeatureExtraction.use_gpu" in invocations
    assert "--FeatureMatching.use_gpu" in invocations
    assert "--SiftExtraction.use_gpu" not in invocations
    assert "--SiftMatching.use_gpu" not in invocations


def test_convert_preserves_legacy_sift_gpu_options(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    source_dir = tmp_path / "scene"
    (source_dir / "input").mkdir(parents=True)
    colmap_exe = _create_fake_colmap(tmp_path, mode="legacy")

    result = _run_convert(repo_root, source_dir, colmap_exe, extra_args=["--no_gpu"])
    assert result.returncode == 0, result.stderr + result.stdout

    invocations = (tmp_path / "invocations.jsonl").read_text(encoding="utf-8")
    assert "--SiftExtraction.use_gpu" in invocations
    assert "--SiftMatching.use_gpu" in invocations
    assert '"--SiftExtraction.use_gpu", "0"' in invocations
    assert '"--SiftMatching.use_gpu", "0"' in invocations


def test_convert_defaults_to_modern_options_when_help_fails(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    source_dir = tmp_path / "scene"
    (source_dir / "input").mkdir(parents=True)
    colmap_exe = _create_fake_colmap(tmp_path, mode="empty_help")

    result = _run_convert(repo_root, source_dir, colmap_exe)
    assert result.returncode == 0, result.stderr + result.stdout

    invocations = (tmp_path / "invocations.jsonl").read_text(encoding="utf-8")
    assert "--FeatureExtraction.use_gpu" in invocations
    assert "--FeatureMatching.use_gpu" in invocations
