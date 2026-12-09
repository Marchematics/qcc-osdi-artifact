"""Anonymized, atomically closed experiment outputs for multi-GPU v21 campaign."""
from __future__ import annotations

from contextlib import contextmanager
import gzip
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

MIB = 2 ** 20


def digest(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(2 ** 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def atomic_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
            temp = Path(f.name)
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def write_json(path, obj):
    payload = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if len(payload) > int(1.9 * MIB):
        payload = (json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n").encode()
    with atomic_file(path) as f:
        f.write(payload)


def write_rows(path, rows):
    with atomic_file(path) as f, gzip.GzipFile(fileobj=f, mode="wb", filename="", mtime=0) as z:
        for row in rows:
            z.write((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())


def receipt(path):
    path = Path(path)
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": digest(path)}


def _imported_source_paths(root: Path, manifest: dict) -> dict[str, str]:
    imported = set()
    for mod in tuple(sys.modules.values()):
        filename = vars(mod).get("__file__") if hasattr(mod, "__dict__") else None
        if not isinstance(filename, str) or not Path(filename).is_absolute():
            continue
        path = Path(filename).resolve()
        if path.suffix == ".py" and path.is_relative_to(root):
            imported.add(path.relative_to(root).as_posix())
    harness = sys.modules.get("v19_harness")
    if harness is not None:
        imported.add(Path(harness.c1lib.__file__).resolve().relative_to(root).as_posix())
    for rel in imported:
        if manifest["paths"].get(rel) != digest(root / rel):
            raise RuntimeError(f"unchecked or modified runtime module: {rel}")
    return {k: manifest["paths"][k] for k in sorted(imported)}


def _pkg_ver(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def provenance(*, gpu_required: bool = True, memory_fraction: float | None = None):
    root = Path(os.environ["V21_TASK"]).resolve()
    manifest_path = Path(os.environ["V21_JOB_DIR"]) / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    lock = json.loads((root / "input_manifest.json").read_text())
    src_paths = _imported_source_paths(root, manifest)
    out = {
        "source_commit": manifest["source_commit"],
        "source_manifest_sha256": digest(manifest_path),
        "source_paths": src_paths,
        "input_manifest_sha256": digest(root / "input_manifest.json"),
        "cache_root": str(Path(os.environ["V19_CACHE"]).resolve()),
        "inputs": lock,
        "argv": [Path(sys.argv[0]).as_posix(), *sys.argv[1:]],
    }
    if gpu_required:
        import torch

        frac = float(os.environ.get("V21_MEMORY_FRACTION", "0.88")) if memory_fraction is None else float(memory_fraction)
        driver_ver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=5,
        ).splitlines()[0].strip()
        out.update({
            "versions": {p: _pkg_ver(p) for p in ("torch", "transformers", "triton")},
            "nvidia_driver_version": driver_ver,
            "device": torch.cuda.get_device_name(0),
            "physical_gpu": int(os.environ["V21_PHYSICAL_GPU"]),
            "cuda_visible_device": os.environ["CUDA_VISIBLE_DEVICES"],
            "memory_fraction": frac,
            "preflight_free_mib": int(os.environ["V21_PREFLIGHT_FREE_MIB"]),
            "preflight_util_pct": int(os.environ["V21_PREFLIGHT_UTIL"]),
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        })
    return out


def checkpoint(name, status, *, rows=None, gpu_required: bool = True, memory_fraction: float | None = None, **fields):
    root = Path(os.environ["V21_JOB_DIR"])
    content = {
        "schema": f"osdi-v21/{name}",
        "status": status,
        "provenance": provenance(gpu_required=gpu_required, memory_fraction=memory_fraction),
        **fields,
    }
    if rows is not None:
        staged = root / f".per_request_{name}.jsonl.gz"
        write_rows(staged, rows)
        destination = root / f"per_request_{name}_{digest(staged)[:16]}.jsonl.gz"
        os.replace(staged, destination)
        content["per_request"] = receipt(destination)
    write_json(root / f"{name}.json", content)
    return content


def initialize_cuda(*, memory_fraction: float | None = None):
    import torch

    if (os.environ.get("V21_PHYSICAL_GPU") not in {"0", "1", "2", "3"}
            or not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-")
            or torch.cuda.device_count() != 1):
        raise RuntimeError("use the remote single-UUID GPU guard")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("determinism pin missing")
    frac = float(os.environ.get("V21_MEMORY_FRACTION", "0.88")) if memory_fraction is None else float(memory_fraction)
    if not (0.10 <= frac <= 0.95):
        raise ValueError(f"invalid memory fraction: {frac}")
    os.environ["V21_MEMORY_FRACTION"] = f"{frac:.6f}"
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(1)
