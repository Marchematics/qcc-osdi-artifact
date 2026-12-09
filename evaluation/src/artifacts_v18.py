"""Anonymized, atomically closed experiment outputs."""
from __future__ import annotations

from contextlib import contextmanager
import gzip
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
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
    with atomic_file(path) as f:
        f.write((json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def write_rows(path, rows):
    with atomic_file(path) as f, gzip.GzipFile(fileobj=f, mode="wb", filename="", mtime=0) as z:
        for row in rows:
            z.write((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())


def receipt(path):
    path = Path(path)
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": digest(path)}


def provenance():
    import torch

    root = Path(os.environ["V18_TASK"]).resolve()
    manifest_path = Path(os.environ["V18_JOB_DIR"]) / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    imported = set()
    for mod in tuple(sys.modules.values()):
        filename = vars(mod).get("__file__") if hasattr(mod, "__dict__") else None
        if not isinstance(filename, str) or not Path(filename).is_absolute():
            continue
        path = Path(filename).resolve()
        if path.suffix == ".py" and path.is_relative_to(root):
            imported.add(path.relative_to(root).as_posix())
    harness = sys.modules.get("v18_harness")
    if harness is not None:
        imported.add(Path(harness.c1lib.__file__).resolve().relative_to(root).as_posix())
    lock = json.loads((root / "input_manifest.json").read_text())
    for rel in imported:
        if manifest["paths"].get(rel) != digest(root / rel):
            raise RuntimeError(f"unchecked or modified runtime module: {rel}")
    return {
        "source_commit": manifest["source_commit"],
        "source_manifest_sha256": digest(manifest_path),
        "source_paths": {k: manifest["paths"][k] for k in sorted(imported)},
        "input_manifest_sha256": digest(root / "input_manifest.json"),
        "inputs": lock,
        "versions": {p: version(p) for p in ("torch", "transformers", "triton")},
        "argv": [Path(sys.argv[0]).as_posix(), *sys.argv[1:]],
        "device": torch.cuda.get_device_name(0),
        "physical_gpu": int(os.environ["CUDA_VISIBLE_DEVICES"]),
        "memory_fraction": 0.88,
        "preflight_free_mib": int(os.environ["V18_PREFLIGHT_FREE_MIB"]),
        "preflight_util_pct": int(os.environ["V18_PREFLIGHT_UTIL"]),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }


def checkpoint(name, status, *, rows=None, **fields):
    root = Path(os.environ["V18_JOB_DIR"])
    content = {"schema": f"osdi-v18/{name}", "status": status, "provenance": provenance(), **fields}
    if rows is not None:
        # Content-address the sidecar so an interrupted new checkpoint leaves
        # the previous committed summary and its exact bytes both readable.
        staged = root / f".per_request_{name}.jsonl.gz"
        write_rows(staged, rows)
        destination = root / f"per_request_{name}_{digest(staged)[:16]}.jsonl.gz"
        os.replace(staged, destination)
        content["per_request"] = receipt(destination)
    write_json(root / f"{name}.json", content)
    return content


def initialize_cuda():
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"0", "3"} or torch.cuda.device_count() != 1:
        raise RuntimeError("use the remote single-GPU guard")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("determinism pin missing")
    torch.cuda.set_per_process_memory_fraction(0.88, 0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(1)
