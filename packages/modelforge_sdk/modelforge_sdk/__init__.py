"""Zero-dependency worker SDK for ModelForge sandboxed scripts (#13).

Usage inside any user-authored or agent-authored script:
    import modelforge_sdk as mf

    spec = mf.load_spec()
    for step in range(1, 3 if mf.is_smoke_test() else 20):
        mf.log_metric(step=step, loss=1.0 / step)
    mf.publish_model("outbox/model", metrics={"final_loss": 0.5})
"""

from __future__ import annotations

import json
import math
import os
import shutil
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any


def _work_dir() -> Path:
    return Path(os.environ.get("MODELFORGE_WORK_DIR", ".")).resolve()


def _outbox_dir() -> Path:
    out = Path(os.environ.get("MODELFORGE_OUTBOX_DIR", str(_work_dir() / "outbox"))).resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


def is_smoke_test() -> bool:
    """Return True when the supervisor is running the mandatory 2-step smoke-test gate."""
    return os.environ.get("MODELFORGE_SMOKE_TEST") == "1"


def load_spec() -> dict[str, Any]:
    """Read `spec.json` and verified read-only `inputs/` paths."""
    spec_path = Path(os.environ.get("MODELFORGE_SPEC_PATH", str(_work_dir() / "spec.json")))
    if not spec_path.is_file():
        return {"inputs": {}, "smoke_test": is_smoke_test()}
    data = json.loads(spec_path.read_text(encoding="utf-8"))
    data.setdefault("smoke_test", is_smoke_test())
    return data


def log_metric(step: int, loss: float, **kwargs: Any) -> dict[str, Any]:
    """Emit a MetricPoint JSON record to MODELFORGE_STAGE_CHANNEL (if set) and `outbox/metrics.jsonl`."""
    loss_f = float(loss)
    if not math.isfinite(loss_f):
        raise ValueError(f"Non-finite loss {loss!r} at step {step}")
    point: dict[str, Any] = {
        "type": "metric",
        "step": int(step),
        "epoch": float(kwargs.pop("epoch", 0.0)),
        "loss": loss_f,
        "recorded_at": datetime.now(UTC).isoformat(),
    }
    for key, val in kwargs.items():
        if val is not None:
            point[key] = val

    metrics_file = _outbox_dir() / "metrics.jsonl"
    with metrics_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(point) + "\n")

    fd_str = os.environ.get("MODELFORGE_STAGE_CHANNEL")
    if fd_str and fd_str.isdigit():
        payload = (json.dumps(point) + "\n").encode("utf-8")
        try:
            os.write(int(fd_str), payload)
        except OSError:
            pass
    return point


def _hash_tree(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if path.is_file():
        data = path.read_bytes()
        records.append({"path": path.name, "sha256": sha256(data).hexdigest(), "size_bytes": len(data)})
        return records
    if path.is_dir():
        for file in sorted(path.rglob("*")):
            if file.is_file():
                data = file.read_bytes()
                records.append({
                    "path": file.relative_to(path).as_posix(),
                    "sha256": sha256(data).hexdigest(),
                    "size_bytes": len(data),
                })
    return records


def save_checkpoint(step: int, path: str | Path) -> Path:
    """Copy or index checkpoint files into `outbox/checkpoints/step-<step>/` with a SHA-256 manifest."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {src}")
    dest = _outbox_dir() / "checkpoints" / f"step-{int(step)}"
    dest.mkdir(parents=True, exist_ok=True)
    if src.is_file():
        shutil.copy2(src, dest / src.name)
    elif src.resolve() != dest.resolve():
        for item in src.rglob("*"):
            if item.is_file():
                rel = item.relative_to(src)
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)
    manifest = {
        "step": int(step),
        "created_at": datetime.now(UTC).isoformat(),
        "files": _hash_tree(dest),
    }
    manifest_path = dest / "checkpoint_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def publish_model(path: str | Path, metrics: dict[str, Any]) -> Path:
    """Record a checksummed model artifact receipt in `outbox/model_receipt.json`."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Model output path does not exist: {src}")
    out_model = _outbox_dir() / "model"
    out_model.mkdir(parents=True, exist_ok=True)
    if src.is_file():
        shutil.copy2(src, out_model / src.name)
    elif src.resolve() != out_model.resolve():
        for item in src.rglob("*"):
            if item.is_file():
                rel = item.relative_to(src)
                target = out_model / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)
    receipt = {
        "created_at": datetime.now(UTC).isoformat(),
        "smoke_test": is_smoke_test(),
        "metrics": metrics,
        "files": _hash_tree(out_model),
    }
    receipt_path = _outbox_dir() / "model_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt_path


def publish_dataset(rows_or_path: list[dict[str, Any]] | str | Path) -> Path:
    """Write transformed dataset rows as JSONL to `outbox/dataset.jsonl`."""
    dest = _outbox_dir() / "dataset.jsonl"
    if isinstance(rows_or_path, (str, Path)):
        src = Path(rows_or_path)
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        return dest
    with dest.open("w", encoding="utf-8") as handle:
        for row in rows_or_path:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return dest


def publish_eval(results: list[dict[str, Any]], *, summary: dict[str, Any] | None = None) -> Path:
    """Write custom evaluation case results and summary to `outbox/eval_results.json`."""
    dest = _outbox_dir() / "eval_results.json"
    payload = {
        "created_at": datetime.now(UTC).isoformat(),
        "total_cases": len(results),
        "summary": summary or {},
        "results": results,
    }
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dest


__all__ = [
    "is_smoke_test",
    "load_spec",
    "log_metric",
    "publish_dataset",
    "publish_eval",
    "publish_model",
    "save_checkpoint",
]
