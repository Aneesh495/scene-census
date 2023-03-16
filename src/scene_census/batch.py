"""A resumable snapshot of a folder with immutable inputs and atomic outcomes."""

import fcntl
from pathlib import Path
from threading import Event

from .io import CensusError, atomic_write, bounded_read, canonical, digest, load_json, write_json

FORMATS = {".jpg", ".jpeg", ".png", ".webp"}
LIMIT = 2000
RESULT_BYTE_LIMIT = 400_000_000


def discover(root):
    found = []
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink() or path.suffix.lower() not in FORMATS:
            continue
        if len(found) >= LIMIT:
            raise CensusError("batch_limit", f"Batch accepts up to {LIMIT} images")
        found.append(path)
    return sorted(found)


def snapshot(path):
    try:
        return {"sha256": digest(bounded_read(path)), "status": "pending"}
    except (OSError, CensusError) as error:
        return {"status": "error", "code": getattr(error, "code", "read"), "message": str(error)}


def run_batch(root, output, predictor, *, tile=False, domain="standard", stop=None, limit=None):
    stop = stop or Event()
    root, output = Path(root).resolve(), Path(output).resolve()
    if not root.is_dir() or root == output or root in output.parents:
        raise CensusError("batch_path", "Batch output must sit outside an existing input folder")
    output.mkdir(parents=True, exist_ok=True)
    ledger = output / "batch.json"
    configuration = {"root": str(root), "model": predictor.model_sha,
                     "calibration": predictor.calibration_sha, "tile": tile, "domain": domain}
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise CensusError("batch_busy", "This batch is already processing") from error
        if ledger.exists():
            record = load_json(ledger)
            if record["version"] != 1 or record["configuration"] != configuration:
                raise CensusError("batch_config", "Resume requires the original inputs and model options")
        else:
            record = {"version": 1, "configuration": configuration, "state": "running", "items": {
                path.relative_to(root).as_posix(): snapshot(path) for path in discover(root)}}
            write_json(ledger, record)
        processed = 0
        output_bytes = sum(item.get("bytes", 0) for item in record["items"].values())
        for name, item in record["items"].items():
            if item["status"] != "pending":
                continue
            if stop.is_set() or (limit is not None and processed >= limit):
                break
            path = (root / name).resolve()
            try:
                if root not in path.parents or digest(bounded_read(path)) != item["sha256"]:
                    raise CensusError("changed_input", "Input changed after the batch snapshot")
                result = predictor.file(path, tile=tile, domain=domain)
                if result["image"]["sha256"] != item["sha256"]:
                    raise CensusError("changed_input", "Input changed during inference")
                result_name = digest(name.encode()) + ".json"
                payload = canonical(result) + b"\n"
                if output_bytes + len(payload) > RESULT_BYTE_LIMIT:
                    raise CensusError("batch_storage", "Batch exhausted its result storage budget")
                atomic_write(output / "predictions" / result_name, payload)
                output_bytes += len(payload)
                item.update(status="complete", result="predictions/" + result_name, bytes=len(payload))
            except (OSError, CensusError) as error:
                item.update(status="error", code=getattr(error, "code", "read"), message=str(error))
            processed += 1
            write_json(ledger, record)
        record["state"] = "paused" if any(r["status"] == "pending" for r in record["items"].values()) else "complete"
        write_json(ledger, record)
        return record
