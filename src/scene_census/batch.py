"""A resumable snapshot of a folder with immutable inputs and atomic outcomes."""

import fcntl
import json
from pathlib import Path
from threading import Event

from .geometry import validate
from .io import CensusError, atomic_write, bounded_read, canonical, digest, load_json, write_json

FORMATS = {".jpg", ".jpeg", ".png", ".webp"}
LIMIT = 2000
RESULT_BYTE_LIMIT = 400_000_000
RESULT_FILE_LIMIT = 8_000_000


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



def result_path(name):
    return "predictions/" + digest(name.encode()) + ".json"


def resume_outputs(output, ledger, record):
    """Verify completed outputs and upgrade pre-checksum ledgers in place."""
    config = record["configuration"]
    output_bytes = 0
    changed = False
    for name, item in record["items"].items():
        if item["status"] != "complete":
            continue
        try:
            relative = result_path(name)
            if item["result"] != relative:
                raise ValueError("Unexpected result path")
            saved = output / relative
            if saved.is_symlink():
                raise ValueError("Unexpected result symlink")
            payload = bounded_read(saved, RESULT_FILE_LIMIT)
            checksum = digest(payload)
            if "result_sha256" in item:
                if item["result_sha256"] != checksum or item["bytes"] != len(payload):
                    raise ValueError("Result digest or length changed")
            else:
                scene = json.loads(payload)
                validate(scene)
                if (scene["image"]["sha256"] != item["sha256"]
                        or scene["model"]["sha256"] != config["model"]
                        or scene["model"]["calibration_sha256"] != config["calibration"]
                        or scene["mode"]["tile"] != config["tile"]
                        or scene["mode"]["domain"] != config["domain"]):
                    raise ValueError("Legacy result provenance differs")
                item.update(result_sha256=checksum, bytes=len(payload))
                changed = True
            output_bytes += len(payload)
        except (OSError, ValueError, KeyError, TypeError):
            record["items"][name] = {"sha256": item["sha256"], "status": "pending",
                                      "repairs": item.get("repairs", 0) + 1}
            changed = True
    if changed:
        if any(item["status"] == "pending" for item in record["items"].values()):
            record["state"] = "paused"
        write_json(ledger, record)
    return output_bytes

def run_batch(root, output, predictor, *, tile=False, domain="standard", stop=None, limit=None):
    if limit is not None and (type(limit) is not int or not 1 <= limit <= LIMIT):
        raise CensusError("batch_limit", f"Pause limit must be between 1 and {LIMIT}")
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
        output_bytes = 0
        if ledger.exists():
            record = load_json(ledger)
            if record["version"] != 1 or record["configuration"] != configuration:
                raise CensusError("batch_config", "Resume requires the original inputs and model options")
            output_bytes = resume_outputs(output, ledger, record)
        else:
            record = {"version": 1, "configuration": configuration, "state": "running", "items": {
                path.relative_to(root).as_posix(): snapshot(path) for path in discover(root)}}
            write_json(ledger, record)
        processed = 0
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
                relative = result_path(name)
                payload = canonical(result) + b"\n"
                if len(payload) > RESULT_FILE_LIMIT or output_bytes + len(payload) > RESULT_BYTE_LIMIT:
                    raise CensusError("batch_storage", "Batch exhausted its result storage budget")
                atomic_write(output / relative, payload)
                output_bytes += len(payload)
                item.update(status="complete", result=relative, bytes=len(payload), result_sha256=digest(payload))
            except (OSError, CensusError) as error:
                item.update(status="error", code=getattr(error, "code", "read"), message=str(error))
            processed += 1
            write_json(ledger, record)
        record["state"] = "paused" if any(r["status"] == "pending" for r in record["items"].values()) else "complete"
        write_json(ledger, record)
        return record
