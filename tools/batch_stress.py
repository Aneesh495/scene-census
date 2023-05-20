"""Exercise forced process restart and result recovery with the installed CLI."""

import argparse
from collections import Counter
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from scene_census.dataset import harbor
from scene_census.io import atomic_write, file_hash, load_json, png_bytes, write_json
from scene_census.oracle import reference_layers


def trial(campaign, cli, count):
    model = campaign / "models" / "synthetic-dense-tiny-413"
    model_sha = file_hash(model / "model.safetensors")
    source = load_json(campaign / "receipt.json")["source"]
    stop_after = count // 10
    with tempfile.TemporaryDirectory(prefix="scene-census-stress-") as directory:
        root, output = Path(directory) / "images", Path(directory) / "results"
        root.mkdir()
        for index in range(count):
            atomic_write(root / f"frame-{index:04}.png", png_bytes(harbor(index, "test").image))
        ledger = output / "batch.json"
        command = [str(cli.resolve()), "batch", str(root), "--output", str(output),
                   "--model", str(model / "model.safetensors"),
                   "--calibration", str(model / "calibration.json")]
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + 80
            while time.monotonic() < deadline and process.poll() is None:
                if ledger.is_file():
                    before = load_json(ledger)
                    if sum(item["status"] == "complete" for item in before["items"].values()) >= stop_after:
                        process.kill()
                        break
                time.sleep(.045)
            else:
                raise RuntimeError("The batch did not reach the planned interruption")
            _, error = process.communicate(timeout=12)
            if process.returncode != -9:
                raise RuntimeError(f"Expected forced process kill, saw {process.returncode}: {error}")
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=12)
        stopped = load_json(ledger)
        completed = {name: item for name, item in stopped["items"].items() if item["status"] == "complete"}
        if not stop_after <= len(completed) < count:
            raise RuntimeError("The stopped job did not leave pending items")

        missing, damaged = list(completed)[:2]
        (output / completed[missing]["result"]).unlink()
        damaged_file = output / completed[damaged]["result"]
        original = damaged_file.read_bytes()
        atomic_write(damaged_file, b"!" + original[1:])
        intact = {name: (output / entry["result"]).stat().st_mtime_ns for name, entry in completed.items()
                  if name not in (missing, damaged)}
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)

        final = load_json(ledger)
        statuses = Counter(item["status"] for item in final["items"].values())
        assert final["state"] == "complete" and statuses == {"complete": count}
        for name, item in final["items"].items():
            path = output / item["result"]
            prediction = load_json(path)
            assert item["bytes"] == path.stat().st_size and item["result_sha256"] == file_hash(path)
            assert item["sha256"] == file_hash(root / name) == prediction["image"]["sha256"]
            assert prediction["model"]["sha256"] == model_sha and prediction["model"]["source"] == source
            reference_layers(prediction)
            if name in intact:
                assert path.stat().st_mtime_ns == intact[name]
        repaired = [name for name, item in final["items"].items() if item.get("repairs")]
        assert set(repaired) == {missing, damaged}
        assert all(final["items"][name]["result_sha256"] == completed[name]["result_sha256"] for name in repaired)
        return {"source": source, "model_sha256": model_sha, "inputs": count, "completed": statuses["complete"],
                "signal": "SIGKILL", "completed_before_restart": len(completed), "preserved": len(intact),
                "missing_result_rebuilt": missing, "corrupt_result_rebuilt": damaged,
                "independent_geometry_checked": statuses["complete"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--cli", type=Path, default=Path(".venv/bin/scene-census"))
    parser.add_argument("--count", type=int, default=600)
    args = parser.parse_args()
    if not 100 <= args.count <= 2000:
        parser.error("Stress count must be 100 to 2,000")
    receipt = trial(args.campaign, args.cli, args.count)
    write_json(args.campaign / "batch-stress.json", receipt)
    print(receipt, file=sys.stderr)
