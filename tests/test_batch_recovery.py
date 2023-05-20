import tempfile
import unittest
from pathlib import Path

from scene_census.batch import run_batch
from scene_census.geometry import document
from scene_census.io import digest, file_hash, load_json, write_json


class Predictor:
    model_sha = "checkpoint"
    calibration_sha = "rules"

    def file(self, path, *, tile, domain):
        return document(1, 1, [], image={"sha256": file_hash(path)},
                        model={"sha256": self.model_sha, "calibration_sha256": self.calibration_sha},
                        mode={"tile": tile, "domain": domain})


class BatchRecoveryTests(unittest.TestCase):
    def test_missing_and_corrupt_results_recover_and_legacy_migrates(self):
        with tempfile.TemporaryDirectory() as directory:
            root, output = Path(directory) / "photos", Path(directory) / "batch"
            root.mkdir()
            for name in ("missing.jpg", "damaged.jpg", "legacy.jpg", "intact.jpg"):
                (root / name).write_bytes(name.encode())
            predictor = Predictor()
            original = run_batch(root, output, predictor)
            items = original["items"]
            missing = output / items["missing.jpg"]["result"]
            damaged = output / items["damaged.jpg"]["result"]
            untouched = output / items["intact.jpg"]["result"]
            intact_time = untouched.stat().st_mtime_ns
            missing.unlink()
            raw = damaged.read_bytes()
            damaged.write_bytes(b"!" + raw[1:])
            legacy = items["legacy.jpg"]
            expected_legacy = legacy.pop("result_sha256")
            write_json(output / "batch.json", original)

            repaired = run_batch(root, output, predictor, limit=1)
            self.assertEqual(repaired["state"], "paused")
            self.assertEqual(repaired["items"]["legacy.jpg"]["result_sha256"], expected_legacy)
            repaired = run_batch(root, output, predictor)
            self.assertEqual(repaired["state"], "complete")
            self.assertEqual(untouched.stat().st_mtime_ns, intact_time)
            self.assertEqual([repaired["items"][key]["repairs"] for key in ("missing.jpg", "damaged.jpg")], [1, 1])
            for item in repaired["items"].values():
                output_file = output / item["result"]
                self.assertEqual(digest(output_file.read_bytes()), item["result_sha256"])
            self.assertEqual(load_json(output / "batch.json"), repaired)

    def test_cannot_rebuild_when_snapshotted_source_changed(self):
        with tempfile.TemporaryDirectory() as directory:
            root, output = Path(directory) / "photos", Path(directory) / "batch"
            root.mkdir()
            source = root / "frame.png"
            source.write_bytes(b"original")
            predictor = Predictor()
            record = run_batch(root, output, predictor)
            (output / record["items"]["frame.png"]["result"]).unlink()
            source.write_bytes(b"new")
            item = run_batch(root, output, predictor)["items"]["frame.png"]
            self.assertEqual((item["status"], item["code"]), ("error", "changed_input"))


if __name__ == "__main__":
    unittest.main()
