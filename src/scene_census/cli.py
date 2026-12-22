"""Console entry points for the Scene Census workflow."""

import argparse
from pathlib import Path
import signal
import sys
from threading import Event

from .io import CensusError, canonical

DEFAULT_MODEL = "runs/demo/model.safetensors"


def parser():
    root = argparse.ArgumentParser(prog="scene-census")
    tasks = root.add_subparsers(dest="command", required=True)
    train = tasks.add_parser("train", help="fit a fresh model")
    train.add_argument("--detector", choices=("dense", "query"), default="dense")
    train.add_argument("--profile", choices=("tiny", "small"), default="tiny")
    train.add_argument("--seed", type=int, default=413)
    train.add_argument("--steps", type=int, default=420)
    train.add_argument("--examples", type=int, default=256)
    train.add_argument("--batch", type=int, default=8)
    train.add_argument("--threads", type=int, default=2)
    train.add_argument("--exposure", action="store_true", help="add unlabeled procedural object shapes")
    train.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    train.add_argument("--source", required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--manifest", type=Path)
    train.add_argument("--corpus", type=Path)
    demo = tasks.add_parser("demo", help="generate and score an offline panorama")
    demo.add_argument("--output", type=Path, default=Path("runs/demo"))
    demo.add_argument("--source", default="local-demo")
    demo.add_argument("--model", type=Path)
    demo.add_argument("--calibration", type=Path)
    calibrate = tasks.add_parser("calibrate", help="fit held-out abstention rules")
    infer = tasks.add_parser("infer", help="export a raw-pixel panoptic annotation")
    infer.add_argument("image", type=Path)
    batch = tasks.add_parser("batch", help="process or resume a frozen folder")
    batch.add_argument("folder", type=Path)
    batch.add_argument("--limit", type=int)
    evaluate = tasks.add_parser("evaluate", help="score a checkpoint on the frozen test split")
    for command in (calibrate, infer, batch, evaluate):
        command.add_argument("--output", type=Path, required=True)
    for command in (calibrate, evaluate):
        command.add_argument("--manifest", type=Path)
        command.add_argument("--corpus", type=Path)
    web = tasks.add_parser("review", help="start the loopback photo workbench")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--database", type=Path, default=Path("review-data/workspace.sqlite"))
    web.add_argument("--initial", type=Path)
    for command in (calibrate, infer, batch, web, evaluate):
        command.add_argument("--model", type=Path, default=Path(DEFAULT_MODEL))
        command.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    for command in (infer, batch, web):
        command.add_argument("--calibration", type=Path)
        command.add_argument("--tile", action="store_true")
        command.add_argument("--domain", default="standard")
    evaluate.add_argument("--calibration", type=Path)
    acceptance = tasks.add_parser("acceptance", help="run the matched CPU preview campaign")
    acceptance.add_argument("--output", type=Path, required=True)
    acceptance.add_argument("--source", required=True)
    acceptance.add_argument("--manifest", type=Path)
    acceptance.add_argument("--corpus", type=Path)
    verify = tasks.add_parser("verify", help="independently replay a preview evidence bundle")
    verify.add_argument("directory", type=Path)
    verify.add_argument("--source", required=True)
    verify.add_argument("--negatives", action="store_true")
    verify.add_argument("--corpus", type=Path)
    verify.add_argument("--manifest", type=Path)
    return root


def dataset_option(args):
    if (args.manifest is None) != (args.corpus is None):
        raise CensusError("manifest", "Supply both --manifest and --corpus for external data")


def demo_run(output, source, model=None, calibration=None):
    from .calibrate import fit
    from .dataset import harbor
    from .io import atomic_write, decode, png_bytes, write_json
    from .metrics import report
    from .predict import Predictor
    from .training import TrainingConfig, train

    if model is None:
        model = output / "model.safetensors"
        train(TrainingConfig(), output, source)
        calibration = output / "calibration.json"
        fit(Predictor(model), calibration)
    predictor = Predictor(model, calibration)
    sample = harbor(4, "test", panorama=True)
    payload = png_bytes(sample.image)
    image, metadata = decode(payload)
    prediction = predictor.predict(image, metadata, tile=True)
    truth = {**sample.annotation, "coordinates": "raw", "image": metadata}
    metrics = report([{"id": sample.id, "site": sample.site, "truth": truth, "prediction": prediction}],
                     bootstrap=0)
    atomic_write(output / "panorama.png", payload)
    write_json(output / "truth.json", truth)
    write_json(output / "prediction.json", prediction)
    write_json(output / "metrics.json", metrics)
    return {"output": str(output), "model": predictor.model_sha, "source": predictor.meta["source"],
            "panorama_pq": metrics["pq"]}


def execute(args):
    if args.command == "train":
        from .training import TrainingConfig, train
        dataset_option(args)
        config = TrainingConfig(args.detector, args.profile, args.seed, args.steps, args.examples,
                                args.batch, args.device, args.threads, args.exposure)
        return train(config, args.output, args.source, args.corpus, args.manifest)
    if args.command == "demo":
        return demo_run(args.output, args.source, args.model, args.calibration)
    if args.command in {"acceptance", "verify"}:
        from .evidence import acceptance, verify
        dataset_option(args)
        if args.command == "acceptance":
            return acceptance(args.output, args.source, args.corpus, args.manifest)
        return verify(args.directory, args.source, args.corpus, args.manifest, args.negatives)

    from .predict import Predictor
    model = Predictor(args.model, getattr(args, "calibration", None), args.device)
    if args.command == "calibrate":
        from .calibrate import fit
        from .dataset import frozen_manifest
        dataset_option(args)
        samples = None
        if args.manifest:
            _, corpus = frozen_manifest(args.corpus, args.manifest)
            samples = [sample for sample in corpus if sample.split == "calibration"]
        return fit(model, args.output, samples)

    if args.command == "evaluate":
        from .evidence import evaluate, photo_split, results, synthetic_test, write_rows
        from .io import file_hash, write_json
        dataset_option(args)
        manifest_hash, photos = photo_split(args.corpus, args.manifest)
        samples = [sample for sample in photos if sample.split == "test"] if photos else synthetic_test()
        rows, timing = evaluate(model, samples)
        results_path = args.output / "evaluation.json.gz"
        write_rows(results_path, rows)
        summary = {"version": 1, "model_sha256": model.model_sha, "source": model.meta["source"],
                   "calibration_sha256": model.calibration_sha, "manifest_records_sha256": manifest_hash,
                   "device": args.device, "predictions_sha256": file_hash(results_path),
                   "metrics": results(rows), "performance": timing}
        write_json(args.output / "metrics.json", summary)
        return {"output": str(args.output), "model": model.model_sha, "images": len(samples),
                "pq": summary["metrics"]["all"]["pq"]}
    if args.command == "infer":
        from .io import write_json
        result = model.file(args.image, tile=args.tile, domain=args.domain)
        write_json(args.output, result)
        return {"output": str(args.output), "segments": len(result["segments"]), "model": model.model_sha}
    if args.command == "batch":
        from .batch import run_batch
        stop = Event()
        previous = signal.signal(signal.SIGINT, lambda _number, _frame: stop.set())
        try:
            result = run_batch(args.folder, args.output, model, tile=args.tile, domain=args.domain,
                               stop=stop, limit=args.limit)
            return {"state": result["state"], "items": len(result["items"]),
                    "errors": sum(row["status"] == "error" for row in result["items"].values())}
        finally:
            signal.signal(signal.SIGINT, previous)
    if args.command == "review":
        from .io import bounded_read
        from .web import Station
        with Station(args.port, args.database, model) as station:
            if args.initial:
                station.store.add(bounded_read(args.initial), args.initial.name, args.tile, args.domain)
            print(f"http://127.0.0.1:{station.server_port}", flush=True)
            try:
                station.serve_forever()
            except KeyboardInterrupt:
                pass
        return None
    raise AssertionError(args.command)


def main():
    try:
        result = execute(parser().parse_args())
    except (CensusError, OSError, ValueError) as error:
        print(canonical({"error": getattr(error, "code", "operation"), "message": str(error)}).decode(),
              file=sys.stderr)
        return 2
    if result is not None:
        print(canonical(result).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
