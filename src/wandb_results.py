"""Publish final metrics or backfill them from a local report or W&B Summary."""
import argparse
import json
from math import isfinite
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit


def _final_metrics(report):
    metrics = {"train_wall_hours": report["train_wall_hours"]}
    for split in ("val", "test"):
        metrics.update({
            f"{split}/{name}": value
            for name, value in report.get(split, {}).items()
            if value is not None
        })
    return metrics


def _publish_metrics(run, metrics, gpu):
    run.log(metrics)
    run.summary.update({**metrics, **({"gpu": gpu} if gpu is not None else {})})


def log_final_results(run, report):
    _publish_metrics(run, _final_metrics(report), report["gpu"])


def _run_path(reference):
    url = urlsplit(reference)
    parts = url.path.strip("/").split("/")
    if not url.scheme and not url.netloc and len(parts) == 3 and all(parts):
        return "/".join(parts)
    if url.scheme == "https" and url.netloc:
        if parts[-2:] == ["files", "wandb-summary.json"]:
            parts = parts[:-2]
        if len(parts) == 5 and parts[0] == "wandb":
            parts = parts[1:]
        if len(parts) == 4 and parts[2] == "runs" and all(parts):
            return "/".join([parts[0], parts[1], parts[3]])
    raise ValueError("Expected entity/project/run_id, a W&B run URL, or its wandb-summary.json link.")


def _local_report_path(args, parser):
    if not args.experiment:
        return args.report
    if not re.fullmatch(r"EXP-\d+", args.experiment):
        parser.error("--experiment must be an ID such as EXP-03.")
    runs = args.output_root / args.experiment
    latest_run = max((path for path in runs.glob("*/*") if path.is_dir()), default=None)
    if latest_run is None:
        parser.error(f"No local run directory under {runs}.")
    return latest_run / "metrics.json"


def _read_remote_summary(run):
    with TemporaryDirectory() as directory:
        with run.file("wandb-summary.json").download(root=directory) as file:
            summary = json.load(file)

    final_fields = {"train_wall_hours", "val/map50_95", "val/map50", "val/recall_text"}
    metrics = {
        name: value
        for name, value in summary.items()
        if (name.startswith("test/") or name in final_fields)
        and type(value) in (int, float)
        and isfinite(value)
    }
    return metrics, summary.get("gpu")


def _missing_yolo_epoch_metrics(run):
    names = {
        "metrics/mAP50-95(B)": "epoch_val/map50_95",
        "metrics/mAP50(B)": "epoch_val/map50",
    }
    configured_epochs = run.config.get("trainer", {}).get("epochs")
    legacy_by_epoch = {}
    recorded = set()
    for row in run.scan_history():
        epoch = row.get("epoch")
        if type(epoch) not in (int, float) or not isfinite(epoch) or epoch < 1 or epoch % 1 != 0:
            continue
        if configured_epochs is not None and epoch > configured_epochs:
            continue
        epoch = int(epoch)
        for legacy, canonical in names.items():
            value = row.get(legacy)
            if type(value) in (int, float) and isfinite(value):
                legacy_by_epoch.setdefault(epoch, {})[canonical] = value
            current = row.get(canonical)
            if type(current) in (int, float) and isfinite(current):
                recorded.add((epoch, canonical))

    pending = []
    for epoch, metrics in sorted(legacy_by_epoch.items()):
        missing = {name: value for name, value in metrics.items() if (epoch, name) not in recorded}
        if missing:
            pending.append({"epoch": epoch, **missing})
    return pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("report", nargs="?", type=Path, help="Path to the completed run's metrics.json")
    target.add_argument("--experiment", type=str.upper, help="Experiment ID, for example EXP-03")
    target.add_argument("--wandb-run", help="W&B run path, run URL, or wandb-summary.json link")
    parser.add_argument("--epoch-history", action="store_true",
                        help="Copy legacy YOLO epoch metrics to the shared epoch_val/* keys")
    parser.add_argument("--output-root", type=Path, default=Path("/kaggle/working/manga-runs"))
    args = parser.parse_args()

    if args.wandb_run:
        reference = args.wandb_run
        source = "wandb-summary.json"
    else:
        report_path = _local_report_path(args, parser)
        if not report_path.is_file():
            parser.error(f"No metrics report at {report_path}. A run must finish evaluation to create it.")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        reference = report.get("wandb_url") or ""
        source = report_path

    try:
        run_path = _run_path(reference)
    except ValueError as error:
        parser.error(str(error))
    entity, project, run_id = run_path.split("/")

    import wandb

    existing_run = wandb.Api().run(run_path)
    if args.epoch_history:
        rows = _missing_yolo_epoch_metrics(existing_run)
        if not rows:
            print(f"No legacy YOLO epoch metrics to add: {existing_run.url}")
            return
        with wandb.init(entity=entity, project=project, id=run_id, resume="must", mode="online") as run:
            run.define_metric("epoch", hidden=True)
            run.define_metric("epoch_val/*", step_metric="epoch")
            for row in rows:
                run.log(row)
            print(f"Published validation metrics for {len(rows)} epochs to {run.url}")
        return

    if args.wandb_run:
        metrics, gpu = _read_remote_summary(existing_run)
    else:
        metrics, gpu = _final_metrics(report), report.get("gpu")
    if not any(key.startswith("test/") for key in metrics):
        parser.error(f"{source} has no test results to restore.")

    history = existing_run.scan_history(keys=list(metrics))
    if any(all(row.get(key) == value for key, value in metrics.items()) for row in history):
        print(f"Final metrics already exist in W&B History: {existing_run.url}")
        return

    with wandb.init(entity=entity, project=project, id=run_id, resume="must", mode="online") as run:
        _publish_metrics(run, metrics, gpu)
        print(f"Published final metrics from {source} to {run.url}")


if __name__ == "__main__":
    main()
