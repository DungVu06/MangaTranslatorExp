"""Publish final metrics or backfill them from a completed run report."""
import argparse
import json
from pathlib import Path
import re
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


def log_final_results(run, report):
    metrics = _final_metrics(report)
    run.log(metrics)
    run.summary.update({**metrics, "gpu": report["gpu"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("report", nargs="?", type=Path, help="Path to the completed run's metrics.json")
    target.add_argument("--experiment", type=str.upper, help="Experiment ID, for example EXP-03")
    parser.add_argument("--output-root", type=Path, default=Path("/kaggle/working/manga-runs"))
    args = parser.parse_args()
    report_path = args.report
    if args.experiment:
        if not re.fullmatch(r"EXP-\d+", args.experiment):
            parser.error("--experiment must be an ID such as EXP-03.")
        runs = args.output_root / args.experiment
        latest_run = max((path for path in runs.glob("*/*") if path.is_dir()), default=None)
        if latest_run is None:
            parser.error(f"No local run directory under {runs}.")
        report_path = latest_run / "metrics.json"
    if not report_path.is_file():
        parser.error(f"No metrics report at {report_path}. A run must finish evaluation to create it.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if "test" not in report:
        parser.error("This report has no test results. Use a report from a run that completed test.")

    url = urlsplit(report.get("wandb_url") or "")
    path = url.path.strip("/").split("/")
    if url.scheme != "https" or not url.netloc or len(path) != 4 or path[2] != "runs" or not all(path):
        parser.error("The report must contain the URL of an existing W&B run.")
    entity, project, _, run_id = path

    import wandb

    metrics = _final_metrics(report)
    existing_run = wandb.Api().run(f"{entity}/{project}/{run_id}")
    history = existing_run.scan_history(keys=list(metrics))
    if any(all(row.get(key) == value for key, value in metrics.items()) for row in history):
        print(f"Final metrics already exist in W&B History: {existing_run.url}")
        return

    with wandb.init(entity=entity, project=project, id=run_id, resume="must", mode="online") as run:
        log_final_results(run, report)
        print(f"Published final metrics from {report_path} to {run.url}")


if __name__ == "__main__":
    main()
