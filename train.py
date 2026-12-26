"""Launch a configured detector trainer and report val/test COCO metrics."""
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
from time import perf_counter

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from src.data import inspect_splits
from src.wandb_results import log_final_results


def evaluate_split(annotations, predict, text_confidence, *, measure_time=False):
    import torch

    from src.evaluation import evaluate_coco

    if not measure_time:
        return evaluate_coco(annotations, list(predict(annotations)), text_confidence)

    pages = len(annotations["images"])
    torch.cuda.synchronize(0)
    started = perf_counter()
    predictions = list(predict(annotations))
    torch.cuda.synchronize(0)
    predicted = perf_counter()
    metrics = evaluate_coco(annotations, predictions, text_confidence)
    finished = perf_counter()
    predict_seconds = predicted - started
    return {
        **metrics,
        "pages": pages,
        "predict_wall_s": predict_seconds,
        "coco_eval_wall_s": finished - predicted,
        "total_wall_s": finished - started,
        "predict_pages_per_s": pages / predict_seconds,
        "predict_avg_ms_per_page": 1000 * predict_seconds / pages,
    }


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    if not cfg.model.name or not cfg.trainer.get("_target_"):
        raise ValueError("Select experiment=exp01, exp02, exp03 or exp04.")

    import torch
    from src.trainers import read_split

    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU accelerator in Kaggle.")
    splits = ("val", "test") if cfg.evaluation.test else ("val",)
    inspect_splits(cfg.dataset, ("train", *splits))
    output = Path(HydraConfig.get().runtime.output_dir).resolve()
    trainer = instantiate(cfg.trainer, _recursive_=False)
    resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    context = nullcontext()
    if cfg.logger.mode != "disabled":
        import wandb

        context = wandb.init(
            project=cfg.logger.project, mode=cfg.logger.mode, dir=str(output),
            name=f"{cfg.project.run_id}-{cfg.model.name}",
            config={**resolved, "git_revision": revision},
        )

    with context as run:
        if run is not None:
            run.define_metric("epoch", hidden=True)
            run.define_metric("epoch_val/*", step_metric="epoch")
            run.define_metric("loss/*", step_metric="epoch")
        checkpoint, hours, predict, extra_files = trainer.fit(cfg, output_dir=output, run=run)
        report = {
            "run_id": cfg.project.run_id, "model": cfg.model.name, "imgsz": cfg.model.imgsz,
            "git_revision": revision, "dataset_version": cfg.dataset.version, "seed": cfg.project.seed,
            "checkpoint": str(checkpoint), "train_wall_hours": hours,
            "gpu": torch.cuda.get_device_name(0), "batch_size": cfg.trainer.batch_size,
            "text_confidence": cfg.evaluation.text_confidence,
            "wandb_url": run.url if run else None,
        }
        for split in splits:
            annotations = read_split(cfg.dataset, split)
            report[split] = evaluate_split(
                annotations, predict, cfg.evaluation.text_confidence, measure_time=(split == "test"),
            )
        report_path = output / "metrics.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        if run is not None:
            log_final_results(run, report)
            if cfg.logger.mode == "online":
                artifact = wandb.Artifact(f"{cfg.project.run_id}-detector", type="model")
                for path in [checkpoint, report_path, output / ".hydra" / "config.yaml", *extra_files]:
                    if path.is_file():
                        artifact.add_file(str(path))
                run.log_artifact(artifact)


if __name__ == "__main__":
    main()
