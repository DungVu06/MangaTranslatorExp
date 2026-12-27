"""Train YOLO26 and DEIMv2 and return inference over the original COCO splits."""
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import yaml

from src.evaluation import detections


def read_split(dataset, split):
    return json.loads(Path(dataset[f"{split}_annotations"]).read_text(encoding="utf-8"))


def _yolo_data(dataset, output):
    root = output / "yolo_data"
    original_root = Path(dataset.images).resolve()
    lists = {}
    for split in ("train", "val"):
        coco = read_split(dataset, split)
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        boxes = defaultdict(list)
        for anno in coco["annotations"]:
            if not anno.get("iscrowd", 0):
                boxes[anno["image_id"]].append(anno)
        paths = []
        for image in coco["images"]:
            image_id = image["id"]
            source = original_root / image["file_name"]
            link = image_dir / f"{image_id}{source.suffix.lower()}"
            link.symlink_to(source)
            paths.append(str(link))
            width, height = image["width"], image["height"]
            lines = []
            for anno in boxes[image_id]:
                x, y, w, h = anno["bbox"]
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(width, x + w), min(height, y + h)
                if x2 > x1 and y2 > y1:
                    label = {1: 0, 2: 1}[anno["category_id"]]
                    coords = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                              (x2 - x1) / width, (y2 - y1) / height)
                    lines.append(f"{label} " + " ".join(f"{value:.8f}" for value in coords))
            (label_dir / f"{image_id}.txt").write_text("\n".join(lines), encoding="utf-8")
        listing = root / f"{split}.txt"
        listing.write_text("\n".join(paths) + "\n", encoding="utf-8")
        lists[split] = str(listing)
    config = root / "data.yaml"
    config.write_text(yaml.safe_dump({**lists, "names": {0: "frame", 1: "text"}}, sort_keys=False),
                      encoding="utf-8")
    return config


class UltralyticsTrainer:
    def __init__(self, epochs, batch_size):
        self.epochs = epochs
        self.batch_size = batch_size

    def fit(self, cfg, output_dir, run):
        from ultralytics import YOLO, settings

        settings.update({"wandb": False})
        data = _yolo_data(cfg.dataset, output_dir)
        model = YOLO(cfg.model.weights)
        if run:
            def log_epoch(trainer):
                scores = trainer.metrics
                run.log({
                    "epoch": trainer.epoch + 1,
                    "epoch_val/map50_95": scores["metrics/mAP50-95(B)"],
                    "epoch_val/map50": scores["metrics/mAP50(B)"],
                })
            model.add_callback("on_fit_epoch_end", log_epoch)
        started = perf_counter()
        model.train(
            data=str(data), imgsz=cfg.model.imgsz, epochs=self.epochs, batch=self.batch_size,
            workers=cfg.dataset.num_workers, seed=cfg.project.seed, device=0,
            project=str(output_dir), name="yolo", exist_ok=True, patience=0,
            mosaic=0.0, mixup=0.0, copy_paste=0.0, cutmix=0.0, fliplr=0.0, flipud=0.0,
            hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, translate=0.0, scale=0.0, augmentations=[],
        )
        hours = (perf_counter() - started) / 3600
        checkpoint = Path(model.trainer.best)
        best = YOLO(str(checkpoint))

        def predict(coco):
            root = Path(cfg.dataset.images).resolve()
            path_to_id = {str((root / image["file_name"]).resolve()): image["id"] for image in coco["images"]}
            listing = output_dir / "predict_images.txt"
            listing.write_text("\n".join(path_to_id) + "\n", encoding="utf-8")
            results = best.predict(
                source=str(listing), stream=True, imgsz=cfg.model.imgsz, max_det=300,
                batch=self.batch_size, device=0, conf=0.001, verbose=False,
            )
            for result in results:
                boxes = result.boxes.cpu()
                yield from detections(path_to_id[str(Path(result.path).resolve())],
                                      boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())

        return checkpoint, hours, predict, [
            output_dir / "yolo" / "args.yaml", output_dir / "yolo" / "results.csv",
        ]


def _deim_annotations(dataset, split, output):
    coco = read_split(dataset, split)
    coco["categories"] = [
        {**category, "id": category["id"] - 1}
        for category in sorted(coco["categories"], key=lambda category: category["id"])
    ]
    coco["annotations"] = [
        {**annotation, "id": index, "category_id": annotation["category_id"] - 1}
        for index, annotation in enumerate(coco["annotations"], start=1)
    ]
    target = output / f"{split}_deim.json"
    target.write_text(json.dumps(coco), encoding="utf-8")
    return target


def _log_deim_epochs(path, offset, run):
    if not path.is_file():
        return offset

    with path.open("rb") as stream:
        stream.seek(offset)
        while line := stream.readline():
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            metrics = {"epoch": row["epoch"] + 1, "loss/deimv2_train_total": row.get("train_loss")}
            if scores := row.get("test_coco_eval_bbox"):
                metrics["epoch_val/map50_95"] = scores[0]
                metrics["epoch_val/map50"] = scores[1]
            run.log(metrics)
            offset = stream.tell()
    return offset


def _run_deim_training(command, *, cwd, epoch_log, run):
    if run is None:
        subprocess.run(command, cwd=cwd, check=True)
        return

    offset = 0
    with subprocess.Popen(command, cwd=cwd) as process:
        while True:
            try:
                exit_code = process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                offset = _log_deim_epochs(epoch_log, offset, run)
            else:
                _log_deim_epochs(epoch_log, offset, run)
                break
    if exit_code:
        raise subprocess.CalledProcessError(exit_code, command)


class DEIMv2Trainer:
    def __init__(self, epochs, batch_size, upstream_root):
        self.epochs = epochs
        self.batch_size = batch_size
        self.upstream_root = Path(upstream_root).resolve()

    def fit(self, cfg, output_dir, run):
        import gdown
        import torch
        from PIL import Image
        from torchvision.transforms import Compose, Resize, ToTensor

        upstream_config = self.upstream_root / cfg.model.upstream_config
        if not upstream_config.is_file():
            raise FileNotFoundError(f"Clone DEIMv2 first. Config missing: {upstream_config}")
        source_revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=self.upstream_root, text=True
        ).strip()
        if run:
            run.config.update({"deimv2_revision": source_revision})
        (output_dir / "deimv2_revision.txt").write_text(source_revision + "\n", encoding="utf-8")
        weights = output_dir / "coco_pretrained.pth"
        if not gdown.download(id=cfg.model.weights_drive_id, output=str(weights)):
            raise RuntimeError("DEIMv2 pretrained weights could not be downloaded.")
        image_size = [cfg.model.imgsz, cfg.model.imgsz]
        resize_ops = [{"type": "Resize", "size": image_size},
                      {"type": "ConvertPILImage", "dtype": "float32", "scale": True}]
        train_ops = [
            {"type": "SanitizeBoundingBoxes", "min_size": 1},
            *resize_ops,
            {"type": "SanitizeBoundingBoxes", "min_size": 1},
            {"type": "ConvertBoxes", "fmt": "cxcywh", "normalize": True},
        ]
        native = {
            "__include__": [str(upstream_config)],
            "num_classes": 2, "remap_mscoco_category": False,
            "eval_spatial_size": image_size, "epoches": self.epochs,
            "warmup_iter": 100, "flat_epoch": max(1, self.epochs // 2), "no_aug_epoch": 0,
            "checkpoint_freq": self.epochs + 1,
            "DEIMCriterion": {"matcher": {"matcher_change_epoch": self.epochs}},
        }
        if top_queries := cfg.model.get("postprocessor_top_queries"):
            native["PostProcessor"] = {"num_top_queries": top_queries}
        for split, key, ops in [
            ("train", "train_dataloader", train_ops), ("val", "val_dataloader", resize_ops),
        ]:
            native[key] = {
                "num_workers": cfg.dataset.num_workers, "total_batch_size": self.batch_size,
                "dataset": {
                    "img_folder": str(Path(cfg.dataset.images).resolve()),
                    "ann_file": str(_deim_annotations(cfg.dataset, split, output_dir)),
                    "transforms": {"ops": ops},
                },
            }
        native["train_dataloader"]["collate_fn"] = {
            "stop_epoch": self.epochs, "base_size_repeat": None,
            "mixup_prob": 0.0, "copyblend_prob": 0.0,
        }
        native_config = output_dir / "deimv2.yaml"
        native_config.write_text(yaml.safe_dump(native, sort_keys=False), encoding="utf-8")
        training_dir = output_dir / "deimv2"
        epoch_log = training_dir / "log.txt"
        started = perf_counter()
        _run_deim_training(
            [sys.executable, str(Path(__file__).with_name("deimv2_entrypoint.py").resolve()),
             "-c", str(native_config), "-t", str(weights),
             "--device", "cuda:0", "--seed", str(cfg.project.seed), "--use-amp",
             "--output-dir", str(training_dir)],
            cwd=self.upstream_root, epoch_log=epoch_log, run=run,
        )
        hours = (perf_counter() - started) / 3600
        checkpoint = training_dir / "best_stg1.pth"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"No best validation checkpoint was saved: {checkpoint}")

        # Use the same model and geometry as the upstream inference pipeline.
        sys.path.insert(0, str(self.upstream_root))
        from engine.core import YAMLConfig

        config = YAMLConfig(str(native_config))
        config.yaml_cfg["HGNetv2"]["pretrained"] = False
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = config.model
        model.load_state_dict(state["ema"]["module"] if "ema" in state else state["model"])
        model = model.to("cuda:0").eval()
        postprocess = config.postprocessor.to("cuda:0").eval()
        transform = Compose([Resize(image_size), ToTensor()])
        root = Path(cfg.dataset.images)

        @torch.inference_mode()
        def predict(coco):
            images = coco["images"]
            for offset in range(0, len(images), self.batch_size):
                batch = images[offset:offset + self.batch_size]
                tensors, sizes = [], []
                for image in batch:
                    with Image.open(root / image["file_name"]) as source:
                        sizes.append(source.size)
                        tensors.append(transform(source.convert("RGB")))
                outputs = postprocess(model(torch.stack(tensors).cuda()), torch.tensor(sizes, device="cuda:0"))
                for image, result in zip(batch, outputs):
                    yield from detections(image["id"], result["boxes"].tolist(),
                                          result["scores"].tolist(), result["labels"].tolist())

        return checkpoint, hours, predict, [native_config, epoch_log, output_dir / "deimv2_revision.txt"]
