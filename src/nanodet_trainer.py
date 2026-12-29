"""Train NanoDet-Plus using its upstream model, dataset and postprocessor."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

import yaml

from src.evaluation import detections, evaluate_coco
from src.trainers import read_split


NANODET_URL = "https://github.com/RangiLyu/nanodet.git"


def _ensure_checkout(root, relative_config, revision):
    config = root / relative_config
    if config.is_file():
        return config

    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    env.pop("GIT_ASKPASS", None)
    if not (root / ".git").exists():
        print(f"Cloning NanoDet into {root}", flush=True)
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", NANODET_URL, str(root)], env=env, check=True)

    revision_available = subprocess.run(
        ["git", "cat-file", "-e", f"{revision}^{{commit}}"], cwd=root,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
    )
    if revision_available.returncode:
        subprocess.run(["git", "fetch", "--depth", "1", NANODET_URL, revision],
                       cwd=root, env=env, check=True)
    subprocess.run(["git", "checkout", "--detach", revision], cwd=root, env=env, check=True)
    if not config.is_file():
        raise FileNotFoundError(f"NanoDet checkout {revision} is missing {config}")
    return config


def _training_batch(samples):
    import torch

    return {
        "img": torch.stack([sample["img"] for sample in samples]),
        "gt_bboxes": [sample["gt_bboxes"] for sample in samples],
        "gt_labels": [sample["gt_labels"] for sample in samples],
        "gt_bboxes_ignore": [sample["gt_bboxes_ignore"] for sample in samples],
    }


def _load_coco_weights(model, weight_path):
    import torch

    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=True)
    source = checkpoint.get("state_dict", checkpoint)
    target = model.state_dict()
    compatible = {}
    for name, parameter in source.items():
        name = name.removeprefix("module.").removeprefix("model.")
        if name in target and parameter.shape == target[name].shape:
            compatible[name] = parameter
    if not any(name.startswith("backbone.") for name in compatible):
        raise ValueError(f"No NanoDet backbone weights matched {weight_path}")
    model.load_state_dict(compatible, strict=False)
    print(f"Transferred {len(compatible)}/{len(target)} NanoDet tensors from COCO.")


def _predict_pages(model, preprocess, image_root, coco, size, batch_size, device):
    import cv2
    import torch

    images = coco["images"]
    for offset in range(0, len(images), batch_size):
        batch = images[offset:offset + batch_size]
        tensors, matrices = [], []
        for info in batch:
            path = image_root / info["file_name"]
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(f"NanoDet could not read {path}")
            prepared = preprocess(None, {"img": image}, size)
            tensors.append(torch.from_numpy(prepared["img"].transpose(2, 0, 1)))
            matrices.append(prepared["warp_matrix"])

        metadata = {
            "img": torch.stack(tensors).to(device),
            "img_info": {name: [info[name] for info in batch] for name in ("id", "height", "width")},
            "warp_matrix": matrices,
        }
        results = model.head.post_process(model(metadata["img"]), metadata)
        for image_id, classes in results.items():
            for label, boxes in classes.items():
                yield from detections(
                    image_id, (box[:4] for box in boxes),
                    (box[4] for box in boxes), [label] * len(boxes),
                )


class NanoDetTrainer:
    def __init__(self, epochs, batch_size, learning_rate, upstream_root):
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.upstream_root = Path(upstream_root).resolve()

    def fit(self, cfg, output_dir, run):
        import gdown
        import numpy as np
        import torch
        upstream_config = _ensure_checkout(
            self.upstream_root, cfg.model.upstream_config, cfg.model.upstream_revision,
        )
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=self.upstream_root, text=True,
        ).strip()
        sys.path.insert(0, str(self.upstream_root))
        from nanodet.data.dataset import build_dataset
        from nanodet.data.transform import Pipeline
        from nanodet.model.arch import build_model
        from nanodet.util.config import CfgNode

        if run is not None:
            run.config.update({"nanodet_revision": revision})
        revision_path = output_dir / "nanodet_revision.txt"
        revision_path.write_text(revision + "\n", encoding="utf-8")

        random.seed(cfg.project.seed)
        np.random.seed(cfg.project.seed)
        torch.manual_seed(cfg.project.seed)
        settings = yaml.safe_load(upstream_config.read_text(encoding="utf-8"))
        architecture = settings["model"]["arch"]
        architecture["head"]["num_classes"] = 2
        architecture["aux_head"]["num_classes"] = 2
        architecture["backbone"]["pretrain"] = False
        size = [cfg.model.imgsz, cfg.model.imgsz]
        image_root = Path(cfg.dataset.images).resolve()
        val_cfg = settings["data"]["val"]
        train_cfg = {
            **settings["data"]["train"],
            "img_path": str(image_root), "ann_path": cfg.dataset.train_annotations,
            "input_size": size, "keep_ratio": val_cfg["keep_ratio"],
            "pipeline": val_cfg["pipeline"],
        }
        native_config = output_dir / "nanodet.yaml"
        native_config.write_text(yaml.safe_dump({
            "model": settings["model"],
            "data": {"train": train_cfg, "val": {
                **val_cfg, "input_size": size, "img_path": str(image_root),
                "ann_path": cfg.dataset.val_annotations,
            }},
            "epochs": self.epochs, "batch_size": self.batch_size,
            "learning_rate": self.learning_rate, "grad_clip": settings["grad_clip"],
        }, sort_keys=False), encoding="utf-8")

        weights = output_dir / "coco_pretrained.pth"
        if not gdown.download(id=cfg.model.weights_drive_id, output=str(weights)):
            raise RuntimeError("NanoDet COCO weights could not be downloaded.")
        model = build_model(CfgNode(settings["model"]))
        _load_coco_weights(model, weights)
        device = torch.device("cuda:0")
        model.to(device)
        loader = torch.utils.data.DataLoader(
            build_dataset(train_cfg, "train"), batch_size=self.batch_size,
            shuffle=True, num_workers=cfg.dataset.num_workers,
            collate_fn=_training_batch, drop_last=True, pin_memory=True,
        )
        if not len(loader):
            raise ValueError("NanoDet requires at least one complete training batch.")

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.learning_rate,
            weight_decay=settings["schedule"]["optimizer"]["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs, eta_min=self.learning_rate / 20,
        )
        preprocess = Pipeline(val_cfg["pipeline"], val_cfg["keep_ratio"])
        validation = read_split(cfg.dataset, "val")

        @torch.inference_mode()
        def predict(coco):
            yield from _predict_pages(model, preprocess, image_root, coco, size, self.batch_size, device)

        checkpoint = output_dir / "nanodet_best.pth"
        best_map = float("-inf")
        started = perf_counter()
        for epoch in range(self.epochs):
            model.train()
            model.set_epoch(epoch)
            loss_sum = torch.zeros((), device=device)
            for batch in loader:
                batch["img"] = batch["img"].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                _, loss, _ = model.forward_train(batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), settings["grad_clip"], error_if_nonfinite=True,
                )
                optimizer.step()
                loss_sum += loss.detach()
            scheduler.step()
            loss_average = loss_sum.item() / len(loader)

            model.eval()
            with redirect_stdout(io.StringIO()):
                val = evaluate_coco(validation, list(predict(validation)), cfg.evaluation.text_confidence)
            print(f"NanoDet epoch {epoch + 1}/{self.epochs} loss={loss_average:.4f} val mAP50–95={val['map50_95']:.4f}")
            if run is not None:
                run.log({
                    "epoch": epoch + 1, "loss/nanodet_train_total": loss_average,
                    "epoch_val/map50_95": val["map50_95"], "epoch_val/map50": val["map50"],
                })
            if val["map50_95"] > best_map:
                best_map = val["map50_95"]
                temporary = checkpoint.with_suffix(".tmp")
                torch.save(model.state_dict(), temporary)
                temporary.replace(checkpoint)

        hours = (perf_counter() - started) / 3600
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        return checkpoint, hours, predict, [native_config, revision_path]
