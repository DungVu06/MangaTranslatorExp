"""Launch a configured detector trainer."""
from time import perf_counter

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from src.data import inspect_splits


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    if not cfg.model.name or not cfg.trainer.get("_target_"):
        raise ValueError("Select model=<name> and trainer=<name> before training.")

    inspect_splits(cfg.dataset, ("train", "val"))
    output_dir = HydraConfig.get().runtime.output_dir
    trainer = instantiate(cfg.trainer, _recursive_=False)
    if cfg.logger.mode == "disabled":
        trainer.fit(cfg=cfg, output_dir=output_dir, run=None)
        return

    import wandb

    with wandb.init(
        project=cfg.logger.project,
        mode=cfg.logger.mode,
        name=cfg.model.name,
        dir=output_dir,
        config=OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
    ) as run:
        start = perf_counter()
        trainer.fit(cfg=cfg, output_dir=output_dir, run=run)
        run.summary["train_wall_hours"] = (perf_counter() - start) / 3600


if __name__ == "__main__":
    main()
