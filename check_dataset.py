"""Check the expected COCO files and check for book overlap."""
import hydra
from omegaconf import DictConfig

from src.data import inspect_splits


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    inspect_splits(cfg.dataset, ("train", "val", "test"))


if __name__ == "__main__":
    main()
