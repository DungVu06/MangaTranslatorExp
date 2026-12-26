"""Run upstream DEIMv2 with its legacy torchvision transforms enabled."""
from pathlib import Path
import runpy
import sys


def enable_legacy_transforms():
    from torchvision.transforms.v2 import Transform
    from engine.data.transforms import ConvertBoxes, ConvertPILImage

    # New torchvision dispatches through transform() instead of _transform().
    base_transform = getattr(Transform, "transform", None)
    if base_transform is None:
        return
    for transform in (ConvertPILImage, ConvertBoxes):
        legacy = transform.__dict__.get("_transform")
        if transform.transform is base_transform and legacy is not None:
            transform.transform = legacy


if __name__ == "__main__":
    upstream_root = Path.cwd()
    sys.path.insert(0, str(upstream_root))
    enable_legacy_transforms()
    runpy.run_path(str(upstream_root / "train.py"), run_name="__main__")
