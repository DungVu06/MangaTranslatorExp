# Manga Detector Experiments

Repo độc lập cho thí nghiệm detector Manga109. Hydra ghép các nhóm `dataset`, `model`, `trainer` và `logger`. Mỗi lượt chạy lưu config trong thư mục output riêng.

## Chạy trên Kaggle

1. Gắn dataset Manga109. Clone repo và checkout commit muốn chạy.
2. Cài dependencies và kiểm tra config, split trong notebook:

```python
%cd /kaggle/working/manga-detector-training
%pip install -r requirements.txt
```

```python
dataset_version = "DIEN_PHIEN_BAN_KAGGLE"
!python train.py --cfg job --resolve dataset=manga109_kaggle dataset.version={dataset_version}
!python check_dataset.py dataset=manga109_kaggle dataset.version={dataset_version}
```

3. Với run online, tạo Kaggle Secret tên `WANDB_API_KEY` và nạp trước khi gọi CLI:

```python
import os
from kaggle_secrets import UserSecretsClient

os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
```

## Thêm detector đầu tiên

- Tạo `configs/model/<model>.yaml` với tên model, trọng số khởi tạo và kích thước input.
- Tạo `configs/trainer/<trainer>.yaml` với `_target_` trỏ tới lớp trainer và các tham số như batch size, số epoch. Đặt code trainer trong `src/trainers/`. Hydra khởi tạo lớp từ config.
- Trainer triển khai `fit(*, cfg, output_dir, run)`. Dùng `cfg.project.seed`, log metric validation bằng `run.log(...)` khi có W&B run, lưu/upload checkpoint từ `output_dir`.

```bash
python train.py model=MODEL trainer=TRAINER dataset.root=/path/to/manga109 dataset.version=VERSION
```

`logger.mode=offline` lưu W&B tại Kaggle để sync sau. `logger.mode=disabled` chạy không có W&B. Hai config `none` là mặc định để xem config và kiểm tra dữ liệu trong khi chọn detector đầu tiên.
