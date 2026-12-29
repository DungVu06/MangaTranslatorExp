# Manga Detector Experiments

Repo độc lập cho thí nghiệm detector Manga109. Hydra ghép các nhóm `dataset`, `model`, `trainer` và `logger`. Mỗi lượt chạy lưu config trong thư mục output riêng.

## Chạy trên Kaggle

Mở [notebook Manga109](kaggle/manga109_experiments.ipynb), gắn dataset Manga109, bật GPU và Internet. Chạy setup một lần mỗi phiên, sau đó đổi `experiment=...` ở dòng CLI cuối cho mỗi run. Thêm `dataset.version=...` để lưu phiên bản dataset. Để lặp lại đúng một run, dùng commit train đã ghi trong W&B và commit DEIMv2 đã ghi cho các run DEIMv2.

| Run ID | Preset | Model | Input |
| --- | --- | --- | ---: |
| EXP-01 | `exp01` | YOLO26n | 640 |
| EXP-02 | `exp02` | YOLO26n | 960 |
| EXP-03 | `exp03` | DEIMv2-Pico | 640 |
| EXP-04 | `exp04` | DEIMv2-N | 640 |
| EXP-05 | `exp05` | YOLO26s | 640 |
| EXP-06 | `exp06` | DEIMv2-Femto | 416 |
| EXP-07 | `exp07` | DEIMv2-Atto | 320 |
| EXP-08 | `exp08` | NanoDet-Plus-m | 320 |

Chạy W&B online với Kaggle Secret `WANDB_API_KEY`. Nếu repo GitHub riêng tư, chạy cell Python dưới đây trước cell clone để cấu hình xác thực từ Kaggle Secret `GITHUB_TOKEN` có quyền đọc repo. Token nằm trong biến môi trường của phiên Kaggle.

```python
import os
from pathlib import Path
from kaggle_secrets import UserSecretsClient

os.environ["MANGA_GIT_TOKEN"] = UserSecretsClient().get_secret("GITHUB_TOKEN")
askpass = Path("/tmp/manga-git-askpass")
askpass.write_text('#!/bin/sh\ncase "$1" in *Username*) echo x-access-token;; *) printenv MANGA_GIT_TOKEN;; esac\n')
askpass.chmod(0o700)
os.environ["GIT_ASKPASS"] = str(askpass)
```

Có thể bỏ qua cell W&B secret khi chạy `logger.mode=offline` hoặc `logger.mode=disabled`.

Các run mặc định dùng 30 epoch, batch 4 và seed 42. YOLO dùng letterbox, DEIMv2 dùng resize vuông theo pipeline HGNetv2. Cả hai dùng trọng số COCO và giảm augment trong lượt sàng lọc. EXP-02 giữ cấu hình của EXP-01 và đổi input. Khi GPU hết bộ nhớ, giảm `trainer.batch_size` và ghi lại thay đổi.

Trainer chọn checkpoint có mAP50–95 trên val cao nhất trong từng run. Evaluator dùng cùng các COCO JSON gốc để báo cáo mAP50–95, mAP50 và recall lớp text ở IoU 0.50, confidence 0.25. `evaluation.test=false` cho phép sàng lọc bằng val trước khi báo cáo test. Giờ train gồm validation trong vòng train. YOLO và DEIMv2 gửi `epoch_val/map50_95` và `epoch_val/map50` lên W&B theo trục `epoch`. Test được chấm một lần trên checkpoint đã chọn. Mỗi metric test có một điểm trong History và một giá trị trong Summary.

EXP-08 tự checkout mã nguồn NanoDet khi thiếu config upstream và cần Internet ở lần chạy đầu. Cell cài dependencies trong notebook cài `requirements-nanodet.txt`. EXP-08 fine-tune NanoDet-Plus-m từ trọng số COCO bằng vòng lặp PyTorch. NanoDet dùng resize vuông, chuẩn hóa ảnh và NMS mặc định của NanoDet (score floor 0.05, tối đa 100 detection mỗi trang), rồi chấm bằng evaluator COCO chung. File `nanodet_best.pth` là checkpoint có val mAP50–95 cao nhất.

Split test có số trang, thời gian dự đoán, thời gian chấm COCO, tổng thời gian và throughput. Thời gian dự đoán gồm đọc ảnh, tiền xử lý, inference và hậu xử lý với batch đã chọn. Tổng thời gian tính từ khi bắt đầu dự đoán tới khi chấm xong, sau khi tải model và đọc annotation JSON. Dùng throughput này để so các run trên cùng GPU và batch. Lấy p95 batch 1 trên máy đích khi benchmark deploy.

Kết quả nằm trong `/kaggle/working/manga-runs/<Run ID>/`, cùng checkpoint và `metrics.json` để điền vào Excel. Với W&B online, checkpoint và báo cáo được lưu vào artifact.

```bash
python train.py experiment=exp01 dataset=manga109_kaggle logger.mode=offline
```

## Xem kết quả trên W&B

So thời gian và độ chính xác test giữa các run trong bảng Runs. Thêm các cột `test/map50_95`, `test/recall_text`, `test/predict_avg_ms_per_page` và `train_wall_hours`. Dùng biểu đồ `epoch_val/map50_95` để xem đường học.

Nếu run cũ đã có `metrics.json` nhưng thiếu điểm trong chart, dùng lệnh bên dưới với W&B SDK đã nâng cấp và key của cùng project. Lệnh kiểm tra History của run theo URL trong báo cáo và chỉ gửi nếu chưa có điểm với cùng bộ số liệu cuối.

```bash
python -m src.wandb_results --experiment EXP-03
```

`--experiment` dùng thư mục của lượt chạy mới nhất. Để gửi lại một lượt khác, truyền đường dẫn `metrics.json` trực tiếp. Nếu lượt mới nhất bị dừng trước khi chấm xong, cần có báo cáo của lượt đã hoàn tất để gửi số test.

Nếu file local đã mất, truyền đường dẫn run, URL của run hoặc link `wandb-summary.json`. Lệnh đọc các số test trong file W&B và khôi phục History của chính run đó.

```bash
python -m src.wandb_results --wandb-run ENTITY/PROJECT/RUN_ID
```

Để đưa các run YOLO cũ vào chart `epoch_val/*`, gửi lại lịch sử val đã có trên W&B sang các key chung. Lệnh giữ nguyên epoch và chỉ bổ sung những điểm còn thiếu.

```bash
python -m src.wandb_results --wandb-run ENTITY/PROJECT/RUN_ID --epoch-history
```

## Thêm detector đầu tiên

- Tạo `configs/model/<model>.yaml` với tên model, trọng số khởi tạo và kích thước input.
- Tạo `configs/trainer/<trainer>.yaml` với `_target_` trỏ tới lớp trainer và các tham số như batch size, số epoch. Đặt code trainer trong `src/trainers/`. Hydra khởi tạo lớp từ config.
- Trainer triển khai `fit(cfg, output_dir, run)` và trả về đường dẫn checkpoint, số giờ train, hàm dự đoán COCO và danh sách file bổ sung.

```bash
python train.py model=MODEL trainer=TRAINER dataset.root=/path/to/manga109 dataset.version=VERSION
```

`logger.mode=offline` lưu W&B tại Kaggle để sync sau. `logger.mode=disabled` chạy không có W&B.
