# Manga Detector Experiments

Repo độc lập cho thí nghiệm detector Manga109. Hydra ghép các nhóm `dataset`, `model`, `trainer` và `logger`. Mỗi lượt chạy lưu config trong thư mục output riêng.

## Chạy trên Kaggle

Mở [notebook Manga109](kaggle/manga109_experiments.ipynb), gắn dataset Manga109, bật GPU và Internet. Chọn một Run ID và điền phiên bản dataset trong cell đầu. Notebook clone repo và cài dependencies của trainer đã chọn. Dùng commit SHA trong `REPO_REV` để lặp lại run.

| Run ID | Preset | Model | Input |
| --- | --- | --- | ---: |
| EXP-01 | `exp01` | YOLO26n | 640 |
| EXP-02 | `exp02` | YOLO26n | 960 |
| EXP-03 | `exp03` | DEIMv2-Pico | 640 |
| EXP-04 | `exp04` | DEIMv2-N | 640 |

Chạy W&B online với Kaggle Secret `WANDB_API_KEY`. Nếu repo GitHub riêng tư, đặt `PRIVATE_REPO = True` và tạo secret `GITHUB_TOKEN` có quyền đọc repo.

Bốn run mặc định dùng 30 epoch, batch 4 và seed 42. YOLO dùng letterbox, DEIMv2 dùng resize vuông theo pipeline HGNetv2. Cả hai dùng trọng số COCO và giảm augment trong lượt sàng lọc. EXP-02 giữ cấu hình của EXP-01 và đổi input. Khi GPU hết bộ nhớ, giảm `BATCH_SIZE` và ghi lại thay đổi.

Trainer chọn checkpoint có mAP50–95 trên val cao nhất trong từng run. Evaluator dùng cùng các COCO JSON gốc để báo cáo mAP50–95, mAP50 và recall lớp text ở IoU 0.50, confidence 0.25. `EVALUATE_TEST = False` cho phép sàng lọc bằng val trước khi báo cáo test. Giờ train gồm validation trong vòng train. Các run DEIMv2 gửi đường cong theo epoch lên W&B sau khi tiến trình train hoàn tất.

Split test có số trang, thời gian dự đoán, thời gian chấm COCO, tổng thời gian và throughput. Thời gian dự đoán gồm đọc ảnh, tiền xử lý, inference và hậu xử lý với batch đã chọn. Tổng thời gian tính từ khi bắt đầu dự đoán tới khi chấm xong, sau khi tải model và đọc annotation JSON. Dùng throughput này để so các run trên cùng GPU và batch. Lấy p95 batch 1 trên máy đích khi benchmark deploy.

Kết quả nằm trong `/kaggle/working/manga-runs/<Run ID>/`, cùng checkpoint và `metrics.json` để điền vào Excel. Với W&B online, checkpoint và báo cáo được lưu vào artifact.

```bash
python train.py experiment=exp01 dataset=manga109_kaggle logger.mode=offline
```

## Thêm detector đầu tiên

- Tạo `configs/model/<model>.yaml` với tên model, trọng số khởi tạo và kích thước input.
- Tạo `configs/trainer/<trainer>.yaml` với `_target_` trỏ tới lớp trainer và các tham số như batch size, số epoch. Đặt code trainer trong `src/trainers/`. Hydra khởi tạo lớp từ config.
- Trainer triển khai `fit(cfg, output_dir, run)` và trả về đường dẫn checkpoint, số giờ train, hàm dự đoán COCO và danh sách file bổ sung.

```bash
python train.py model=MODEL trainer=TRAINER dataset.root=/path/to/manga109 dataset.version=VERSION
```

`logger.mode=offline` lưu W&B tại Kaggle để sync sau. `logger.mode=disabled` chạy không có W&B.
