# Traffic Sign Detection - YOLOv8n + CBAM

基于 **YOLOv8n** 检测模型, 在主干网络(Backbone)中插入 **CBAM** (Convolutional Block Attention Module) 注意力机制, 使用 **GTSRB** (German Traffic Sign Recognition Benchmark) 数据集进行训练.

## 项目结构

```
traffic_sign_yolov8_cbam/
├── train.py                       # 训练入口
├── debug.py                       # 模型配置检查
├── data/
│   ├── GTSRB/                     # GTSRB 原始数据集
│   │   ├── Train.csv, Test.csv
│   │   └── Train/ (43 个类别文件夹)
│   └── gtsrb_yolo/                # 转换为 YOLO 格式的数据集
│       ├── data.yaml
│       ├── images/ (train + val)
│       └── labels/ (train + val)
├── models/
│   ├── cbam.py                    # CBAM 模块定义 (Ultralytics 8.4.48+已内置)
│   └── yolov8n-cbam.yaml          # YOLOv8n + CBAM 模型配置
├── scripts/
│   ├── detect_realtime.py         # 实时摄像头/视频检测
│   ├── detect_image.py            # 图片检测
│   └── convert_gtsrb_to_yolo.py   # GTSRB -> YOLO 格式转换
└── runs/detect/                   # 训练输出
    └── gtsrb_cbam[-N]/            # 每次训练的产物
```

## 快速开始

### 环境要求

- Python 3.8+
- PyTorch (CPU 或 CUDA)

### 安装依赖

```bash
pip install ultralytics opencv-python numpy pandas scikit-learn tqdm pyyaml
```

### 数据集

GTSRB 原始数据集已位于 `data/GTSRB/`, 并已转换为 YOLO 格式保存在 `data/gtsrb_yolo/`.

- 训练集: 31,367 张图片
- 验证集: 7,842 张图片
- 类别: 43 种德国交通标志

如需重新转换, 运行:

```bash
python scripts/convert_gtsrb_to_yolo.py
```

### 训练模型

```bash
# 默认训练 (100 epochs, 自动检测设备)
python train.py

# 指定训练轮数和设备
python train.py --epochs 50 --device cuda:0

# CPU 训练 (建议减少 epochs)
python train.py --epochs 10 --batch 8
```

训练完成后, 最佳权重保存在 `runs/detect/gtsrb_cbam/weights/best.pt`.

### 检测

**实时摄像头检测:**

```bash
python scripts/detect_realtime.py
```

**视频文件检测:**

```bash
python scripts/detect_realtime.py --source video.mp4
```

**图片检测:**

```bash
# 单张图片
python scripts/detect_image.py --source image.jpg

# 批量处理目录
python scripts/detect_image.py --source data/gtsrb_yolo/images/val/ --output results/

# 指定模型权重
python scripts/detect_image.py --source image.jpg --model runs/detect/gtsrb_cbam/weights/best.pt
```

## 模型

YOLOv8n-CBAM 在标准 YOLOv8n 的主干网络末端插入了 CBAM 注意力模块:

- **基础模型**: Ultralytics YOLOv8n (3.0M 参数)
- **改进**: 在 SPPF 层后加入 CBAM 模块
- **CBAM**: 串联 Channel Attention + Spatial Attention, 增强特征表示

CBAM 在 Ultralytics 8.4.48+ 中已内置支持, 直接通过 yaml 配置即可使用.

## 项目说明

1. **权重缺失**: 训练从未完成过, 目前没有可用的 `best.pt`. 需要运行 `python train.py` 训练模型.
2. **CBAM**: Ultralytics 8.4.48 已内置 CBAM 支持, `models/cbam.py` 作为参考保留.
3. **预训练**: 使用预训练权重可以显著加速收敛, 默认启用.

## 许可

本项目仅用于学习和研究目的. GTSRB 数据集遵循其原始许可.
