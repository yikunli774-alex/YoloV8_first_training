# 🐾 Wildlife YOLOv8 项目日志

**项目名称：** YoloV8_self_tracking  
**数据集：** Wildlife Detection (Roboflow, 8 classes, ~80 samples)  
**模型：** YOLOv8  
**硬件：** MacBook M3, 18GB Unified Memory  
**训练环境：** Conda `yolo` 环境，MPS 后端

---

## 环境配置

### 问题 1：VS Code 找不到 yolo conda 环境的 interpreter

**现象：** Select Interpreter 列表里只有 `base`，没有 `yolo`。

**解决：**
1. 在 terminal 里找到 yolo 的 Python 路径：
   ```bash
   conda run -n yolo which python
   ```
2. 在 Select Interpreter → "Enter interpreter path..." 手动输入路径。

---

## 数据集准备

### 数据集选型

- 目标：8 类野生动物目标检测（Bear, Cheetah, Elephant, Hyena, Lion, Rhinosauras, Tiger, Wild_Boar）
- 来源：[Roboflow Universe - Wildlife Detection](https://universe.roboflow.com/psm-g8de2/wildlife-detection-xd6ml/dataset/3)
- 格式：YOLOv8（含 `train/valid/test` 分好的文件夹和 `data.yaml`）

### 问题 2：data.yaml 路径配置

**现象：** 不确定是否需要手动配置路径。

**解决：** Roboflow 导出的 `data.yaml` 已自带绝对路径，无需修改。最终 yaml：

```yaml
train: /path/to/dataset/train/images
val: /path/to/dataset/valid/images
test: /path/to/dataset/test/images

nc: 8
names: ['Bear', 'Cheetah', 'Elephant', 'Hyena', 'Lion', 'Rhinosauras', 'Tiger', 'Wild_Boar']
```

> `roboflow:` 字段为 Roboflow 元数据，YOLOv8 训练时自动忽略，无影响。

---

## 模型训练

### 训练脚本

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(
    data="/path/to/dataset/data.yaml",
    epochs=50,
    imgsz=640,
    batch=-1   # AutoBatch，自动根据内存选择 batch size
)
```

### 问题 3：NMS time limit exceeded 警告

**现象：**
```
WARNING ⚠️ NMS time limit 3.600s exceeded
```

**原因：** 验证阶段模型预测框过多，NMS 筛选超时。

**解决：** 不影响训练本身，权重正常保存。可选加参数缓解：
```python
model.train(..., conf=0.25, iou=0.7, max_det=300)
```

### 问题 4：找不到 best.pt 文件

**现象：** `runs/detect/train/weights/` 目录为空。

**原因：** 多次训练产生了 `train/` `train2/` `train3/` `train4/` 多个文件夹，best.pt 保存在最新的 `train4/` 里。

**解决：**
```bash
ls runs/detect/train4/weights/
# → best.pt  last.pt
```

---

## 训练结果

| 指标 | 数值 |
|---|---|
| mAP50 | 0.995 |
| mAP50-95 | 0.986 |
| Best F1 | 0.91 at conf=0.732 |

训练结果保存位置：
```
runs/detect/train4/
├── weights/
│   ├── best.pt   ← 用这个做推理
│   └── last.pt
├── results.png         # 训练曲线
├── confusion_matrix.png
├── F1_curve.png
└── PR_curve.png
```

---

## 推理测试

### 问题 5：推理结果 no detections

**现象：**
```
image 1/1 test_pic.jpg: 640x640 (no detections)
```

**原因：** `conf=0.732` 阈值对该图片过高，置信度不足的框被全部过滤。

**解决：** 将 conf 调低：
```python
model = YOLO("runs/detect/train4/weights/best.pt")
model.predict(source="test_pic.jpg", conf=0.25, save=True, show=True)
```

### 问题 6：Tiger 被误标为 Hyena

**原因：** Domain shift（域偏移）。训练集全为野外监控风格（暗淡、复杂背景），测试图片为光线清晰的摄影风格，分布差异导致模型不确定。

**根本原因：** 数据集仅约 80 张图片，平均每类约 10 张，过拟合严重，泛化能力不足。

**解决方向：**
- 在 Roboflow Universe 补充不同风格的同类数据集
- 将每类图片扩充至 200~500 张
- 用 `best.pt` 进行 fine-tune（若类别不变）

---

## 后续计划

- [ ] 在 Roboflow Universe 找更多野生动物数据集合并
- [ ] 统一 class ID，合并数据集
- [ ] 新建 `YoloV8_wildlife_v2/` 项目文件夹
- [ ] 重新训练，epochs 考虑提升至 100
- [ ] 测试不同光线场景下的推理表现

---

## 注意事项

- **新增类别时**不能直接 fine-tune，需从官方预训练权重 `yolov8n.pt` 重新开始
- **合并数据集**时必须统一 class ID，否则标注会乱
- **推理置信度**建议从 `0.25` 开始，根据 F1 curve 找最优值
- M3 18GB 内存建议 `batch=16` 或 `batch=32`
