# YoloV8 Wildlife Detection

Personal project for detecting 8 wildlife species using YOLOv8.

## Classes
Bear, Cheetah, Elephant, Hyena, Lion, Rhinosauras, Tiger, Wild_Boar

## Dataset
- Source: [Roboflow - Wildlife Detection v3](https://universe.roboflow.com/psm-g8de2/wildlife-detection-xd6ml/dataset/3)
- ~80 images, 8 classes
- Format: YOLOv8

## Results
| Metric | Score |
|---|---|
| mAP50 | 0.995 |
| mAP50-95 | 0.986 |
| Best F1 | 0.91 @ conf=0.732 |

## Training
```python
model = YOLO("yolov8n.pt")
model.train(data="dataset/data.yaml", epochs=50, imgsz=640, batch=-1)
```

## Inference
```python
model = YOLO("runs/detect/train4/weights/best.pt")
model.predict(source="image.jpg", conf=0.25, save=True, show=True)
```

## Environment
- MacBook M3 18GB
- Conda env: `yolo`
- Backend: MPS

## Notes
- Model performs well on val set but weaker on real-world photos (domain shift)
- Dataset is small (~10 imgs/class), next step is to expand with more diverse data
- See `wildlife_yolov8_log.md` for detailed problem solving notes
