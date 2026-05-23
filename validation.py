from ultralytics import YOLO

model = YOLO("runs/detect/train4/weights/best.pt")  # Load the best model from training

metrics = model.val(data = "data.yaml")  # Validate the model on the validation dataset