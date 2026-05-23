from ultralytics import YOLO

model = YOLO("runs/detect/train4/weights/best.pt")  # Load the best model from training

print("Model loaded successfully. Starting prediction...")

model.predict(source="tiger_test_pic_2.jpg", conf = 0.05, save= True, show = True )  # Predict on test images and save results