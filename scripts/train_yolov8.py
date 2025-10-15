from ultralytics import YOLO

# Replace with your dataset paths
DATASET_PATH = '../data/'
MODEL_SAVE_PATH = '../models/yolov8n_plate.pt'

# Train YOLOv8 on custom dataset
model = YOLO('yolov8n.pt')  # Use nano model for speed; change as needed
model.train(data=DATASET_PATH + 'data.yaml', epochs=60, imgsz=640)
model.save(MODEL_SAVE_PATH)

print('Training complete. Model saved to', MODEL_SAVE_PATH)