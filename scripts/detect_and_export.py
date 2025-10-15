import cv2
import pytesseract
from ultralytics import YOLO
import pandas as pd
import os

MODEL_PATH = '../models/yolov8n_plate.pt'
IMAGE_DIR = '../data/test_images/'
EXCEL_PATH = '../data/detected_plates.xlsx'

model = YOLO(MODEL_PATH)
results_list = []

for img_name in os.listdir(IMAGE_DIR):
    img_path = os.path.join(IMAGE_DIR, img_name)
    img = cv2.imread(img_path)
    results = model(img)
    for box in results[0].boxes.xyxy:
        x1, y1, x2, y2 = map(int, box)
        plate_img = img[y1:y2, x1:x2]
        text = pytesseract.image_to_string(plate_img, config='--psm 7')
        results_list.append({'Image': img_name, 'Plate': text.strip()})

# Export to Excel
pd.DataFrame(results_list).to_excel(EXCEL_PATH, index=False)
print('Detection and export complete. Results saved to', EXCEL_PATH)
