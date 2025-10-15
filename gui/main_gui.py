import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
from ultralytics import YOLO
import pytesseract
import pandas as pd
import os

MODEL_PATH = '../models/yolov8n_plate.pt'
EXCEL_PATH = '../data/detected_plates.xlsx'

class PlateDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title('Indian Number Plate Detector')
        self.model = YOLO(MODEL_PATH)
        self.results_list = []
        self.create_widgets()

    def create_widgets(self):
        self.upload_btn = tk.Button(self.root, text='Upload Image', command=self.upload_image)
        self.upload_btn.pack(pady=10)
        self.export_btn = tk.Button(self.root, text='Export to Excel', command=self.export_excel)
        self.export_btn.pack(pady=10)
        self.status_label = tk.Label(self.root, text='')
        self.status_label.pack(pady=10)

    def upload_image(self):
        file_path = filedialog.askopenfilename(filetypes=[('Image Files', '*.jpg *.png *.jpeg')])
        if not file_path:
            return
        img = cv2.imread(file_path)
        results = self.model(img)
        found = False
        for box in results[0].boxes.xyxy:
            x1, y1, x2, y2 = map(int, box)
            plate_img = img[y1:y2, x1:x2]
            text = pytesseract.image_to_string(plate_img, config='--psm 7')
            self.results_list.append({'Image': os.path.basename(file_path), 'Plate': text.strip()})
            found = True
        if found:
            self.status_label.config(text='Plate detected and added.')
        else:
            self.status_label.config(text='No plate detected.')

    def export_excel(self):
        if not self.results_list:
            messagebox.showinfo('Info', 'No results to export.')
            return
        pd.DataFrame(self.results_list).to_excel(EXCEL_PATH, index=False)
        messagebox.showinfo('Success', f'Results exported to {EXCEL_PATH}')

if __name__ == '__main__':
    root = tk.Tk()
    app = PlateDetectorGUI(root)
    root.mainloop()
