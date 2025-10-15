# Indian Vehicle Number Plate Detection

This project detects Indian vehicle number plates using YOLOv8, extracts the numbers, and exports them to an Excel sheet. It includes a GUI for easy interaction.

## Structure
- `data/`: Images and annotations for training/testing
- `models/`: YOLOv8 weights
- `scripts/`: Training and detection scripts
- `gui/`: GUI application

## Setup
Install dependencies:
```
pip install -r requirements.txt
```

## Usage
- Train YOLOv8 on your dataset
- Use the GUI to upload images, detect plates, and export results to Excel
