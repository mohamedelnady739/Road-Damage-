# Road Damage Detection using YOLO11

A Computer Vision project that detects road damage using YOLO11 models.

The system detects three types of road damage:

- Pothole
- Crack
- Manhole

## 1. Models and Results

Four YOLO11 models were trained and compared using the same validation set.

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| YOLO11n | 0.596 | 0.479 | 0.497 | 0.220 |
| YOLO11s | 0.585 | 0.507 | 0.543 | 0.238 |
| YOLO11m | 0.536 | 0.574 | 0.533 | 0.228 |
| YOLO11s Tuned | 0.566 | 0.591 | **0.559** | 0.232 |

**Best mAP50:** YOLO11s Tuned — 0.559

The tuned model used a lower learning rate (`lr0=0.0005`) instead of the original `0.001`.

*Note: All reported metrics are validation results, not test results.*

## 2. Streamlit Application

The application provides an interactive interface for road damage detection.

Main features:

- Select between four trained YOLO11 models.
- Upload an image or video.
- Adjust the confidence threshold.
- Display original and detected images.
- Show detected classes and confidence scores.
- Count potholes, cracks, and manholes.
- Display a detection summary.
- Process videos and download the annotated result.

## 3. How the System Works

1. The user selects a YOLO11 model.
2. The user uploads an image or video.
3. The selected model performs object detection.
4. The application displays the detection results.
5. The system counts the detected road damage classes.

## 4. Problems and Solutions

During development, I faced and solved several problems:

**Model File Paths**
- Problem: `FileNotFoundError` when loading model weights.
- Solution: Used absolute paths based on the application directory with `os.path.join()`.

**Missing Dependencies**
- Problem: `ModuleNotFoundError` for the Ultralytics library.
- Solution: Installed the required package.

**Multiple Model Selection**
- Problem: Supporting different trained models in one application.
- Solution: Implemented a model selection menu to load the selected model.

**Undefined Variables**
- Problem: `NameError` involving `MODEL_INFO` and `info`.
- Solution: Defined the missing variables and connected them correctly to the selected model.

## 5. Technologies Used

- Python
- YOLO11
- Ultralytics
- PyTorch
- OpenCV
- Streamlit
- Pandas
- NumPy

- GitHub: https://github.com/mohamedelnady739
- LinkedIn: https://linkedin.com/in/mohamed-elnady-a75434322
