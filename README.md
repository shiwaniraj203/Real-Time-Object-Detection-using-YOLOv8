# Real-Time Object Detection using YOLOv8

A beginner-friendly real-time object detection project using YOLOv8, OpenCV, and PyTorch.
Detects objects from a live webcam feed with bounding boxes, confidence scores, FPS counter, and object count.

---

## 📸 Demo

### Detection 1 — Person, Bottle, Cell Phone
![Demo 1](image1.png)

### Detection 2 — Person, Toothbrush
![Demo 2](image2.png)

---

## 🚀 Features

- ✅ Real-time webcam object detection
- ✅ Bounding boxes with confidence scores
- ✅ Live FPS counter
- ✅ Object count per frame
- ✅ Detected class names displayed on screen

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| YOLOv8 (Ultralytics) | Object detection model |
| OpenCV | Webcam capture & drawing |
| PyTorch | Deep learning backend |

---

## 📁 Project Structure
```
yolo_detection/
├── detect.py          ← Main detection script
├── requirements.txt   ← Python dependencies
├── yolov8n.pt         ← Pretrained YOLOv8 model (auto-downloaded)
├── image1.png         ← Demo screenshot 1
├── image2.png         ← Demo screenshot 2
└── README.md          ← Project documentation
```

---

## ⚙️ Installation & Run

### 1. Clone the repository
```bash
git clone https://github.com/shiwaniraj203/Real-Time-Object-Detection-using-YOLOv8.git
cd Real-Time-Object-Detection-using-YOLOv8
```

### 2. Install dependencies
```bash
pip install ultralytics opencv-python torch torchvision
```

### 3. Run the project
```bash
python detect.py
```

> 💡 `yolov8n.pt` downloads automatically on first run. Internet required only once.  
> Press **Q** to quit the webcam window.

---

## 🧠 How YOLO Works

**YOLO = "You Only Look Once"**  
It scans the entire image in one pass and predicts bounding boxes, class labels, and confidence scores simultaneously — making it extremely fast for real-time use.

---

## 🎯 Detectable Objects

Trained on the **COCO dataset** — detects 80 object classes including:  
`person · bottle · cell phone · toothbrush · laptop · chair · car · dog · cat · cup` and more.

---

## 👩‍💻 Author

**Shiwani Raj**  
MCA Student | AI/ML Beginner  
GitHub: [@shiwaniraj203](https://github.com/shiwaniraj203)
```

---

## 📄 `.gitignore`
```
# Python
__pycache__/
*.py[cod]
*.pyo
.env

# Virtual environment
.venv/
venv/
env/

# VS Code
.vscode/

# Model weights (large file - optional to ignore)
# yolov8n.pt