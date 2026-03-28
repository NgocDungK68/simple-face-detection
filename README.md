# Multi-Person Face Recognition (Python + PyTorch)

This project detects and recognizes faces in real-time using your webcam.  
It can identify multiple people, like members of a family.

---

## Features
- Detect faces using **MTCNN**
- Recognize faces using **InceptionResnetV1 (FaceNet)**
- Supports **multiple known people**
- Real-time webcam display with bounding boxes and names
- Unknown faces are labeled as "Unknown"

---

## Folder Structure
```
project/
├── face_detection.py # main code
├── faces/ # your dataset (ignored in GitHub)
│ ├── Person1/
│ │ ├── 1.jpg
│ │ ├── 2.jpg
│ ├── Person2/
│ ├── 1.jpg
├── requirements.txt # Python dependencies
```


> ⚠️ `faces/` folder is ignored in GitHub for privacy.

---

## Install & Run

1. Clone the repo:
```bash
git clone <your-repo-url>
cd <repo-folder>
```

2. Create virtual environment (optional but recommended):
```bash
python -m venv venv
source venv/bin/activate    # Linux/Mac
venv\Scripts\activate       # Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```
Or, if you prefer, install packages individually:
```bash
pip install torch torchvision facenet-pytorch opencv-python numpy pillow
```

4. Prepare your dataset:
- Create folder faces/ in project root
- Add subfolders for each person, with 5–10 face images each
```
faces/
    Dung/
    Minh/
    Tuan/
```

5. Run the app:
```bash
python face_detection.py
```

6. Press q or ESC to exit webcam.

## Requirements
- Python 3.8+
- torch
- torchvision
- facenet-pytorch
- opencv-python
- pillow
- numpy

## Tips
- Use clear images of faces from multiple angles
- Use proper lighting
- Adjust SIMILARITY_THRESHOLD in main.py if recognition is too strict
