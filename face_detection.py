import os
import warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import cv2
import numpy as np
import torch
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1

# ===== CONFIG =====
DETECT_EVERY = 3
DOWNSCALE_MAX_W = 640
BOX_COLOR = (0, 255, 0)
BOX_THICKNESS = 2
MIN_FACE = 20
SIMILARITY_THRESHOLD = 0.5   # cosine similarity

FACES_DIR = "faces"  # thư mục chứa dataset

# ===== DEVICE =====
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# ===== MODELS =====
mtcnn = MTCNN(
    keep_all=True,
    device=device,
    min_face_size=MIN_FACE,
    post_process=False
)

resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# ===== HELPER =====
def get_embedding(face_img):
    face_img = cv2.resize(face_img, (160, 160))
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_img = torch.tensor(face_img).permute(2, 0, 1).float() / 255.0
    face_img = face_img.unsqueeze(0).to(device)

    with torch.no_grad():
        emb = resnet(face_img)

    emb = emb.cpu().numpy()[0]

    # 🔥 normalize (rất quan trọng)
    return emb / np.linalg.norm(emb)


def recognize(face_img, known_faces):
    emb = get_embedding(face_img)

    best_score = -1
    identity = "Unknown"

    for name, db_emb in known_faces.items():
        score = np.dot(emb, db_emb)  # cosine similarity

        if score > best_score:
            best_score = score
            identity = name

    if best_score > SIMILARITY_THRESHOLD:
        return identity
    return "Unknown"


def clamp_box_xyxy(x1, y1, x2, y2, W, H):
    x1 = max(0, int(x1)); y1 = max(0, int(y1))
    x2 = min(W - 1, int(x2)); y2 = min(H - 1, int(y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


# ===== LOAD DATASET =====
def load_known_faces(base_path=FACES_DIR):
    known_faces = {}

    if not os.path.exists(base_path):
        print(f"Không tìm thấy thư mục {base_path}")
        return known_faces

    for person_name in os.listdir(base_path):
        person_path = os.path.join(base_path, person_name)

        if not os.path.isdir(person_path):
            continue

        embeddings = []

        for file in os.listdir(person_path):
            img_path = os.path.join(person_path, file)

            img = cv2.imread(img_path)
            if img is None:
                continue

            try:
                emb = get_embedding(img)
                embeddings.append(emb)
            except:
                continue

        if len(embeddings) > 0:
            avg_embedding = np.mean(embeddings, axis=0)
            known_faces[person_name] = avg_embedding
            print(f"Loaded {person_name}: {len(embeddings)} images")

    return known_faces


known_faces = load_known_faces()

if len(known_faces) == 0:
    print("Không có dữ liệu khuôn mặt!")
    exit()

# ===== WEBCAM =====
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Không mở được webcam")
    exit()

last_boxes = []
frame_id = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    H, W = frame.shape[:2]

    # ===== DETECT =====
    if frame_id % DETECT_EVERY == 0:
        scale = 1.0

        if W > DOWNSCALE_MAX_W:
            scale = DOWNSCALE_MAX_W / float(W)
            frame_small = cv2.resize(frame, (int(W * scale), int(H * scale)))
        else:
            frame_small = frame

        rgb_small = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_small)

        boxes, _ = mtcnn.detect(pil_img)

        new_boxes = []
        if boxes is not None:
            inv_scale = 1.0 / scale

            for box in boxes:
                x1, y1, x2, y2 = box
                x1 *= inv_scale; y1 *= inv_scale
                x2 *= inv_scale; y2 *= inv_scale

                clamped = clamp_box_xyxy(x1, y1, x2, y2, W, H)
                if clamped:
                    new_boxes.append(clamped)

        last_boxes = new_boxes

    # ===== RECOGNIZE + DRAW =====
    for (x1, y1, x2, y2) in last_boxes:
        face = frame[y1:y2, x1:x2]

        if face.size == 0:
            continue

        name = recognize(face, known_faces)

        cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, BOX_THICKNESS)
        cv2.putText(frame, name, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, BOX_COLOR, 2)

    cv2.imshow("Face Recognition (Multi-user)", frame)

    frame_id += 1
    if cv2.waitKey(1) & 0xFF in [27, ord('q')]:
        break

cap.release()
cv2.destroyAllWindows()