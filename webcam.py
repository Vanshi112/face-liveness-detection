import cv2
import numpy as np
import torch
from collections import deque
from PIL import Image
from torchvision import transforms

from liveliness_classification import LivenessNet
from face_detection import detect_face
from rppg import extract_rppg

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


model = LivenessNet(pretrained=False).to(device)
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


infer_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

frame_buffer = deque(maxlen=180)
spoof_prob_buffer = deque(maxlen=30)


def draw_signal(signal, width=300, height=200):
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    if signal is None or len(signal) < 2:
        return canvas

    sig = np.array(signal, dtype=np.float32)
    sig = (sig - sig.min()) / (sig.max() - sig.min() + 1e-6)
    sig = (sig * (height - 20)).astype(np.int32)

    step = width / max(len(sig), 1)

    for i in range(1, len(sig)):
        x1 = int((i - 1) * step)
        x2 = int(i * step)
        y1 = height - sig[i - 1]
        y2 = height - sig[i]
        cv2.line(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)

    return canvas


def detect_spoof_texture(face):
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    variance = float(lap.var())

    if variance > 260:
        return "SCREEN/PRINT", variance
    return "NATURAL", variance


def estimate_depth(face):
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    depth = cv2.GaussianBlur(gray, (5, 5), 0)
    depth = cv2.equalizeHist(depth)

    h, w = depth.shape
    nose = depth[h//2-10:h//2+10, w//2-10:w//2+10]
    cheek = depth[h//2-10:h//2+10, w//4:w//4+20]

    diff = abs(float(np.mean(nose) - np.mean(cheek)))
    var = float(np.var(depth))

    if var < 35 and diff < 8:
        label = "FLAT"
    else:
        label = "3D"

    return label, cv2.applyColorMap(depth, cv2.COLORMAP_JET)


def get_pulse(face):
    h, w, _ = face.shape
    roi = face[int(h*0.4):int(h*0.7), int(w*0.3):int(w*0.7)]

    frame_buffer.append(roi)

    if len(frame_buffer) < 45:
        return "COLLECTING", None

    signal = extract_rppg(list(frame_buffer))

    freq = np.fft.rfftfreq(len(signal), d=1/30)
    fft = np.abs(np.fft.rfft(signal))

    valid = (freq >= 0.75) & (freq <= 3.0)
    if not np.any(valid):
        return "INVALID", None

    bpm = float(freq[valid][np.argmax(fft[valid])] * 60)

    if 45 <= bpm <= 180:
        return "REAL", bpm

    return "WEAK", bpm

def final_decision(spoof_prob, texture, depth, pulse):

    real_prob = 1 - spoof_prob
    score = 0
    score += real_prob * 0.7
    if spoof_prob > 0.8:
        score -= 0.25

    # Depth
    if depth == "3D":
        score += 0.2

    # Pulse
    if pulse == "REAL":
        score += 0.2
    elif pulse == "COLLECTING":
        score += 0.1   # don’t penalize


    if texture == "NATURAL":
        score += 0.1


    if score >= 0.55:
        return "LIVE", (0, 255, 0), score
    else:
        return "SPOOF", (0, 0, 255), 1 - score

while True:
    ret, frame = cap.read()
    if not ret:
        break

    face = detect_face(frame)
    dashboard = np.zeros((450, 900, 3), dtype=np.uint8)

    if face is not None:

        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        inp = infer_transform(Image.fromarray(face_rgb)).unsqueeze(0).to(device)

        with torch.no_grad():
            pred, _ = model(inp)

        prob = float(torch.sigmoid(pred).item())


        real_prob = prob
        spoof_prob = 1 - prob

        spoof_prob_buffer.append(prob)   # store REAL prob
        real_prob = float(np.mean(spoof_prob_buffer))
        spoof_prob = 1 - real_prob

     
        texture, var = detect_spoof_texture(face)
        depth, depth_img = estimate_depth(face)
        pulse, bpm = get_pulse(face)

        label, color, conf = final_decision(spoof_prob, texture, depth, pulse)

        dashboard[20:244, 20:244] = cv2.resize(face, (224,224))
        dashboard[20:244, 300:524] = depth_img

        cv2.putText(dashboard, f"Score: {1-spoof_prob:.2f}", (20, 280),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

        cv2.putText(dashboard, f"Texture: {texture}", (20, 320),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
        cv2.putText(dashboard, f"Pulse: {pulse}", (20, 380),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        cv2.putText(dashboard, f"{label} ({conf:.2f})", (600, 300),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)

    else:
        cv2.putText(dashboard, "No face detected", (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)

    cv2.imshow("Liveness Detection", dashboard)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()