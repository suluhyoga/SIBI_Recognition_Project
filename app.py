import cv2
import numpy as np
import pickle
import base64
import mediapipe as mp
import tensorflow as tf
from io import BytesIO
from PIL import Image, ImageOps
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ==============================================================================
# LOAD MODEL TFLITE & ARTEFAK
# ==============================================================================
interpreter = tf.lite.Interpreter(model_path="sibi_model.tflite")
interpreter.allocate_tensors()
input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

with open("scaler_sibi.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("encoder_sibi.pkl", "rb") as f:
    le = pickle.load(f)

# ==============================================================================
# MEDIAPIPE
# ==============================================================================
mp_hands          = mp.solutions.hands
mp_drawing        = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands_rt = mp_hands.Hands(
    static_image_mode=False, max_num_hands=1,
    min_detection_confidence=0.5, min_tracking_confidence=0.5,
)
hands_static = mp_hands.Hands(
    static_image_mode=True, max_num_hands=1,
    min_detection_confidence=0.4,
)

# ==============================================================================
# PREPROCESSING
# ==============================================================================
def adjust_gamma(img, gamma=2.0):
    table = np.array([((i/255.0)**(1.0/gamma))*255 for i in range(256)]).astype("uint8")
    return cv2.LUT(img, table)

def sharpen_image(img):
    return cv2.filter2D(img, -1, np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]]))

def apply_clahe(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8,8)).apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

# ==============================================================================
# PREDIKSI PAKAI TFLITE
# ==============================================================================
def predict_tflite(lm):
    inp = scaler.transform([lm]).astype("float32")
    interpreter.set_tensor(input_details[0]['index'], inp)
    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]['index'])[0]

# ==============================================================================
# HELPER
# ==============================================================================
def predict_from_landmarks(hand_landmarks):
    lm = []
    for p in hand_landmarks.landmark:
        lm.extend([p.x, p.y, p.z])
    probs = predict_tflite(lm)
    idx   = int(np.argmax(probs))
    label = le.inverse_transform([idx])[0]
    conf  = float(probs[idx]) * 100
    top3  = [(le.inverse_transform([i])[0], float(probs[i])*100)
             for i in np.argsort(probs)[::-1][:3]]
    return label, conf, top3

def draw_landmarks(img_rgb, results):
    annotated = img_rgb.copy()
    for hand_lm in results.multi_hand_landmarks:
        mp_drawing.draw_landmarks(
            annotated, hand_lm, mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style(),
        )
    return annotated

def encode_frame(img_rgb):
    buf = BytesIO()
    Image.fromarray(img_rgb).save(buf, format="JPEG", quality=75)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

# ==============================================================================
# PROSES REALTIME (webcam)
# ==============================================================================
def process_realtime(img_rgb):
    results = hands_rt.process(img_rgb)
    if not results.multi_hand_landmarks:
        return img_rgb, None, 0.0, []
    annotated = draw_landmarks(img_rgb, results)
    label, conf, top3 = predict_from_landmarks(results.multi_hand_landmarks[0])
    return annotated, label, conf, top3

# ==============================================================================
# PROSES UPLOAD FOTO — coba original + flip + UGD
# ==============================================================================
def process_upload(img_rgb):
    h, w = img_rgb.shape[:2]
    if max(h, w) > 640:
        scale = 640 / max(h, w)
        img_rgb = cv2.resize(img_rgb, (int(w*scale), int(h*scale)))

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    orientations = [
        img_rgb,
        cv2.cvtColor(cv2.flip(img_bgr, 1), cv2.COLOR_BGR2RGB),
    ]

    best_result = None
    best_conf   = 0.0

    for ori in orientations:
        ori_bgr  = cv2.cvtColor(ori, cv2.COLOR_RGB2BGR)
        variants = [
            ("Langsung",   ori),
            ("Gamma",      adjust_gamma(ori, 2.0)),
            ("Sharpening", sharpen_image(ori)),
            ("CLAHE",      cv2.cvtColor(apply_clahe(ori_bgr), cv2.COLOR_BGR2RGB)),
        ]
        for vname, variant in variants:
            results = hands_static.process(variant)
            if results.multi_hand_landmarks:
                label, conf, top3 = predict_from_landmarks(results.multi_hand_landmarks[0])
                if conf > best_conf:
                    best_conf   = conf
                    annotated   = draw_landmarks(variant, results)
                    best_result = (annotated, label, conf, top3)

    if best_result:
        return best_result
    return img_rgb, None, 0.0, []

# ==============================================================================
# FASTAPI
# ==============================================================================
app = FastAPI()

class FrameData(BaseModel):
    image: str

@app.post("/predict")
async def predict(data: FrameData):
    try:
        b64 = data.image
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        img_rgb = np.array(Image.open(BytesIO(base64.b64decode(b64))).convert("RGB"))
        annotated, label, conf, top3 = process_realtime(img_rgb)
        return {
            "label": label or "?",
            "conf":  round(conf, 1),
            "top3":  [{"label": l, "conf": round(c, 1)} for l, c in top3],
            "frame": encode_frame(annotated),
        }
    except Exception as e:
        return {"label": "Err", "conf": 0.0, "top3": [], "frame": "", "error": str(e)}

@app.post("/predict-upload")
async def predict_upload(data: FrameData):
    try:
        b64 = data.image
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        pil_img = Image.open(BytesIO(base64.b64decode(b64)))
        pil_img = ImageOps.exif_transpose(pil_img)
        img_rgb = np.array(pil_img.convert("RGB"))
        annotated, label, conf, top3 = process_upload(img_rgb)
        return {
            "label": label or "?",
            "conf":  round(conf, 1),
            "top3":  [{"label": l, "conf": round(c, 1)} for l, c in top3],
            "frame": encode_frame(annotated),
        }
    except Exception as e:
        return {"label": "Err", "conf": 0.0, "top3": [], "frame": "", "error": str(e)}

app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)