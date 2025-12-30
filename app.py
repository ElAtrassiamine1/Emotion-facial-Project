import streamlit as st
import numpy as np
import cv2
from PIL import Image
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Emotion FER2013", layout="centered")
st.title("Reconnaissance d’émotions faciales (FER2013)")

@st.cache_resource
def get_model():
    return load_model("emotion_model_fer2013.h5")

model = get_model()

with open("class_names.txt", "r") as f:
    class_names = [line.strip() for line in f if line.strip()]
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ✅ Ajout de "webp"
uploaded = st.file_uploader(
    "Upload une image (jpg/png/webp)",
    type=["jpg", "jpeg", "png", "webp"]
)

use_face = st.checkbox("Détection visage (recommandé)", value=True)

if uploaded is not None:
    # ✅ Pillow lit webp + conversion en RGB (standard)
    img_pil = Image.open(uploaded).convert("RGB")
    img_rgb = np.array(img_pil)
    st.image(img_pil, caption="Image uploadée", use_container_width=True)

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Par défaut: fallback = image entière
    face_for_model = cv2.resize(gray, (48, 48))

    if use_face:
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        if len(faces) == 0:
            st.info("Aucun visage détecté → prédiction sans détection (fallback).")
        else:
            x, y, w, h = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
            face_crop = gray[y:y+h, x:x+w]
            face_for_model = cv2.resize(face_crop, (48, 48))

            img_show = img_rgb.copy()
            cv2.rectangle(img_show, (x, y), (x+w, y+h), (0,255,0), 2)
            st.image(img_show, caption="Visage détecté", use_container_width=True)

    # Prédiction
    x_input = face_for_model.astype("float32") / 255.0
    x_input = x_input.reshape(1, 48, 48, 1)

    proba = model.predict(x_input, verbose=0)[0]
    idx = int(np.argmax(proba))

    st.subheader("Résultat")
    st.write(f"**Émotion : {class_names[idx]}**")
    st.write(f"**Confiance : {float(np.max(proba)):.2f}**")

    st.subheader("Probabilités")
    st.bar_chart({class_names[i]: float(proba[i]) for i in range(len(class_names))})

    st.subheader("Entrée modèle (48×48)")
    st.image(face_for_model, clamp=True, channels="GRAY")
