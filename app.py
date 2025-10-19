
import streamlit as st
from database import init_db, insert_prediction
import tensorflow as tf
import cv2
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

init_db()

st.title("Reconocimiento de Personas en Tiempo Real")

menu = ["En Vivo", "Administración", "Analítica"]
choice = st.sidebar.selectbox("Menú", menu)

# Cargar modelo
model = tf.keras.models.load_model("modelo_teachable.h5")

labels = ["Persona1", "Persona2"]  # cambiar según tu modelo

# -------------------- SECCIÓN EN VIVO --------------------
if choice == "En Vivo":
    st.subheader("Cámara en tiempo real")
    run = st.checkbox("Iniciar cámara")

    if run:
        cap = cv2.VideoCapture(0)
        while run:
            ret, frame = cap.read()
            if not ret:
                st.warning("No se pudo capturar la cámara")
                break

            # Convertir y redimensionar
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img, (224,224)) / 255.0
            img_input = img_resized.reshape(1,224,224,3)

            pred = model.predict(img_input)
            conf = pred.max()
            label = labels[pred.argmax()]

            # Mostrar
            st.image(img)
            st.write(f"Predicción: {label} | Confianza: {conf:.2f}")

            # Registrar en DB
            insert_prediction(datetime.now(), "cámara", label, float(conf))
            
        cap.release()
