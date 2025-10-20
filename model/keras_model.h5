
import streamlit as st
import os
import numpy as np
import tensorflow as tf
import random

@st.cache_data
def cargar_modelo():
    model_path = "model/keras_model.h5"
    labels_path = "model/labels.txt"

    # cargar labels (si existen)
    if os.path.exists(labels_path):
        with open(labels_path, "r", encoding="utf-8") as f:
            labels = [line.strip() for line in f.readlines() if line.strip()]
        if not labels:
            labels = ["Persona_A", "Persona_B"]
    else:
        labels = ["Persona_A", "Persona_B"]

    # si existe el modelo, cargarlo
    if os.path.exists(model_path):
        try:
            model = tf.keras.models.load_model(model_path, compile=False)
            st.info("Modelo cargado desde model/keras_model.h5")
            return model, labels
        except Exception as e:
            st.error(f"No se pudo cargar model/keras_model.h5: {e}")
            # caemos al modelo dummy abajo

    # Modelo dummy: objeto con método predict que devuelve probabilidades
    class DummyModel:
        def __init__(self, n_classes):
            self.n = n_classes
        def predict(self, x):
            # devuelve un array de shape (batch, n) con probabilidades
            batch = x.shape[0] if hasattr(x, "shape") else 1
            # Probabilidades uniformes (o aleatorias)
            probs = np.random.rand(batch, self.n).astype(np.float32)
            probs = probs / probs.sum(axis=1, keepdims=True)
            return probs

    st.warning("Usando modelo DUMMY porque no se encontró model/keras_model.h5")
    dummy = DummyModel(len(labels))
    return dummy, labels
