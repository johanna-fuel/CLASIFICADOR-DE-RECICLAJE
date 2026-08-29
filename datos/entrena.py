# ==================================================
# PROYECTO 4: CLASIFICADOR DE RECICLAJE INTELIGENTE
# Script de Entrenamiento con Transfer Learning
# ==================================================

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# ---------------------- CONFIGURACIÓN ----------------------
ANCHO, ALTO = 224, 224
TAMAÑO_LOTE = 32
EPOCAS = 15
RUTA_DATOS_ENTRENAMIENTO = "datos/entrenamiento"
RUTA_DATOS_VALIDACION = "datos/validacion"
RUTA_GUARDADO = "modelo/clasificador_reciclaje.h5"
ETIQUETAS = ["Orgánico", "Reciclable", "No reciclable"]

# ---------------------- PREPARAR DATOS ----------------------
# Aumentación de imágenes para mejorar generalización
generador_entrenamiento = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1
)

generador_validacion = ImageDataGenerator(rescale=1./255)

# Cargar imágenes desde carpetas
datos_entrenamiento = generador_entrenamiento.flow_from_directory(
    RUTA_DATOS_ENTRENAMIENTO,
    target_size=(ANCHO, ALTO),
    batch_size=TAMAÑO_LOTE,
    class_mode="categorical",
    shuffle=True
)

datos_validacion = generador_validacion.flow_from_directory(
    RUTA_DATOS_VALIDACION,
    target_size=(ANCHO, ALTO),
    batch_size=TAMAÑO_LOTE,
    class_mode="categorical",
    shuffle=False
)

print("\n✅ Clases detectadas:", datos_entrenamiento.class_indices)

# ---------------------- CONSTRUIR MODELO ----------------------
# Transfer Learning: MobileNetV2 sin capas finales
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(ANCHO, ALTO, 3)
)
base_model.trainable = False  # Congelar pesos = Extracción de Características

# Añadir capas personalizadas
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
x = Dense(128, activation="relu")(x)
salida = Dense(3, activation="softmax")(x)

modelo = Model(inputs=base_model.input, outputs=salida)

# Compilar
modelo.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\n✅ Modelo construido. Iniciando entrenamiento...")

# ---------------------- ENTRENAR ----------------------
historial = modelo.fit(
    datos_entrenamiento,
    validation_data=datos_validacion,
    epochs=EPOCAS
)

# ---------------------- GUARDAR MODELO ----------------------
os.makedirs("modelo", exist_ok=True)
modelo.save(RUTA_GUARDADO)
print(f"\n✅ Modelo guardado en: {RUTA_GUARDADO}")

# ---------------------- GRÁFICAS DE RENDIMIENTO ----------------------
plt.figure(figsize=(12, 4))

# Precisión
plt.subplot(1, 2, 1)
plt.plot(historial.history["accuracy"], label="Entrenamiento")
plt.plot(historial.history["val_accuracy"], label="Validación")
plt.title("Precisión durante el entrenamiento")
plt.xlabel("Época")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True, alpha=0.3)

# Pérdida
plt.subplot(1, 2, 2)
plt.plot(historial.history["loss"], label="Entrenamiento")
plt.plot(historial.history["val_loss"], label="Validación")
plt.title("Pérdida durante el entrenamiento")
plt.xlabel("Época")
plt.ylabel("Pérdida")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("modelo/graficas_entrenamiento.png")
print("✅ Gráficas guardadas en: modelo/graficas_entrenamiento.png")

# ---------------------- MATRIZ DE CONFUSIÓN ----------------------
datos_validacion.reset()
predicciones = modelo.predict(datos_validacion, verbose=1)
etiquetas_predichas = np.argmax(predicciones, axis=1)
etiquetas_reales = datos_validacion.classes

matriz_conf = confusion_matrix(etiquetas_reales, etiquetas_predichas)

plt.figure(figsize=(6, 5))
sns.heatmap(matriz_conf, annot=True, fmt="d", cmap="Blues",
            xticklabels=ETIQUETAS, yticklabels=ETIQUETAS)
plt.title("Matriz de Confusión")
plt.ylabel("Clase Real")
plt.xlabel("Clase Predicha")
plt.tight_layout()
plt.savefig("modelo/matriz_confusion.png")
print("✅ Matriz de confusión guardada en: modelo/matriz_confusion.png")

# Reporte de clasificación
reporte = classification_report(etiquetas_reales, etiquetas_predichas,
                                 target_names=ETIQUETAS)
print("\n" + "="*50)
print("📊 REPORTE DE RENDIMIENTO:")
print("="*50)
print(reporte)

# Precisión final
acc_final = historial.history["val_accuracy"][-1]
print(f"\n🎯 Accuracy de validación final: {acc_final:.2%}")
if acc_final >= 0.75:
    print("✅ ¡Se alcanzó la meta de precisión (≥75%)!")
else:
    print("⚠️  No se alcanzó la meta. Se recomienda añadir más imágenes o ajustar el modelo.")
    