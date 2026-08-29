# ==================================================
# PROYECTO 4: CLASIFICADOR DE RECICLAJE INTELIGENTE
# Aplicación en Tiempo Real con Cámara
# ==================================================

import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ---------------------- CONFIGURACIÓN ----------------------
RUTA_MODELO = "modelo/clasificador_reciclaje.h5"
ANCHO, ALTO = 224, 224
ETIQUETAS = ["Orgánico", "Reciclable", "No reciclable"]
COLORES = {
    "Orgánico": (0, 255, 0),       # Verde
    "Reciclable": (255, 0, 0),     # Azul
    "No reciclable": (0, 0, 255)   # Rojo
}
MENSAJES_EDUCATIVOS = {
    0: "✅ Composta o devolver a la naturaleza",
    1: "🔄 Limpiar y depositar en contenedor de reciclaje",
    2: "⚠️ Llevar a disposición final o punto especial"
}

# ---------------------- CARGAR MODELO ----------------------
print("🔄 Cargando modelo...")
modelo = load_model(RUTA_MODELO)
print("✅ Modelo cargado. Iniciando cámara...")

# ---------------------- INICIAR CÁMARA ----------------------
camara = cv2.VideoCapture(0)  # 0 = cámara predeterminada
camara.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not camara.isOpened():
    print("❌ No se pudo acceder a la cámara")
    exit()

print("\n📷 Cámara activa. Muestra un objeto a la cámara.")
print("Presiona 'q' para salir.\n")

# ---------------------- BUCLE EN TIEMPO REAL ----------------------
while True:
    ret, cuadro = camara.read()
    if not ret:
        break

    # Voltear imagen para mayor naturalidad
    cuadro = cv2.flip(cuadro, 1)

    # Preprocesar imagen igual que en entrenamiento
    img = cv2.resize(cuadro, (ANCHO, ALTO))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Predecir
    prediccion = modelo.predict(img, verbose=0)[0]
    clase_idx = np.argmax(prediccion)
    clase_nombre = ETIQUETAS[clase_idx]
    confianza = prediccion[clase_idx] * 100

    # Mostrar resultados en pantalla
    color = COLORES[clase_nombre]
    cv2.rectangle(cuadro, (0, 0), (640, 90), color, -1)
    cv2.putText(cuadro, f"{clase_nombre} — {confianza:.1f}%",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    cv2.putText(cuadro, MENSAJES_EDUCATIVOS[clase_idx],
                (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    # Mostrar las 3 probabilidades
    y_pos = 130
    for i, (etq, prob) in enumerate(zip(ETIQUETAS, prediccion)):
        cv2.putText(cuadro, f"{etq}: {prob*100:.1f}%",
                    (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y_pos += 25

    cv2.imshow("🗑️ Clasificador de Reciclaje Inteligente", cuadro)

    # Salir con tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ---------------------- LIMPIEZA ----------------------
camara.release()
cv2.destroyAllWindows()
print("\n✅ Aplicación cerrada correctamente.")
