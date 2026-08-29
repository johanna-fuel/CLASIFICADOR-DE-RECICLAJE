#  Clasificador de Reciclaje Inteligente — Proyecto 4
Estudiantes
Johanna Fuel y Ana Sarango  — Proyecto 4, Inteligencia Artificial
Fecha: 28 Agosto 2026

> **Inteligencia Artificial | Transfer Learning | MobileNetV2**
> Sistema que clasifica residuos en tiempo real mediante cámara web en 3 categorías: **Orgánico, Reciclable y No reciclable**.

---

##  Descripción del Proyecto

Este proyecto implementa un clasificador de residuos utilizando **Aprendizaje por Transferencia (Transfer Learning)** con la arquitectura **MobileNetV2**, pre-entrenada sobre el dataset ImageNet. El modelo distingue tres clases de residuos:

| Categoría | Descripción |
|  **Orgánico** | Restos de comida, cáscaras, residuos biodegradables |
|  **Reciclable** | Papel, cartón, vidrio, plástico y metal |
|  **No reciclable** | Residuos contaminados, mezclados o de disposición especial |

El sistema captura imagen en tiempo real desde la cámara, realiza la predicción y muestra el resultado con su porcentaje de confianza y una recomendación educativa.

---

##  Tecnologías Utilizadas

- **Python 3.11**
- **TensorFlow / Keras** — MobileNetV2 (Transfer Learning)
- **OpenCV** — Captura y visualización en tiempo real
- **NumPy** — Procesamiento de arrays e imágenes
- **Matplotlib** — Gráficas de rendimiento
- **Scikit-learn + Seaborn** — Matriz de confusión y métricas

---

##  Estructura del Proyecto
clasificador_reciclaje/
├── datos/
│ ├── entrenamiento/
│ │ ├── organico/ # Imágenes de residuos orgánicos
│ │ ├── reciclable/ # Imágenes de papel, vidrio, plástico, metal, cartón
│ │ └── no_reciclable/ # Imágenes de residuos no reciclables
│ └── validacion/
│ ├── organico/
│ ├── reciclable/
│ └── no_reciclable/
├── modelo/
│ ├── clasificador_reciclaje.h5 # Modelo entrenado
│ ├── graficas_entrenamiento.png # Precisión y pérdida
│ └── matriz_confusion.png # Matriz de confusión
├── entrena.py # Script de entrenamiento del modelo
├── app_camara.py # Aplicación en tiempo real con cámara
└── README.md # Este archivo

---

##  Instalación y Ejecución

### 1️ Instalar dependencias
```bash
py -3.11 -m pip install "tensorflow==2.15" opencv-python numpy matplotlib scikit-learn seaborn
2️ Organizar las imágenes
Coloca tus imágenes clasificadas en las carpetas correspondientes dentro de datos/entrenamiento/ y datos/validacion/.
3️ Entrenar el modelo
py -3.11 entrena.py
 Al finalizar se generará el modelo entrenado, las gráficas de rendimiento y la matriz de confusión dentro de la carpeta modelo/.
4️ Ejecutar la aplicación en tiempo real
py -3.11 app_camara.py
 Se abrirá una ventana con la transmisión de tu cámara. Muestra un objeto a la cámara y verás la clasificación automática con su porcentaje de confianza.
⌨ Presiona la tecla q para salir.

Metodología — Transfer Learning
Se utilizó la arquitectura MobileNetV2 pre-entrenada en ImageNet, aprovechando sus capacidades de extracción de características:
Capa base: MobileNetV2 sin las capas finales → pesos congelados (Extracción de Características)
Capas personalizadas añadidas:
GlobalAveragePooling2D — Reducción de dimensiones
Dropout(0.5) — Regularización para evitar sobreajuste
Dense(128, activation='relu') — Capa oculta
Dense(3, activation='softmax') — Salida para las 3 clases
Aumentación de datos: rotación, desplazamiento, volteo horizontal y zoom para mejorar generalización
División: 80% entrenamiento | 20% validación

Resultados Obtenidos
Métrica	Valor
Precisión de validación	100% 
Meta del proyecto	≥ 75% 
Pérdida de validación	0.0238
Épocas de entrenamiento	15

 Se generaron automáticamente: curvas de precisión/pérdida por época y matriz de confusión, disponibles en la carpeta modelo/.
 Origen de los Datos
Dataset base: TrashNet (Gary Thung, Stanford CS229)
Agrupación de clases originales: paper, glass, plastic, metal, cardboard → Reciclable; trash → No reciclable
Complemento: Fotografías propias tomadas con cámara web para la categoría Orgánico, variando ángulos, iluminación y fondos.

Limitaciones y Mejoras Futuras
Limitaciones actuales:
El conjunto de datos es pequeño; al ampliarse se espera ligera reducción de precisión pero mayor generalización
La clasificación depende de la iluminación, ángulo y fondo de la imagen
No distingue múltiples objetos simultáneamente
Mejoras propuestas:
 Ampliar el dataset a mínimo 100 imágenes por clase
 Aplicar Ajuste Fino (Fine-Tuning) descongelando capas superiores de MobileNetV2
 Implementar detección y recuento de múltiples objetos
Interfaz gráfica amigable con instrucciones de reciclaje
 Conclusión
El proyecto cumple con todos los requisitos establecidos: se implementó un modelo mediante Transfer Learning, se alcanzó y superó la meta de precisión (75%), se generaron las métricas y visualizaciones correspondientes, y se desplegó una aplicación funcional en tiempo real mediante cámara web.


