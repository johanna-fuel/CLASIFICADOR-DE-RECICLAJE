# ==================================================
# VERIFICADOR DE UBICACIÓN DEL DATASET TRASHNET
# ==================================================

import os

print("=" * 60)
print(" BUSCANDO EL DATASET TRASHNET EN TU PROYECTO")
print("=" * 60)

# ---------------------- RUTAS A BUSCAR ----------------------
ruta_proyecto = os.getcwd()
posibles_rutas = [
    os.path.join(ruta_proyecto, "dataset-resized"),
    os.path.join(ruta_proyecto, "datos"),
    os.path.join(os.path.dirname(ruta_proyecto), "dataset-resized")
]

encontrado = False
ruta_trashnet = None

for ruta in posibles_rutas:
    if os.path.exists(ruta):
        print(f"\n CARPETA ENCONTRADA: {ruta}")
        ruta_trashnet = ruta
        encontrado = True
        break

if not encontrado:
    print("\n No se encontró la carpeta 'dataset-resized'")
    print(" Esto significa que ya moviste las imágenes a la carpeta 'datos'")
    ruta_trashnet = os.path.join(ruta_proyecto, "datos")

# ---------------------- ANALIZAR CONTENIDO ----------------------
print("\n" + "-" * 60)
print(" CONTENIDO DE IMÁGENES POR CARPETA:")
print("-" * 60)

# Clases originales de TrashNet
clases_trashnet = ["cardboard", "glass", "paper", "plastic", "metal", "trash"]
# Tu organización final
clases_proyecto = ["reciclable", "no_reciclable", "organico"]

def contar_imagenes(ruta):
    if not os.path.exists(ruta):
        return 0
    return len([f for f in os.listdir(ruta) 
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

# Contar en carpeta original de TrashNet
if "dataset-resized" in ruta_trashnet:
    print("\n CLASES ORIGINALES DE TRASHNET:")
    total_trashnet = 0
    for clase in clases_trashnet:
        carpeta = os.path.join(ruta_trashnet, clase)
        cantidad = contar_imagenes(carpeta)
        total_trashnet += cantidad
        print(f"   {clase:12s} → {cantidad:4d} imágenes")
    print(f"   {'─'*25}")
    print(f"   TOTAL TRASHNET: {total_trashnet} imágenes")

# Contar en tu carpeta de trabajo
print("\n TU ORGANIZACIÓN FINAL (datos/):")
ruta_datos = os.path.join(ruta_proyecto, "datos")
total_entrenamiento = 0
total_validacion = 0

for conjunto in ["entrenamiento", "validacion"]:
    print(f"\n   └── {conjunto.upper()}/")
    for clase in clases_proyecto:
        carpeta = os.path.join(ruta_datos, conjunto, clase)
        cantidad = contar_imagenes(carpeta)
        if conjunto == "entrenamiento":
            total_entrenamiento += cantidad
        else:
            total_validacion += cantidad
        print(f"       {clase:15s} → {cantidad:4d} imágenes")

print(f"\n   {'─'*30}")
print(f"   ENTRENAMIENTO: {total_entrenamiento} | VALIDACIÓN: {total_validacion}")
print(f"   TOTAL PROYECTO: {total_entrenamiento + total_validacion} imágenes")

# ---------------------- RESUMEN PARA EL INFORME ----------------------
print("\n" + "=" * 60)
print("📋 RESUMEN PARA TU INFORME:")
print("=" * 60)
print("""
 CONJUNTO DE DATOS: TrashNet (Stanford CS229)
   - Fuente: repositorio público de Gary Thung
   - Clases originales: cardboard, glass, paper, plastic, metal, trash
   - Total aproximado: 2,527 imágenes
   - Agrupación realizada:
     • Reciclable   → cardboard + glass + paper + plastic + metal
     • No reciclable → trash
     • Orgánico     → Fotografías propias
""")
print("=" * 60)