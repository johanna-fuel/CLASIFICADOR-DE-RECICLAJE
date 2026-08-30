import os
import shutil
import random

# CONFIGURACIÓN
ORIGEN = "dataset-resized"
DESTINO = "datos"
PORCENTAJE_VALIDACION = 0.2  # 20% para validación
SEMILLA = 42

random.seed(SEMILLA)

# CREAR CARPETAS DESTINO
for conjunto in ["entrenamiento", "validacion"]:
    for clase in ["reciclable", "no_reciclable"]:
        carpeta = os.path.join(DESTINO, conjunto, clase)
        os.makedirs(carpeta, exist_ok=True)

# CLASES DE TRASHNET → TU ORGANIZACIÓN
reciclable_origen = ["paper", "glass", "plastic", "metal", "cardboard"]
noreciclable_origen = ["trash"]

def contar_imagenes(ruta):
    if not os.path.exists(ruta):
        return 0
    return len([f for f in os.listdir(ruta) 
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

def copiar_imagenes(clases_origen, clase_destino):
    total_ent = 0
    total_val = 0
    for clase in clases_origen:
        ruta_origen = os.path.join(ORIGEN, clase)
        if not os.path.exists(ruta_origen):
            print(f" No encontrada: {clase}")
            continue
        imagenes = [f for f in os.listdir(ruta_origen) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        random.shuffle(imagenes)
        corte = int(len(imagenes) * (1 - PORCENTAJE_VALIDACION))
        ent_imgs = imagenes[:corte]
        val_imgs = imagenes[corte:]
        
        for img in ent_imgs:
            shutil.copy2(os.path.join(ruta_origen, img),
                         os.path.join(DESTINO, "entrenamiento", clase_destino, img))
        for img in val_imgs:
            shutil.copy2(os.path.join(ruta_origen, img),
                         os.path.join(DESTINO, "validacion", clase_destino, img))
        
        total_ent += len(ent_imgs)
        total_val += len(val_imgs)
        print(f" {clase:12s} → +{len(ent_imgs):4d} entrenamiento +{len(val_imgs):3d} validación")
    return total_ent, total_val

print("=" * 60)
print(" COPIANDO IMÁGENES DE TRASHNET A TU PROYECTO")
print("=" * 60)

print("\n A RECICLABLE (papel, vidrio, plástico, metal, cartón)...")
e1, v1 = copiar_imagenes(reciclable_origen, "reciclable")

print("\n A NO RECICLABLE (basura)...")
e2, v2 = copiar_imagenes(noreciclable_origen, "no_reciclable")

print("\n" + "=" * 60)
print(f" TERMINADO!")
print(f"   Reciclable:     {e1:4d} entrenamiento | {v1:3d} validación")
print(f"   No reciclable:  {e2:4d} entrenamiento | {v2:3d} validación")
print(f"\n Las imágenes de la carpeta 'organico' NO se tocaron ✅")
print("=" * 60)