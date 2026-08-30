import os
import zipfile
import gdown

# Enlace oficial del dataset TrashNet (dataset-resized.zip)
url = "https://drive.google.com/uc?id=0B-P3bD5Wd6PeX0RwT05uRllxU0k"
archivo_zip = "dataset-resized.zip"

print(" Descargando TrashNet... (~120 MB, puede tardar unos minutos)")
gdown.download(url, archivo_zip, quiet=False)

print("\n Extrayendo archivo...")
with zipfile.ZipFile(archivo_zip, 'r') as zip_ref:
    zip_ref.extractall('.')

print(" ¡Descarga completada! Se creó la carpeta: dataset-resized/")