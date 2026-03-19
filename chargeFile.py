import kagglehub
#pip install kagglehub[polars-datasets]
from kagglehub import KaggleDatasetAdapter
import os
import polars as pl

def download_and_save_locally(dataset_handle, file_in_dataset, local_dest_folder):
    """
    Descarga un dataset de Kaggle y guarda una copia física en una carpeta local.
    """
    # 1. Asegurarse de que la carpeta de destino existe
    if not os.path.exists(local_dest_folder):
        os.makedirs(local_dest_folder)
        print(f"✅ Carpeta creada: {local_dest_folder}")

    # 2. Cargar el dataset (esto lo baja al cache de Kagglehub primero)
    print(f"⏳ Descargando {file_in_dataset}...")
    lf = kagglehub.dataset_load(
        KaggleDatasetAdapter.POLARS,
        handle=dataset_handle,
        path=file_in_dataset
    )

    # 3. Definir la ruta final del archivo
    local_file_path = os.path.join(local_dest_folder, file_in_dataset)

    # 4. Guardar el LazyFrame en un CSV local
    # Usamos sink_csv para streaming (eficiente en memoria)
    lf.sink_csv(local_file_path)
    
    print(f"⭐ ¡Archivo guardado con éxito en: {local_file_path}")
    return lf

# --- CONFIGURACIÓN ---
HANDLE = "obaidhere/hr-analytics-data-scientist-job-change-factors"
FILE_NAME = "aug_train.csv"
DESTINO = os.path.join(os.getcwd(), "data") # Carpeta 'data' en tu proyecto

# Ejecución
lazy_df = download_and_save_locally(HANDLE, FILE_NAME, DESTINO)

# Verificación rápida
print("\nVista previa de los datos locales:")
print(lazy_df.head(5).collect())