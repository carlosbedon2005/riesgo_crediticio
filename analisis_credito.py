import pandas as pd
import numpy as np
from pathlib import Path

# 1. Cargar los datos
archivo = Path(__file__).resolve().with_name("cs-training.csv.zip")
df = pd.read_csv(archivo)

# 2. Ver las primeras filas y saber con qué estamos lidiando
print("--- Primeras 5 filas ---")
print(df.head())

# 3. Ver cuántas filas y columnas hay
print(f"\nEl dataset tiene {df.shape[0]} filas y {df.shape[1]} columnas")

# 4. Ver las columnas (Kaggle a veces pone una columna fea llamada 'Unnamed: 0')
print("\n--- Columnas originales ---")
print(df.columns.tolist())

# 5. Limpieza inicial: Eliminar la columna 'Unnamed: 0' si existe
# (Es solo un índice viejo, no aporta información)
if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)
    print("\nColumna 'Unnamed: 0' eliminada.")

# 6. Ver valores nulos
print("\n--- Valores nulos por columna ---")
print(df.isnull().sum())

# 7. ¿Cómo está distribuida nuestra variable objetivo? 
# En este dataset, la columna se llama 'SeriousDlqin2yrs' (1 = No pagó, 0 = Sí pagó)
print("\n--- Distribución de la variable objetivo (Impago) ---")
print(df['SeriousDlqin2yrs'].value_counts(normalize=True) * 100)