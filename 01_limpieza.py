import pandas as pd
import numpy as np
from pathlib import Path

print("Cargando y limpiando datos...")

# 1. Cargar datos
base_dir = Path(__file__).resolve().parent
df = pd.read_csv(base_dir / "cs-training.csv.zip")

# 2. Limpieza inicial
if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)

# 3. Rellenar nulos
# En ingresos (MonthlyIncome), usamos la MEDIANA (no la media, porque hay millonarios que distorsionan).
mediana_ingreso = df['MonthlyIncome'].median()
df['MonthlyIncome'] = df['MonthlyIncome'].fillna(mediana_ingreso)

# En dependientes (NumberOfDependents), usamos 0.
df['NumberOfDependents'] = df['NumberOfDependents'].fillna(0)

# 4. ¡INGENIERÍA DE VARIABLES! (Feature Engineering)
# El dataset tiene "Deuda" (DebtRatio) e "Ingreso" (MonthlyIncome). Vamos a crear una columna nueva.
df['Ingreso_Perdido_Por_Deuda'] = df['DebtRatio'] * df['MonthlyIncome']

# 5. Guardar el archivo limpio para usarlo en el siguiente paso
# index=False es para que no cree una columna extra con los números de fila.
df.to_csv(base_dir / "datos_credito_limpios.csv", index=False)

print("¡Limpieza terminada! Archivo 'datos_credito_limpios.csv' creado con éxito.")
print(f"El nuevo dataset tiene {df.shape[1]} columnas (incluyendo la nueva variable).")