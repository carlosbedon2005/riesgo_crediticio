import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE # Asegúrate de tener instalado imblearn (pip install imbalanced-learn)

print("Cargando datos limpios...")
# 1. Cargar el archivo que creamos en el paso 1
base_dir = Path(__file__).resolve().parent
df = pd.read_csv(base_dir / "datos_credito_limpios.csv")

# 2. Separar las "pistas" (X) de la "respuesta" (y)
# Quitamos el ID (si lo hubiera) y nuestra respuesta que es 'SeriousDlqin2yrs'
X = df.drop('SeriousDlqin2yrs', axis=1)
y = df['SeriousDlqin2yrs']

# 3. Dividir datos (80% entrenar, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. ¡LA MAGIA DE SMOTE! (Balanceo de clases)
# Esto crea clientes "ficticios" que no pagan, para que el modelo aprenda de ellos.
print("Aplicando SMOTE para balancear los datos...")
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

print(f"Antes de SMOTE: {y_train.value_counts().to_dict()}")
print(f"Después de SMOTE: {y_train_bal.value_counts().to_dict()}")

# 5. Entrenar el modelo (usamos class_weight='balanced' por si acaso)
modelo = RandomForestClassifier(random_state=42, class_weight='balanced', n_estimators=100)
print("Entrenando el modelo... (esto puede tardar un poco)")
modelo.fit(X_train_bal, y_train_bal)

# 6. Hacer predicciones
predicciones = modelo.predict(X_test)

# 7. Imprimir reporte
print("\n--- Reporte de Clasificación ---")
print(classification_report(y_test, predicciones))

# ==========================================
# EVALUACIÓN FINAL Y GRÁFICOS
# ==========================================
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

# 1. Matriz de Confusión
plt.figure(figsize=(6, 4))
matriz = confusion_matrix(y_test, predicciones)
sns.heatmap(matriz, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Pagó (0)', 'No Pagó (1)'], 
            yticklabels=['Pagó (0)', 'No Pagó (1)'])
plt.title("Matriz de Confusión - Riesgo Crediticio")
plt.xlabel("Lo que predijo el modelo")
plt.ylabel("La realidad")
plt.savefig(base_dir / "matriz_credito.png")
plt.show()

# 2. Importancia de las variables
importancias = modelo.feature_importances_
tabla_importancia = pd.DataFrame({
    'Variable': X.columns,
    'Importancia': importancias
}).sort_values(by='Importancia', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importancia', y='Variable', data=tabla_importancia, hue='Variable', palette='viridis', legend=False)
plt.title("¿Qué variables importan más para predecir el impago?")
plt.savefig(base_dir / "importancia_credito.png")
plt.show()
# ==========================================
# AJUSTE FINO: MEJORANDO LA DETECCIÓN DE MOROSOS
# ==========================================
from sklearn.metrics import precision_recall_curve
import numpy as np

# 1. En lugar de predecir 0 o 1, pedimos las PROBABILIDADES
probabilidades = modelo.predict_proba(X_test)[:, 1]

# 2. Juguemos con el umbral (Threshold)
# Por defecto, si la probabilidad es > 50% (0.5), dice que no pagará.
# Pero en los bancos, a veces bajan el umbral al 30% (0.3) para ser más estrictos.
nuevo_umbral = 0.35
predicciones_ajustadas = (probabilidades >= nuevo_umbral).astype(int)

print(f"\n--- Reporte con Umbral Ajustado a {nuevo_umbral*100}% ---")
print(classification_report(y_test, predicciones_ajustadas))

# 3. Matriz de confusión con el nuevo umbral
plt.figure(figsize=(6, 4))
matriz_ajustada = confusion_matrix(y_test, predicciones_ajustadas)
sns.heatmap(matriz_ajustada, annot=True, fmt='d', cmap='Reds', 
            xticklabels=['Pagó (0)', 'No Pagó (1)'], 
            yticklabels=['Pagó (0)', 'No Pagó (1)'])
plt.title(f"Matriz de Confusión (Umbral = {nuevo_umbral*100}%)")
plt.savefig("matriz_credito_ajustada.png")
plt.show()