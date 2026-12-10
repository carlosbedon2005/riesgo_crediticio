# 💳 Predicción de Riesgo Crediticio (Credit Scoring)

## 1. 🎯 Objetivo
Desarrollar un modelo de Machine Learning capaz de predecir la probabilidad de que un cliente caiga en impago (default) en un plazo de dos años, ayudando a una entidad financiera a mitigar pérdidas y optimizar la aprobación de créditos.

## 2. 📊 Dataset
* **Fuente:** Kaggle - "Give Me Some Credit".
* **Tamaño:** 150,000 registros de clientes con 11 variables financieras (ingresos, deudas, historial de pagos).

## 3. ❓ Preguntas y Respuestas (Hallazgos)
* **¿Qué porcentaje de los clientes representa un riesgo real de impago?**
   El dataset está altamente desbalanceado. Solo el **6.7%** de los clientes cayó en impago, mientras que el 93.3% pagó a tiempo.
* **¿Qué variables financieras tienen mayor peso a la hora de que una persona no pague?**
 La variable más importante fue `RevolvingUtilizationOfUnsecuredLines` (uso de líneas de crédito no garantizadas), seguida de `NumberOfDependents` (número de dependientes). 
* **¿Cómo podemos ajustar el modelo para detectar a la mayor cantidad de morosos posible sin rechazar a buenos clientes?**
   Ajustando el umbral de decisión del 50% al **35%**. Esto hizo que el modelo fuera más "estricto", aumentando la detección de morosos (Recall) del 42% al 61%.

## 4. 🧹 Limpieza de Datos
* Eliminación de la columna basura `Unnamed: 0` (índice antiguo).
* Imputación de nulos: `MonthlyIncome` (Ingreso mensual) rellenado con la mediana, y `NumberOfDependents` rellenado con 0.
* **Feature Engineering:** Creación de la variable `Ingreso_Perdido_Por_Deuda` (Deuda * Ingreso) para medir el impacto real de la deuda en la economía del cliente.

## 5. 📈 Visualizaciones
* **Matriz de Confusión:** Comparación del rendimiento con umbral estándar (50%) vs. umbral ajustado (35%).
* **Gráfico de Importancia:** Muestra qué variables pesaron más en la decisión del modelo.

## 6. 🤖 Machine Learning
* **Algoritmo:** Random Forest Classifier.
* **Balanceo de Clases:** Uso de **SMOTE** (Synthetic Minority Over-sampling Technique) para equilibrar la clase minoritaria (morosos) de un 6.7% a un 50% durante el entrenamiento, evitando que el modelo se sesgue a decir que "todos pagan".
* **Ajuste de Umbral:** Se redujo el umbral de decisión del 50% al 35% para priorizar la detección de morosos.

## 7. 📊 Resultados
* Con el umbral ajustado, el modelo logró detectar a **1,230 morosos** (frente a los 838 que detectaba con el umbral por defecto).
* El Recall de la clase 1 (No Pagó) subió del 42% al **61%**. El modelo ahora es mucho más útil para proteger el capital del banco.
* La nueva variable creada (`Ingreso_Perdido_Por_Deuda`) se posicionó en el Top 4 de importancia, validando la estrategia de Feature Engineering.

## 8. 🏁 Conclusiones
En el sector financiero, el Accuracy por sí solo es peligroso. Un modelo con 90% de precisión puede ser inútil si no detecta a los morosos. Gracias al uso de SMOTE y al ajuste del umbral, logramos un modelo robusto que protege el capital del banco, asumiendo un costo controlado de rechazo de buenos clientes.

## 9. 🚀 Próximos Pasos
* Probar algoritmos más avanzados como XGBoost o LightGBM para intentar superar el Recall.
* Implementar técnicas de explicabilidad (SHAP) para explicar al cliente por qué se le negó el crédito.

## 10. 📸 Capturas de Pantalla
![Importancia de Variables](importancia_credito.png)
![Matriz de Confusión Ajustada](matriz_credito_ajustada.png)
