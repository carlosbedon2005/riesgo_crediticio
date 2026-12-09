# Análisis de Riesgo Crediticio 💳📊

Este proyecto aplica Machine Learning para predecir la probabilidad de impago (default) en solicitudes de crédito, utilizando el dataset público "Give Me Some Credit" de Kaggle.

## 🛠️ Tecnologías utilizadas
* Python (Pandas, Numpy)
* Scikit-Learn (Random Forest)
* Imbalanced-Learn (SMOTE)
* Matplotlib y Seaborn

## ⚙️ Metodología
1. **Limpieza:** Imputación de nulos en ingresos (mediana) y dependientes (0).
2. **Feature Engineering:** Creación de la variable `Ingreso_Perdido_Por_Deuda` para medir el impacto real de la deuda.
3. **Balanceo de clases:** Uso de SMOTE para equilibrar la clase minoritaria (morosos) y evitar sesgos.
4. **Modelado:** Random Forest Classifier con ajuste de umbral de decisión al 35% para priorizar la detección de morosos (aumentando el Recall de 42% a 61%).

## 📈 Resultados
El modelo logró un Recall del 61% en la clase de impago, priorizando la protección del banco ante pérdidas financieras. La variable más importante fue el uso de líneas de crédito no garantizadas.
