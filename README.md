# Predicción de recompra — Online Retail II

Modelo predictivo supervisado sobre transacciones de comercio electrónico para estimar la probabilidad de que un cliente vuelva a comprar tras una fecha de corte determinada.

## Dataset

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) — transacciones de una tienda online de regalos con sede en Reino Unido, entre diciembre de 2009 y diciembre de 2011.

- **1.067.371 filas × 8 columnas** cargadas desde el Excel original (`online_retail_II.xlsx`), cacheadas en un pickle (`online_retail.pkl`) para acelerar la recarga en desarrollo.
- Variables: `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country`.

## Qué hace el notebook

`online_retail_II_EDA-basic.ipynb` cubre el flujo completo, de exploración a modelado:

1. **Carga y primera inspección** del dataset.
2. **Calidad de datos**: nulos, duplicados, tipos y revisión de anomalías en productos y transacciones.
3. **Estadísticas descriptivas** y análisis de variables categóricas.
4. **Visualizaciones**: distribuciones, series temporales, categorías.
5. **Agregación por cliente**: facturación total, número de compras y ticket medio.
6. **Modelo de probabilidad de recompra** (ver detalle abajo).
7. **Explicabilidad**: importancia de variables del modelo ganador.

## Modelo de recompra

**Estrategia:**
- Fecha de corte: `2011-09-01`.
- Con los datos **anteriores** a esa fecha se construyen variables por cliente (RFM extendido: recencia, frecuencia, gasto total, ticket medio, país).
- Con los datos **posteriores** se etiqueta si el cliente recompró (`1`) o no (`0`).
- Split resultante: 3.554 clientes de entrenamiento, 1.524 de prueba (distribución de la variable objetivo: 55,7% no recompra / 44,3% recompra).

**Modelos comparados** (métricas en el conjunto de prueba, antes de optimizar hiperparámetros):

| Modelo | ROC-AUC |
|---|---|
| Regresión logística | 0,7600 |
| CatBoost | 0,7589 |
| Random Forest | 0,7456 |
| XGBoost | 0,7314 |

**Optimización de hiperparámetros** con `GridSearchCV`, `RandomizedSearchCV` y Optuna sobre los 4 modelos. El mejor resultado tras optimizar: **CatBoost, ROC-AUC 0,7612** en test (0,8494 en validación cruzada), seguido muy de cerca por XGBoost optimizado.

## Stack técnico

- **Datos**: pandas, numpy
- **Visualización**: matplotlib, seaborn
- **Modelado**: scikit-learn (regresión logística, Random Forest), XGBoost, CatBoost
- **Optimización de hiperparámetros**: GridSearchCV, RandomizedSearchCV, Optuna
- **Explicabilidad**: `plot_importance` (XGBoost)

## Estructura del repositorio

```
online_retail_II_EDA-basic.ipynb   # Notebook con el análisis y el modelado completo
online_retail_II.xlsx              # Dataset original
online_retail.pkl                  # Cache del dataset ya cargado (carga más rápida)
presentacion/                      # Presentación interactiva del proyecto
```

## Ejecución

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost catboost optuna jupyter
jupyter lab online_retail_II_EDA-basic.ipynb
```

---

Proyecto del máster de Data Science e IA de Evolve.
