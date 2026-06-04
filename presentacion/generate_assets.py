# script para la generación de activos de la presentación interactiva
# calcula las métricas del conjunto de datos y guarda los gráficos como imágenes

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import xgboost as xgb
from xgboost import plot_importance
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

# rutas de los archivos del dataset
PICKLE_PATH = r'C:\Users\Ruth\Desktop\PROGRAMACION\EVOLVE\PROYECTOS\Proyecto machine learning\online_retail.pkl'
ASSETS_DIR = 'presentation_assets'

# creamos la carpeta de activos si no existe
if not os.path.exists(ASSETS_DIR):
    os.makedirs(ASSETS_DIR)

# Carga e inicialización de la limpieza de datos con prints capitalizados y puntuación correcta
print("Cargando y limpiando el conjunto de datos.")
df_raw = pd.read_pickle(PICKLE_PATH)
n_initial = len(df_raw)

# 1. nulos
n_nulls_removed = len(df_raw[df_raw['Description'].isnull() | df_raw['Customer ID'].isnull()])
df = df_raw.dropna(subset=['Description', 'Customer ID'])

# 2. duplicados
n_before_dup = len(df)
df = df.drop_duplicates()
n_duplicates_removed = n_before_dup - len(df)

# 3. precios a 0
n_before_price0 = len(df)
df = df[df['Price'] > 0]
n_price0_removed = n_before_price0 - len(df)

# 4. manuales
manual_rows = df[(df['Description'] == 'Manual') | (df['StockCode'] == 'M')]
n_manuals = len(manual_rows)
df = df[(df['Description'] != 'Manual') & (df['StockCode'] != 'M')]

# 5. valores extremos (outliers)
n_before_outliers = len(df)
umbral_cantidad = df[df['Quantity'] > 0]['Quantity'].quantile(0.90)
umbral_precio = df['Price'].quantile(0.90)
df = df[(df['Quantity'].abs() <= umbral_cantidad) & (df['Price'] <= umbral_precio)]
n_outliers_removed = n_before_outliers - len(df)

# cálculo de facturación
df['Revenue'] = df['Quantity'] * df['Price']

# Impresión del progreso de facturación por país
print("Generando gráfico de facturación por país.")
ventas_por_pais = df[df['Quantity'] > 0].groupby('Country')['Revenue'].sum().reset_index()
ventas_por_pais = ventas_por_pais.sort_values(by='Revenue', ascending=False).head(20)
norm = mcolors.Normalize(vmin=ventas_por_pais['Revenue'].min(), vmax=ventas_por_pais['Revenue'].max())
mapper = cm.ScalarMappable(norm=norm, cmap='coolwarm')
colores = [mapper.to_rgba(v) for v in ventas_por_pais['Revenue']]

plt.figure(figsize=(14, 6))
plt.bar(ventas_por_pais['Country'], ventas_por_pais['Revenue'], color=colores, edgecolor='grey')
# Título y etiquetas de ejes formateados con mayúsculas según las reglas de estilo
plt.title('Facturación total por país (top 20 países en euros)', fontsize=14)
plt.xlabel('País', fontsize=12)
plt.ylabel('Facturación total (€)', fontsize=12)
plt.xticks(rotation=45, ha='right')
cbar = plt.colorbar(mapper, ax=plt.gca())
cbar.set_label('Facturación total (€)', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(ASSETS_DIR, 'sales_by_country.png'), dpi=150)
plt.close()

# Impresión del inicio de generación de gráficos mensuales
print("Generando gráficos de evolución mensual (€ y unidades).")
df_mensual = df[df['Quantity'] > 0].copy()
df_mensual['AñoMes'] = df_mensual['InvoiceDate'].dt.to_period('M')
ventas_mensuales = df_mensual.groupby('AñoMes').agg(
    ingresos=('Revenue', 'sum'),
    articulos=('Quantity', 'sum')
).reset_index()
ventas_mensuales['AñoMes'] = ventas_mensuales['AñoMes'].dt.to_timestamp()

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
axes[0].plot(ventas_mensuales['AñoMes'], ventas_mensuales['ingresos'], color='#2ecc71', marker='o', linewidth=2)
# Configuración de títulos y etiquetas de la evolución de facturación mensual en euros
axes[0].set_title('Evolución mensual de la facturación (€)', fontsize=14)
axes[0].set_ylabel('Facturación (€)', fontsize=12)
axes[0].grid(True, linestyle='--', alpha=0.5)

axes[1].plot(ventas_mensuales['AñoMes'], ventas_mensuales['articulos'], color='#3498db', marker='s', linewidth=2)
# Configuración de títulos y etiquetas del volumen de artículos vendidos mensualmente
axes[1].set_title('Evolución mensual del volumen de artículos vendidos (unidades)', fontsize=14)
axes[1].set_xlabel('Fecha', fontsize=12)
axes[1].set_ylabel('Artículos vendidos (uds)', fontsize=12)
axes[1].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(ASSETS_DIR, 'sales_monthly.png'), dpi=150)
plt.close()

# Impresión del progreso de los gráficos circulares de devoluciones
print("Generando gráficos circulares de devoluciones.")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
compras_rev = df[df['Quantity'] > 0]['Revenue'].sum()
devoluciones_rev = abs(df[df['Quantity'] < 0]['Revenue'].sum())
sizes_rev = [compras_rev, devoluciones_rev]
labels = ['compras', 'devoluciones']
colors = ['#3498db', '#e74c3c']

axes[0].pie(sizes_rev, labels=labels, autopct='%1.2f%%', startangle=90, colors=colors, 
            textprops={'fontsize': 11, 'weight': 'bold'}, explode=(0, 0.1))
# Título para el primer gráfico circular de devoluciones en euros
axes[0].set_title('Devoluciones en euros (€)', fontsize=14)

compras_qty = df[df['Quantity'] > 0]['Quantity'].sum()
devoluciones_qty = abs(df[df['Quantity'] < 0]['Quantity'].sum())
sizes_qty = [compras_qty, devoluciones_qty]

axes[1].pie(sizes_qty, labels=labels, autopct='%1.2f%%', startangle=90, colors=colors,
            textprops={'fontsize': 11, 'weight': 'bold'}, explode=(0, 0.1))
# Título para el segundo gráfico circular de devoluciones en productos
axes[1].set_title('Devoluciones en productos (unidades)', fontsize=14)

plt.tight_layout()
plt.savefig(os.path.join(ASSETS_DIR, 'returns_pie_charts.png'), dpi=150)
plt.close()

# Impresión del progreso para los diagramas de caja (boxplots) de outliers
print("Generando boxplots de outliers.")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
# Para antes de outliers, cogemos el estado de df antes de la línea de outliers
# pero después de limpieza básica
df_before_outliers = df_raw.dropna(subset=['Description', 'Customer ID']).drop_duplicates()
df_before_outliers = df_before_outliers[df_before_outliers['Price'] > 0]
df_before_outliers = df_before_outliers[(df_before_outliers['Description'] != 'Manual') & (df_before_outliers['StockCode'] != 'M')]

# Creación de boxplots comparativos de outliers con títulos capitalizados
sns.boxplot(data=df_before_outliers[df_before_outliers['Quantity'] > 0], y='Quantity', ax=axes[0, 0], color='#3498db')
axes[0, 0].set_yscale('log')
axes[0, 0].set_title('Cantidad antes del filtrado (escala log)', fontsize=11)
sns.boxplot(data=df_before_outliers, y='Price', ax=axes[0, 1], color='#e74c3c')
axes[0, 1].set_yscale('log')
axes[0, 1].set_title('Precio antes del filtrado (escala log)', fontsize=11)
sns.boxplot(data=df[df['Quantity'] > 0], y='Quantity', ax=axes[1, 0], color='#2ecc71')
axes[1, 0].set_title(f'Cantidad filtrada (<= {umbral_cantidad})', fontsize=11)
sns.boxplot(data=df, y='Price', ax=axes[1, 1], color='#9b59b6')
axes[1, 1].set_title(f'Precio filtrado (<= {umbral_precio:.2f})', fontsize=11)
plt.suptitle('Distribución de cantidad y precio (con y sin outliers)', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(ASSETS_DIR, 'outliers_before_after.png'), dpi=150)
plt.close()

# Impresión del progreso para la ingeniería de variables del modelo
print("Preparando las variables del modelo predictivo.")
cutoff_date = pd.to_datetime('2011-09-01')
df_before = df[df['InvoiceDate'] < cutoff_date]
df_after = df[df['InvoiceDate'] >= cutoff_date]

clientes_before = df_before['Customer ID'].unique()

recencia = (cutoff_date - df_before.groupby('Customer ID')['InvoiceDate'].max()).dt.days
frecuencia = df_before[df_before['Quantity'] > 0].groupby('Customer ID')['Invoice'].nunique()
frecuencia = frecuencia.reindex(clientes_before, fill_value=0)

monetario = df_before[df_before['Quantity'] > 0].groupby('Customer ID')['Revenue'].sum()
monetario = monetario.reindex(clientes_before, fill_value=0.0)
ticket_medio = monetario / frecuencia
ticket_medio = ticket_medio.fillna(0.0)

cantidad_total = df_before[df_before['Quantity'] > 0].groupby('Customer ID')['Quantity'].sum()
cantidad_total = cantidad_total.reindex(clientes_before, fill_value=0)

# país del cliente (es_UK: 1 si es Reino Unido, 0 en caso contrario)
pais_cliente = df_before.groupby('Customer ID')['Country'].first()
es_UK = (pais_cliente == 'United Kingdom').astype(int)

# tasa de cancelación por cliente (facturas de cancelaciones / total facturas)
facturas_compras = df_before[df_before['Quantity'] > 0].groupby('Customer ID')['Invoice'].nunique()
facturas_canceladas = df_before[df_before['Quantity'] < 0].groupby('Customer ID')['Invoice'].nunique()
facturas_compras = facturas_compras.reindex(clientes_before, fill_value=0)
facturas_canceladas = facturas_canceladas.reindex(clientes_before, fill_value=0)
tasa_cancelacion = facturas_canceladas / (facturas_compras + facturas_canceladas)
tasa_cancelacion = tasa_cancelacion.fillna(0.0)

# propensión de retención por producto
recompra_ids = df_after[df_after['Quantity'] > 0]['Customer ID'].unique()
target_series = pd.Series(index=clientes_before, data=0)
target_series.loc[target_series.index.isin(recompra_ids)] = 1

producto_cliente = df_before[df_before['Quantity'] > 0][['Customer ID', 'Description']].drop_duplicates()
producto_cliente['target'] = producto_cliente['Customer ID'].map(target_series)
retencion_media_producto = producto_cliente.groupby('Description')['target'].mean()

cliente_productos = df_before[df_before['Quantity'] > 0][['Customer ID', 'Description']].drop_duplicates()
cliente_productos['ret_prod'] = cliente_productos['Description'].map(retencion_media_producto)
retencion_productos = cliente_productos.groupby('Customer ID')['ret_prod'].mean()
retencion_productos = retencion_productos.reindex(clientes_before, fill_value=target_series.mean())

features = pd.DataFrame({
    'recencia': recencia,
    'frecuencia': frecuencia,
    'monetario': monetario,
    'ticket_medio': ticket_medio,
    'cantidad_total': cantidad_total,
    'es_UK': es_UK,
    'tasa_cancelacion': tasa_cancelacion,
    'retencion_productos': retencion_productos
})

features['target'] = target_series

# división de datos en entrenamiento y prueba (70% train, 30% test)
X = features.drop(columns=['target'])
y = features['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# escalado de variables utilizando standardscaler
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)

# entrenamiento de los modelos y recopilación de métricas
models = {
    'regresion_logistica': LogisticRegression(random_state=42, max_iter=1000),
    'random_forest': RandomForestClassifier(random_state=42, n_estimators=100, n_jobs=-1),
    'xgboost': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
    'catboost': CatBoostClassifier(random_state=42, verbose=0, depth=5, iterations=85, learning_rate=0.0775947)
}

# estadísticas descriptivas de clientes (grupo del perfil)
clientes_compra = df[df['Quantity'] > 0].groupby('Customer ID').agg(
    gasto=('Revenue', 'sum'),
    facturas=('Invoice', 'nunique')
).reset_index()
clientes_compra['ticket'] = clientes_compra['gasto'] / clientes_compra['facturas']

cesta = df[df['Quantity'] > 0].groupby('Invoice').agg(
    articulos=('Quantity', 'sum'),
    productos=('StockCode', 'nunique')
)

metrics_data = {
    'general': {
        'total_revenue': float(compras_rev),
        'total_cancellations': float(devoluciones_rev),
        'total_customers': int(clientes_compra['Customer ID'].nunique()),
        'total_products': int(df['StockCode'].nunique()),
        'total_transactions': int(df['Invoice'].nunique())
    },
    'quality': {
        'initial_rows': int(n_initial),
        'nulls_removed': int(n_nulls_removed),
        'duplicates_removed': int(n_duplicates_removed),
        'price_zero_removed': int(n_price0_removed),
        'manuals_removed': int(n_manuals),
        'outliers_removed': int(n_outliers_removed),
        'final_data_size': int(len(df))
    },
    'customer_profile': {
        'gasto_medio': float(clientes_compra['gasto'].mean()),
        'facturas_medias': float(clientes_compra['facturas'].mean()),
        'ticket_medio': float(clientes_compra['ticket'].mean()),
        'cesta_articulos_media': float(cesta['articulos'].mean()),
        'cesta_productos_media': float(cesta['productos'].mean()),
        'productos_medios_cliente': float(cantidad_total.mean()),
        'porcentaje_cancelaciones_cliente': float(tasa_cancelacion.mean() * 100)
    },
    'models': {}
}

auc_scores = []

for key, clf in models.items():
    # Impresión del progreso del entrenamiento para cada clasificador
    print(f"Entrenando modelo {key}.")
    clf.fit(X_train_scaled, y_train)
    preds = clf.predict(X_test_scaled)
    probs = clf.predict_proba(X_test_scaled)[:, 1]
    
    report = classification_report(y_test, preds, output_dict=True)
    roc_auc = float(roc_auc_score(y_test, probs))
    
    metrics_data['models'][key] = {
        'accuracy': float(report['accuracy']),
        'precision_0': float(report['0']['precision']),
        'recall_0': float(report['0']['recall']),
        'f1_0': float(report['0']['f1-score']),
        'precision_1': float(report['1']['precision']),
        'recall_1': float(report['1']['recall']),
        'f1_1': float(report['1']['f1-score']),
        'roc_auc': roc_auc
    }
    
    auc_scores.append(roc_auc)
    
    # si es el modelo xgboost, guardamos su gráfico de importancia
    if key == 'xgboost':
        plt.figure(figsize=(10, 6))
        plot_importance(clf, importance_type='weight', ax=plt.gca(), color='#3498db')
        # Título y etiquetas de importancia de variables del modelo XGBoost
        plt.title('Importancia de las variables en el modelo XGBoost', fontsize=14)
        plt.xlabel('Puntuación de importancia (f-score)', fontsize=12)
        plt.ylabel('Variables', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(ASSETS_DIR, 'feature_importance.png'), dpi=150)
        plt.close()

# Impresión del progreso para el gráfico comparativo
print("Generando gráfico comparativo de rendimiento.")
plt.figure(figsize=(10, 6))
display_names = ['regresión logística', 'random forest', 'xgboost', 'catboost']
bars = plt.bar(display_names, auc_scores, color=['#3498db', '#2ecc71', '#e74c3c', '#9b59b6'], edgecolor='grey')
plt.ylim(0, 1.0)
# Título y etiquetas del gráfico comparativo de rendimiento
plt.title('Comparación de rendimiento (ROC-AUC score)', fontsize=14)
plt.ylabel('ROC-AUC score', fontsize=12)
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, height + 0.02, f'{height:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(ASSETS_DIR, 'model_comparison.png'), dpi=150)
plt.close()

# guardamos las métricas en un json
metrics_path = os.path.join(ASSETS_DIR, 'metrics.json')
with open(metrics_path, 'w', encoding='utf-8') as f:
    json.dump(metrics_data, f, indent=4, ensure_ascii=False)

# Mensaje final de éxito en la ejecución de la generación de activos
print(f"Activos generados con éxito en la carpeta {ASSETS_DIR}.")
