# Islas de Calor Urbanas en México — Regresión Profunda Robusta

Proyecto multimodal completo (ETL → Diagnóstico de No Linealidad → Baselines vs. CNN+MLP Robusta → Análisis de Residuos y Optimización) para predecir **Islas de Calor Urbanas (`ΔT °C`)** en **5 zonas metropolitanas de México** (**CDMX, Monterrey, Guadalajara, Puebla y Mexicali**) usando imágenes satelitales multiespectrales a **10.0 m/píxel** + topografía + clima real desde APIs públicas sin API key.

## Estructura del repositorio

```text
Regresion_Calor/
├── PLAN_PROYECTO.md                                       # Plan maestro por fases
├── requirements.txt                                       # Dependencias de Python
├── 01_descargas/                                          # Fase 1 (Extract): APIs públicas 10 m/px
│   ├── descargar_datos_crudos.py
│   ├── raw_catalog.csv
│   └── raw_weather.csv
├── 02_preprocesado/                                       # Fase 2 (Transform): ETL visual
│   └── 01_ETL_Preprocesamiento_Visual.ipynb
├── 03_datos_finales/                                      # Fase 3 (Load): dataset certificado (0 nulos)
│   ├── uhi_mexico_tabular.csv                             # 5,368 muestras × 31 columnas
│   ├── uhi_mexico_macro_maps.npz
│   └── reporte_calidad_etl.json
├── 04_entrenamiento/                                      # Fase 4: diagnóstico, entrenamiento y optimización
│   ├── 01_Diagnostico_No_Linealidad.ipynb                 # Variables vs. objetivo, OLS tests, PCA 3D, t-SNE
│   ├── 02_Entrenamiento_y_Comparativa_Modelos.ipynb       # Baselines, CNN+MLP (MSE vs. Huber), estrés 5%
│   └── 03_Analisis_Residuos_y_Optimizacion.ipynb          # Residuos base, ResCNN 7 canales + tuning δ
└── 05_resultados/                                         # Fase 5: métricas, pesos (.pt) y figuras
    ├── metricas_comparativa_final.csv
    ├── prueba_estres_robustez.csv
    ├── modelo_cnn_mlp_huber.pt
    ├── modelo_cnn_mlp_optimizado.pt
    ├── figuras_etl/
    ├── figuras_diagnostico/
    ├── figuras_modelos/
    └── figuras_optimizacion/
```

> **Nota sobre archivos pesados:** `01_descargas/raw_scenes/*.npz` (~300 MB) y `03_datos_finales/uhi_mexico_imagenes.npy` (~210 MB) están excluidos en `.gitignore` y se regeneran exactamente igual corriendo `01_descargas/descargar_datos_crudos.py` y `02_preprocesado/01_ETL_Preprocesamiento_Visual.ipynb`.

## Resultados finales en zonas nunca vistas (0 fuga espacial)

| Modelo | `R²` | `RMSE (°C)` | `MAE (°C)` | `MAE Outliers (°C)` |
| :--- | :---: | :---: | :---: | :---: |
| 1. OLS (Lineal) | `-0.215` | `1.91` | `1.31` | `4.08` |
| 2. Huber (Robusta clásica) | `-0.014` | `1.75` | `1.15` | `3.99` |
| 3. Random Forest | `-0.493` | `2.12` | `1.48` | `3.62` |
| 4. CNN + MLP Básica (MSE) | `0.648` | `1.03` | `0.75` | `1.44` |
| 5. CNN + MLP Básica (Huber) | `0.637` | `1.04` | `0.76` | `1.51` |
| **6. CNN + MLP Optimizada (Huber δ=1.2)** | **`0.658`** | **`1.01`** | **`0.74`** | **`1.30`** |

### Evidencia visual destacada

![Comparativa final y mejora por ciudad](05_resultados/figuras_optimizacion/03_comparativa_final_base_vs_optimizado.png)

![Reducción de residuos y corrección en los 4 peores casos](05_resultados/figuras_optimizacion/04_residuos_base_vs_optimizado.png)

![Evaluación de los 5 modelos en zonas no vistas](05_resultados/figuras_modelos/06_real_vs_predicho_y_galeria_test.png)

## Cómo reproducir el pipeline completo

```bash
pip install -r requirements.txt
python 01_descargas/descargar_datos_crudos.py
cd 02_preprocesado && jupyter nbconvert --to notebook --execute --inplace 01_ETL_Preprocesamiento_Visual.ipynb
cd ../04_entrenamiento
jupyter nbconvert --to notebook --execute --inplace 01_Diagnostico_No_Linealidad.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_Entrenamiento_y_Comparativa_Modelos.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_Analisis_Residuos_y_Optimizacion.ipynb
```
