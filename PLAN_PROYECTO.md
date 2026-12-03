# Plan Maestro del Proyecto: Islas de Calor Urbanas en México (Regresión Profunda Robusta)

## 1. Objetivo del proyecto
Construir un pipeline reproducible de principio a fin (ETL → Dataset Final Certificado → Modelado → Evaluación) para predecir de manera continua la **Anomalía de Isla de Calor Urbana (`ΔT °C`)** en **5 zonas metropolitanas de México** (CDMX, Monterrey, Guadalajara, Puebla y Mexicali) combinando **imágenes satelitales multiespectrales** y **variables físicas/meteorológicas**, justificando visual y estadísticamente por qué el problema requiere **Regresión Profunda Multimodal y Robusta**.

---

## 2. Estructura de carpetas y qué contiene cada una

```text
modelado_final/
├── PLAN_PROYECTO.md                 # Este documento maestro
├── 01_descargas/                    # FASE 1 (Extract): Datos CRUDOS tal como salen de las APIs
│   ├── descargar_datos_crudos.py    # Script reproducible de descarga (sin API key)
│   ├── raw_catalog.csv              # Auditoría de escenas descargadas (IDs, fechas, % nubes)
│   ├── raw_weather.csv              # Clima diario crudo desde Open-Meteo
│   └── raw_scenes/                  # Rasters crudos alineados (*.npz: uint16 Sentinel-2, DN Landsat, QA, DEM)
├── 02_preprocesado/                 # FASE 2 (Transform): ETL visual y auditoría de calidad
│   └── 01_ETL_Preprocesamiento_Visual.ipynb
├── 03_datos_finales/                # FASE 3 (Load): Dataset final certificado listo para modelar
│   ├── uhi_mexico_tabular.csv       # Tabla limpia (0 nulos, 0 infinitos, bloques espaciales)
│   ├── uhi_mexico_imagenes.npy      # Tensor limpio (N, 5, 64, 64) en float16 (0 NaNs)
│   ├── uhi_mexico_macro_maps.npz    # Mapas panorámicos limpios para visualización
│   └── reporte_calidad_etl.json     # Métricas formales de calidad y retención del ETL
├── 04_entrenamiento/                # FASE 4 (Pendiente): Notebooks/scripts de modelos clásicos y profundos
└── 05_resultados/                   # FASE 5 (En curso): Gráficas exportadas para el reporte y métricas finales
    └── figuras_etl/                 # Figuras visuales del ETL (antes vs. después)
```

---

## 3. Plan de trabajo por fases

### Fase 1 — Extracción de Datos Crudos (`01_descargas/`) [COMPLETADO]
* Consultar la API STAC pública de **Microsoft Planetary Computer** (sin API key):
  * `sentinel-2-l2a`: 5 bandas ópticas/infrarrojas crudas en `uint16` (`B02`, `B03`, `B04`, `B08`, `B11`).
  * `landsat-c2-l2`: banda térmica cruda `lwir11` (`DN` en `uint16`) + máscara de calidad `qa_pixel`.
  * `cop-dem-glo-30`: elevación topográfica cruda en metros (`float32`).
* Consultar **Open-Meteo Archive API** para el clima diario real (`temp_max`, `rh_mean`, `radiation`, `wind_max`).
* Guardar los datos **sin limpiar ni escalar** en `01_descargas/` junto con `raw_catalog.csv` para garantizar trazabilidad total.

### Fase 2 — Preprocesamiento y ETL Visual (`02_preprocesado/`) [COMPLETADO]
Ejecutado y documentado visualmente en `02_preprocesado/01_ETL_Preprocesamiento_Visual.ipynb`:
1. **Auditoría cruda (Antes del ETL):** conteo de píxeles vacíos (`0` / `NaN`), píxeles con nube/sombra (`qa_pixel`), rangos crudos y distribución original.
2. **Transformación de imágenes (Calibración física):**
   * Sentinel-2: `uint16` crudo → reflectancia física `raw / 10000.0` con recorte a `[0.0, 1.0]`.
   * Landsat `lwir11`: `DN` crudo → Temperatura Superficial real en °C (`DN * 0.00341802 + 149.0 - 273.15`) + enmascaramiento de nubes/sombras con `qa_pixel` + filtro físico `[-5 °C, 75 °C]`.
   * **Evidencia visual:** mapas e histogramas *Antes vs. Después* y visualización de la máscara de nubes.
3. **Segmentación espacial (`Tiling 64×64`) y filtrado de calidad:**
   * Corte de cada ciudad (`1536×1536`) en `24×24 = 576` cuadrantes sin traslape.
   * Regla estricta: conservar solo cuadrantes con `≥ 90%` de píxeles térmicos libres de nube y `≥ 95%` de píxeles válidos en Sentinel-2.
   * **Evidencia visual:** gráfica de embudo de retención/descarte por ciudad y escena.
4. **Transformación tabular y creación de variables:**
   * Unión (*Join*) con el relieve (`elev_mean`, `elev_std`, `slope_mean`) y clima (`raw_weather.csv`).
   * Cálculo del objetivo limpio **`uhi_mean_anom_c`** (`LST_cuadrante − mediana_ciudad_fecha`) eliminando sesgo estacional y preservando outliers físicos reales.
   * Asignación de macrobloques espaciales (`block` `4×4`) para futura validación sin fuga espacial.
   * **Evidencia visual:** distribución *Antes vs. Después* del objetivo, efecto del escalamiento `StandardScaler` en las variables tabulares y demostración visual de normalización por canal + *data augmentation* sobre una imagen real.
5. **Certificación final (Load a `03_datos_finales/`):**
   * Aserciones automáticas: **0 nulos (`NaN`)**, **0 infinitos (`Inf`)**, **0 duplicados**, **sincronización exacta 1-a-1** entre CSV y tensor `.npy`.

### Fase 3 — Dataset Final Certificado (`03_datos_finales/`) [COMPLETADO]
* **Resultado certificado (`reporte_calidad_etl.json`):** `5,760` cuadrantes candidatos a **resolución nativa exacta de `10.0 m/píxel`** (`640 m × 640 m`) → **`5,368` muestras limpias (`93.19%` retención)**, **`0` nulos**, **`0` infinitos**, **`0` duplicados**, imágenes `(5368, 5, 64, 64)` en `float16` `[0.0, 1.0]`.

---

### Fase 4 — Entrenamiento, Diagnóstico y Optimización (`04_entrenamiento/`) [COMPLETADO]
* [01_Diagnostico_No_Linealidad.ipynb](04_entrenamiento/01_Diagnostico_No_Linealidad.ipynb): 12 variables vs. objetivo, pruebas formales (`Jarque-Bera`, `Breusch-Pagan`, `Ramsey RESET`, `Cook's D`), PCA 3D y t-SNE 2D del espacio crudo.
* [02_Entrenamiento_y_Comparativa_Modelos.ipynb](04_entrenamiento/02_Entrenamiento_y_Comparativa_Modelos.ipynb): partición por macrobloques `4×4` sin fuga espacial, baselines (`OLS`, `Huber`, `Random Forest`) vs. `CNN + MLP` (`MSE` vs. `Huber`), prueba de estrés con 5% outliers (`±25 °C`) y espacio latente aprendido.
* [03_Analisis_Residuos_y_Optimizacion.ipynb](04_entrenamiento/03_Analisis_Residuos_y_Optimizacion.ipynb): análisis de residuos del modelo base, optimización guiada por errores (7 canales con `NDVI`/`NDBI`, 8 variables físicas/estacionales, ResCNN + doble pooling `Avg+Max`, búsqueda de `δ` óptimo en validación espacial) y validación post-optimización.

### Fase 5 — Resultados, Métricas y Reporte Final (`05_resultados/`) [COMPLETADO]
* **Ganador absoluto (`05_resultados/metricas_comparativa_final.csv`):** **`CNN + MLP Optimizada (Huber δ=1.2)`** → **`R² = 0.658`**, **`RMSE = 1.01 °C`**, **`MAE = 0.74 °C`**, **`MAE Outliers = 1.30 °C`** (todos los modelos clásicos obtienen `R² < 0`).
* **Prueba de estrés (`05_resultados/prueba_estres_robustez.csv`):** ante `5%` de outliers extremos (`±25 °C`), `MSE` se degrada mientras `Huber` mantiene su desempeño intacto.
* Figuras exportadas en `05_resultados/figuras_etl/`, `05_resultados/figuras_diagnostico/`, `05_resultados/figuras_modelos/` y `05_resultados/figuras_optimizacion/`, más pesos guardados en `05_resultados/modelo_cnn_mlp_huber.pt` y `05_resultados/modelo_cnn_mlp_optimizado.pt`.
