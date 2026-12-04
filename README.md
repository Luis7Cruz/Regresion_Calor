# Islas de Calor Urbanas en México — Regresión Profunda Robusta Multimodal

Proyecto completo de **Modelado Predictivo Multimodal (Visión Satelital + Datos Tabulares)** para predecir **anomalías térmicas intraurbanas (`ΔT °C`, Islas de Calor Urbanas)** en **5 zonas metropolitanas de México** (**CDMX, Monterrey, Guadalajara, Puebla y Mexicali**) a resolución nativa de **10.0 m/píxel**, demostrando de forma cuantitativa y visual por qué los métodos clásicos colapsan y por qué se requiere **Regresión Profunda Multimodal con Pérdida Robusta (`Huber`)**.

## Integrantes

* **Luis Al Cruz Flores**
* **Hania G García Soria**
* **Diana L Cote Carrillo**
* **Jesús Pérez Vázques**

---

## 1. Problema y Dataset Real Certificado

La variable objetivo es la **anomalía térmica intraurbana (`uhi_mean_anom_c`, en `°C`)**: la diferencia entre la temperatura superficial terrestre (`LST`) de cada cuadrante de `640 m × 640 m` y la mediana térmica de su propia ciudad en esa fecha. Todos los datos son **100 % reales** y descargados desde APIs públicas abiertas (sin *API keys*):

| Fuente pública | Tipo de dato | Resolución / Detalle |
| :--- | :--- | :--- |
| **Sentinel-2 L2A** (Microsoft Planetary Computer STAC) | Imagen multiespectral (`B02, B03, B04, B08, B11`) | **`10.0 m/píxel`** (`64 × 64` por cuadrante) |
| **Landsat C2 L2** (`lwir11` + máscara real `qa_pixel`) | Temperatura superficial (`LST °C`) y nubes reales | Escenas sincronizadas el mismo día |
| **Copernicus DEM GLO-30** | Topografía (`elev_mean`, `elev_std`, `slope_mean`) | Relieve y pendiente real por cuadrante |
| **Open-Meteo Archive API** | Clima diario (`temp_max`, `rh_mean`, `radiation`) | Condiciones meteorológicas de cada fecha |

### Cobertura y certificación de calidad (ETL)

* **Total de muestras finales:** **`5,368`** cuadrantes limpios (`93.19 %` de retención tras filtrar nubes reales `qa_pixel` y bordes orbitales)
* **Integridad:** `0` valores nulos, `0` infinitos, `0` duplicados, `0` `NaN` en el tensor de imágenes `(5368, 5, 64, 64)`
* **Distribución por ciudad:** CDMX (`1,717`) · Monterrey (`1,621`) · Puebla (`892`) · Mexicali (`573`) · Guadalajara (`565`)

![Auditoría de escenas crudas y máscara real de nubes](05_resultados/figuras_etl/01_auditoria_cruda_y_mascara_nubes.png)

![Antes y después de calibración radiométrica y térmica](05_resultados/figuras_etl/02_antes_despues_calibracion_imagenes.png)

---

## 2. Diagnóstico: ¿Por qué fallan los modelos clásicos?

Antes de entrenar redes neuronales, auditamos el espacio de datos crudo ([01_Diagnostico_No_Linealidad.ipynb](04_entrenamiento/01_Diagnostico_No_Linealidad.ipynb)):

1. **Violación formal de supuestos lineales (`OLS`):** pruebas de **Jarque-Bera** (no normalidad y colas pesadas), **Breusch-Pagan** (heterocedasticidad), **Ramsey RESET** (no linealidad estructural) y **Distancia de Cook** (alta presencia de *outliers* térmicos reales: zonas industriales, techos metálicos, cuerpos de agua y parcelas irrigadas en Mexicali).
2. **Estructura no separable en el espacio crudo:** ni los datos tabulares ni las imágenes crudas en `PCA 3D` o `t-SNE 2D` ordenan la anomalía térmica `ΔT °C`, porque el calor depende de la **textura espacial no lineal** (combinación local de asfalto, techos, parques, agua y relieve).

![Auditoría formal de OLS y detección de outliers](05_resultados/figuras_diagnostico/02_auditoria_formal_ols_outliers.png)

![Proyección PCA 3D y t-SNE 2D en el espacio crudo](05_resultados/figuras_diagnostico/03_pca3d_tsne_espacio_crudo.png)

---

## 3. Diseño Experimental Sin Fuga Espacial y Arquitectura

Para evitar que los modelos memoricen cuadrantes vecinos, dividimos cada ciudad en una cuadrícula de **bloques espaciales `4 × 4`** (`GroupShuffleSplit`), garantizando **0 % de fuga espacial** entre `Train`, `Validación Espacial` y `Test` (`n = 1,391` cuadrantes en zonas completamente nunca vistas).

![Partición espacial por bloques sin fuga de datos](05_resultados/figuras_modelos/01_particion_espacial_sin_fuga.png)

### Evolución de la arquitectura multimodal
* **CNN + MLP Básica (`0.11 MB`):** 3 bloques convolucionales sobre las 5 bandas crudas + MLP de 4 variables climáticas/topográficas, comparando pérdida `MSE` vs. pérdida robusta `Huber`.
* **CNN + MLP Optimizada (`0.96 MB`, guiada por análisis de residuos):**
  * **Entrada visual de 7 canales (`64 × 64`):** 5 bandas satelitales + **`NDVI`** (vegetación/cultivos fríos) y **`NDBI`** (asfalto/urbanización caliente) calculados píxel a píxel.
  * **Rama tabular ampliada (`8` variables):** elevación, rugosidad (`elev_std`), pendiente (`slope_mean`), clima y estacionalidad (`doy_sin`, `doy_cos`).
  * **Arquitectura:** 4 etapas residuales (`16 → 32 → 64 → 96`) + **doble pooling (`AvgPool + MaxPool`)** + `Dropout` + aumentación con rotaciones `90°` + búsqueda de `δ` de `HuberLoss` y *Early Stopping* sobre Validación Espacial.

---

## 4. Resultados Principales (Test Espacial Nunca Visto)

### Comparativa global de los 6 modelos (`n = 1,391`)

| Modelo | `R²` | `RMSE (°C)` | `MAE (°C)` | `P95 Err (°C)` | `MAE Outliers (°C)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. OLS (Lineal) | `-0.215` | `1.91` | `1.31` | `3.74` | `4.08` |
| 2. Huber (Robusta clásica) | `-0.014` | `1.75` | `1.15` | `3.18` | `3.99` |
| 3. Random Forest | `-0.493` | `2.12` | `1.48` | `4.07` | `3.62` |
| 4. CNN + MLP Básica (MSE) | `0.648` | `1.03` | `0.75` | `2.03` | `1.44` |
| 5. CNN + MLP Básica (Huber) | `0.637` | `1.04` | `0.76` | `2.08` | `1.51` |
| **6. CNN + MLP Optimizada (Huber `δ = 1.2`)** | **`0.647`** | **`1.03`** | **`0.75`** | **`2.16`** | **`1.32`** |

> Los modelos clásicos obtienen **`R² < 0`** en bloques espaciales no vistos porque carecen de información visual espacial; las arquitecturas multimodales profundas saltan a **`R² ≈ 0.65`** y reducen el error casi a la mitad.

![Evaluación de los modelos en zonas nunca vistas y galería de predicciones](05_resultados/figuras_modelos/06_real_vs_predicho_y_galeria_test.png)

### Prueba de estrés de robustez (`5 %` de *outliers* térmicos `±25 °C` en Train)

Para validar por qué usar **pérdida robusta `Huber`** en lugar de `MSE`, contaminamos el `5 %` de las etiquetas de entrenamiento con picos extremos (`±25 °C`, simulando fallos de sensor o nubes no filtradas) y evaluamos sobre el mismo `Test` limpio:

| Escenario | Pérdida | `R²` | `RMSE (°C)` | `MAE (°C)` | Comportamiento |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Datos limpios (`0 %` ruido) | `MSE` | `0.648` | `1.03` | `0.75` | Buen ajuste sin anomalías extremas |
| Datos limpios (`0 %` ruido) | `Huber` | `0.637` | `1.04` | `0.76` | Desempeño equivalente |
| **Estrés (`5 %` outliers `±25 °C`)** | `MSE` | `0.567` | `1.14` | `0.81` | **Se degrada fuertemente (`-0.081` en `R²`)** |
| **Estrés (`5 %` outliers `±25 °C`)** | **`Huber`** | **`0.646`** | **`1.03`** | **`0.74`** | **Prácticamente inmune a los outliers** |

![Prueba de estrés con 5 por ciento de outliers extremos: MSE vs Huber](05_resultados/figuras_modelos/03_prueba_estres_robustez_5pct_outliers.png)

### Representación aprendida: Antes vs. Después (`t-SNE` y `PCA 3D`)

Mientras las entradas crudas no mostraban gradiente térmico, el espacio latente aprendido por la red multimodal organiza suavemente los cuadrantes desde zonas frías hasta islas de calor extremas:

![Espacio latente antes vs después del aprendizaje profundo multimodal](05_resultados/figuras_modelos/05_antes_vs_despues_tsne_pca3d.png)

---

## 5. Análisis de Residuos, Optimización de `δ` y Convergencia

El análisis de residuos del modelo base reveló sesgo en los extremos y mayor error en ciudades con relieve complejo (**Monterrey** y **Mexicali**). La optimización guiada ([03_Analisis_Residuos_y_Optimizacion.ipynb](04_entrenamiento/03_Analisis_Residuos_y_Optimizacion.ipynb)) confirmó:

* **Óptimo claro en `δ = 1.2`:** la curva de validación espacial forma una **U limpia** (`δ ∈ {0.25, 0.50, 0.80, 1.20, 1.60}`).
* **Techo de generalización comprobado:** entrenando hasta `55` épocas con *Early Stopping*, `MAE Train` bajó hasta `0.51 °C` mientras `MAE Validación Espacial` alcanzó su mínimo en la **época `33` (`0.678 °C`)** y se detuvo en la época `47`, evidenciando el límite físico de la resolución térmica de Landsat (`100 m` nativos vs. `10 m` de Sentinel-2).
* **Mejora enfocada en los casos difíciles:** redujo el **`MAE` en outliers de `1.51 °C` a `1.32 °C` (`-12.5 %`)**, mejoró en **4 de las 5 ciudades** y corrigió los **4 peores errores** reales en Monterrey.

![Búsqueda de delta Huber y convergencia con Early Stopping](05_resultados/figuras_optimizacion/02_busqueda_hiperparametro_delta_huber.png)

![Comparativa final y mejora ciudad por ciudad](05_resultados/figuras_optimizacion/03_comparativa_final_base_vs_optimizado.png)

![Reducción de residuos y corrección en los 4 peores casos](05_resultados/figuras_optimizacion/04_residuos_base_vs_optimizado.png)

---

## 6. Estructura del Repositorio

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
└── 05_resultados/                                         # Fase 5: métricas, pesos (.pt) y 19 figuras
    ├── metricas_modelos.csv
    ├── metricas_comparativa_final.csv
    ├── prueba_estres_robustez.csv
    ├── modelo_cnn_mlp_huber.pt
    ├── modelo_cnn_mlp_optimizado.pt
    ├── figuras_etl/
    ├── figuras_diagnostico/
    ├── figuras_modelos/
    └── figuras_optimizacion/
```

> **Nota sobre archivos pesados:** `01_descargas/raw_scenes/*.npz` (~300 MB) y `03_datos_finales/uhi_mexico_imagenes.npy` (~210 MB) están excluidos en `.gitignore` para respetar el límite de GitHub y se regeneran de forma determinista ejecutando las fases 1 y 2.

---

## 7. Cómo Reproducir el Pipeline Completo

```bash
pip install -r requirements.txt
python 01_descargas/descargar_datos_crudos.py
cd 02_preprocesado && python -m jupyter nbconvert --to notebook --execute --inplace 01_ETL_Preprocesamiento_Visual.ipynb
cd ../04_entrenamiento
python -m jupyter nbconvert --to notebook --execute --inplace 01_Diagnostico_No_Linealidad.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace 02_Entrenamiento_y_Comparativa_Modelos.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace 03_Analisis_Residuos_y_Optimizacion.ipynb
```
