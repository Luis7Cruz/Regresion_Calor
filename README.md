# Islas de Calor Urbanas en México — Regresión Profunda Robusta

Proyecto multimodal de ciencia de datos que construye, audita y modela **Islas de Calor Urbanas (`ΔT °C`)** en **5 zonas metropolitanas de México** (**CDMX, Monterrey, Guadalajara, Puebla y Mexicali**) combinando imágenes satelitales multiespectrales de **10.0 m/píxel** con datos topográficos y meteorológicos reales obtenidos de APIs públicas sin API key.

## Estructura del repositorio

```text
modelado_final/
├── PLAN_PROYECTO.md                 # Plan maestro y avance por fases
├── requirements.txt                 # Dependencias exactas de Python
├── 01_descargas/                    # Fase 1 (Extract): script y metadatos crudos
│   ├── descargar_datos_crudos.py    # Descarga 10 escenas a 10 m/px (Planetary Computer + Open-Meteo)
│   ├── raw_catalog.csv              # Auditoría de escenas satelitales descargadas
│   └── raw_weather.csv              # Clima diario histórico crudo
├── 02_preprocesado/                 # Fase 2 (Transform): ETL visual completo
│   └── 01_ETL_Preprocesamiento_Visual.ipynb
├── 03_datos_finales/                # Fase 3 (Load): dataset certificado (0 nulos, 0 duplicados)
│   ├── uhi_mexico_tabular.csv       # 5,368 muestras limpias × 31 columnas
│   ├── uhi_mexico_macro_maps.npz    # Mapas panorámicos limpios de las 5 ciudades
│   └── reporte_calidad_etl.json     # Métricas formales de certificación del ETL
├── 04_entrenamiento/                # Fase 4 (Siguiente etapa): baselines y CNN+MLP robusta
└── 05_resultados/                   # Fase 5: figuras de reporte y métricas
    └── figuras_etl/                 # 6 figuras de trazabilidad visual del ETL
```

> **Nota sobre archivos pesados:** `01_descargas/raw_scenes/*.npz` (~300 MB) y `03_datos_finales/uhi_mexico_imagenes.npy` (~210 MB) están excluidos en `.gitignore` por el límite de 100 MB de GitHub y se regeneran exactamente igual ejecutando los pasos de reproducción abajo.

## Resumen certificado del ETL (Fases 1–3)

* **Resolución nativa:** `10.0 m/píxel` exactos (Sentinel-2: 5 bandas `B02, B03, B04, B08, B11`; `64×64` píxeles = `640 m × 640 m` por cuadrante).
* **Retención limpia:** `5,760` cuadrantes candidatos → **`5,368` muestras certificadas (`93.19%`)**.
* **Integridad:** **`0` nulos**, **`0` infinitos**, **`0` duplicados**, **`0` NaN en imágenes**.
* **Distribución por ciudad:** CDMX (`1,717`), Monterrey (`1,621`), Puebla (`892`), Mexicali (`573`), Guadalajara (`565`).

### Evidencia visual del ETL

![Detección de nubes reales y calibración física](05_resultados/figuras_etl/01_auditoria_cruda_y_mascara_nubes.png)

![Anatomía de 1 muestra multimodal a 10 m/px](05_resultados/figuras_etl/05_transformacion_parche_5bandas_y_augmentation.png)

## Cómo reproducir el pipeline completo

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Fase 1: Descargar las 10 escenas crudas a 10.0 m/px (0 API keys)
python 01_descargas/descargar_datos_crudos.py

# 3. Fases 2 y 3: Ejecutar el notebook visual del ETL y regenerar 03_datos_finales/
cd 02_preprocesado
jupyter nbconvert --to notebook --execute --inplace 01_ETL_Preprocesamiento_Visual.ipynb
```
