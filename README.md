# Pronóstico de la demanda eléctrica del SEIN con redes neuronales
App: https://pronostico-demanda-sein-hg6p7xjahb3zrfrjfhu8ni.streamlit.app/

Proyecto final de Ciencia de Datos I (UNALM). Se pronostica la **demanda horaria del Sistema Eléctrico Interconectado Nacional (SEIN), en MW, para las próximas 24 horas**. Se comparan ocho modelos (MLP, RNN, LSTM y GRU, cada uno en enfoque univariado y multivariado) contra referencias simples y contra el pronóstico oficial del COES.

**Integrantes:** Chávez Ccorahua Fabricio  | Romero Cuenca Mary Carmen | Salas Molina César Fabrizio

## Contenido

```
├── Pronostico_Demanda_SEIN.ipynb   # cuaderno: datos, EDA, modelos, evaluación
├── app.py                          # aplicación Streamlit
├── requirements.txt
├── README.md
├── data/
│   ├── coes/                       # exportaciones del portal del COES (ver "Datos")
│   └── temperatura_lima.csv        # se descarga sola al ejecutar el cuaderno
└── artefactos/                     # lo genera el cuaderno
    ├── config.json                 # lookback, horizonte, cortes, modelos y su objetivo
    ├── escalador_demanda.joblib
    ├── escalador_diferencia.joblib
    ├── escalador_temperatura.joblib
    ├── modelos/final_*.keras       # los 8 modelos seleccionados en validación
    ├── serie_horaria_procesada.csv
    ├── metricas_test.csv
    ├── mae_por_horizonte_test.csv
    ├── predicciones_test.csv
    ├── configuraciones_validacion.csv
    └── figuras/
```

## Datos

| Variable | Fuente | Cómo obtenerla |
|---|---|---|
| Demanda ejecutada y programación diaria del SEIN (cada 30 min, MW) | COES, Portal de indicadores, *Demanda* (https://www.coes.org.pe/Portal/portalinformacion/demanda) | En la pestaña *Demanda*, elegir el rango de fechas, pulsar **Consultar** y luego **Exportar**. Guardar el o los archivos en `data/coes/`. Se usó el periodo del 01/01/2016 al 13/12/2026. |
| Temperatura horaria de Lima | Open-Meteo Historical Weather API (reanálisis ERA5, ECMWF/Copernicus) | El cuaderno la descarga solo y la guarda en `data/temperatura_lima.csv`. |
| Feriados de Perú | Librería `holidays` | Automático. |

El año 2020 se excluye de todas las ventanas de entrenamiento y evaluación por la anomalía de la cuarentena.

## Cómo reproducir

### 1. Cuaderno (recomendado en Google Colab con GPU)

1. Subir esta carpeta a Google Drive (por ejemplo, `MyDrive/Proyecto_SEIN`), con las exportaciones del COES en `data/coes/`.
2. Abrir `Pronostico_Demanda_SEIN.ipynb` en Colab y elegir **Entorno de ejecución → Cambiar tipo de entorno → GPU** (se usó una GPU L4).
3. Ejecutar la primera celda, que monta Drive y entra a la carpeta del proyecto, y después todo el cuaderno. Requiere internet para descargar la temperatura.
4. Al terminar, la carpeta `artefactos/` contiene los modelos, los escaladores y los resultados.

Los modelos ya entrenados se guardan en `artefactos/modelos/`. Si la ejecución se interrumpe, al volver a correrla se cargan en lugar de reentrenarse. Las semillas están fijadas en la sección 0.

### 2. Aplicación Streamlit (en la computadora)

```bash
pip install -r requirements.txt
streamlit run app.py
```

La app se abre en `http://localhost:8501` y lee la carpeta `artefactos/`, que debe estar junto a `app.py`. Si está en otro lugar, se indica con la variable de entorno `ARTEFACTOS`.

> **Versión de scikit-learn.** Los escaladores se guardaron con la versión de scikit-learn de Colab. Si aparece un aviso `InconsistentVersionWarning`, instala esa misma versión. Se consulta en Colab con `import sklearn; print(sklearn.__version__)`.

## Qué muestra la aplicación

- **Serie histórica:** la demanda de 2016 a 2026, con el periodo excluido y la partición entrenamiento, validación y prueba.
- **Selector de modelo:** arquitectura (MLP, RNN, LSTM, GRU) y enfoque (univariado o multivariado). Se marca el modelo recomendado, que es el de menor MAE en validación.
- **Pronóstico futuro:** las 24 horas siguientes al último dato, con fechas, en MW, junto al pronóstico ingenuo semanal. Se puede descargar en CSV.
  - Si se sube una exportación reciente del COES desde la barra lateral, la app pronostica el día real siguiente y, si el archivo la incluye, muestra también la programación diaria oficial del COES para comparar.
  - La temperatura reciente se descarga de la API de pronóstico de Open-Meteo.
- **Pronósticos de prueba:** para cualquier día del bloque de prueba, compara la demanda real con el modelo elegido, la programación del COES y el ingenuo semanal.
- **Métricas:** MAE, RMSE, MAPE y R² en prueba para los 8 modelos y las 3 referencias, el error por horizonte y las 32 configuraciones comparadas en validación.

**Supuesto sobre los predictores:** los modelos usan solo las 168 horas anteriores al origen del pronóstico. No necesitan valores futuros de temperatura ni de otras variables.

## Uso de IA generativa

_(Completar: indicar cómo se usó y confirmar que el grupo revisó y comprende el código y los resultados.)_
