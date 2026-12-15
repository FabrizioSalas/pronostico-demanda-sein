"""
Pronóstico de la demanda eléctrica del SEIN (Perú) — aplicación Streamlit.

Lee los artefactos que genera el cuaderno Pronostico_Demanda_SEIN.ipynb (carpeta artefactos/):
modelos .keras, escaladores, config.json, serie horaria procesada y resultados de prueba.

Ejecutar:  streamlit run app.py
"""
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

def buscar_artefactos():
    """Ubica la carpeta de artefactos: acepta 'artefactos' o 'artefactos_github',
    junto a app.py o en la carpeta actual, aunque haya una subcarpeta extra al descomprimir."""
    if os.environ.get("ARTEFACTOS"):
        return Path(os.environ["ARTEFACTOS"])
    bases = [Path(__file__).resolve().parent, Path.cwd()]
    for base in bases:
        for nombre in ("artefactos", "artefactos_github"):
            carpeta = base / nombre
            if (carpeta / "config.json").exists():
                return carpeta
            if carpeta.is_dir():
                for sub in carpeta.iterdir():
                    if sub.is_dir() and (sub / "config.json").exists():
                        return sub
    return bases[0] / "artefactos"


ART = buscar_artefactos()
LAT_LIMA, LON_LIMA = -12.05, -77.05

st.set_page_config(page_title="Demanda SEIN · Pronóstico", layout="wide")


# =============================================================================
# Carga de artefactos
# =============================================================================
def ruta(nombre):
    """Devuelve el archivo tal cual o su versión comprimida (.gz) si es la que existe."""
    p = ART / nombre
    return p if p.exists() else ART / f"{nombre}.gz"


@st.cache_resource(show_spinner="Cargando configuración y escaladores…")
def cargar_artefactos():
    config = json.loads((ART / "config.json").read_text(encoding="utf-8"))
    escaladores = {
        "nivel": joblib.load(ART / "escalador_demanda.joblib"),
        "diferencia": joblib.load(ART / "escalador_diferencia.joblib"),
        "temperatura": joblib.load(ART / "escalador_temperatura.joblib"),
    }
    return config, escaladores


@st.cache_resource(show_spinner="Cargando el modelo…")
def cargar_modelo(archivo):
    import tensorflow as tf
    return tf.keras.models.load_model(ART / "modelos" / archivo)


@st.cache_data(show_spinner=False)
def cargar_resultados():
    serie = pd.read_csv(ruta("serie_horaria_procesada.csv"), parse_dates=["hora"], index_col="hora")
    metricas = pd.read_csv(ruta("metricas_test.csv"), index_col=0)
    mae_h = pd.read_csv(ruta("mae_por_horizonte_test.csv"), index_col=0)
    pred_test = pd.read_csv(ruta("predicciones_test.csv"), parse_dates=["hora_objetivo"])
    cfg_val = pd.read_csv(ruta("configuraciones_validacion.csv"))
    return serie, metricas, mae_h, pred_test, cfg_val


if not (ART / "config.json").exists():
    st.error(f"No encontré `config.json` en `{ART.resolve()}`. La carpeta `artefactos/` (o `artefactos_github/`) "
             "debe estar junto a app.py y contener config.json, los escaladores y la carpeta modelos/.")
    st.stop()

CONFIG, ESC = cargar_artefactos()
SERIE_BASE, METRICAS, MAE_H, PRED_TEST, CFG_VAL = cargar_resultados()
L, H = CONFIG["lookback"], CONFIG["horizonte"]


# =============================================================================
# Preparación de variables (misma lógica que el cuaderno)
# =============================================================================
def preparar(df):
    """Recibe una serie horaria con demanda_mw y temp_c y construye las entradas de los modelos."""
    import holidays
    df = df.copy()
    y = df["demanda_mw"].copy()
    for _ in range(4):                       # imputación solo con el pasado
        y = y.fillna(y.shift(168))
    df["demanda_imp"] = y.ffill()
    df["temp_imp"] = df["temp_c"].ffill(limit=6)   # huecos largos quedan vacíos: no se inventa temperatura
    df["dif_semanal"] = df["demanda_imp"] - df["demanda_imp"].shift(168)

    anios = range(df.index.year.min(), df.index.year.max() + 2)
    fer = pd.to_datetime(list(holidays.country_holidays("PE", years=anios).keys()))
    df["feriado"] = df.index.normalize().isin(fer).astype(float)
    df["hora_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    df["hora_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
    df["dia_sin"] = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df["dia_cos"] = np.cos(2 * np.pi * df.index.dayofweek / 7)

    # Los escaladores se ajustaron con estas mismas columnas en el cuaderno.
    df["demanda_esc"] = ESC["nivel"].transform(df[["demanda_imp"]]).ravel()
    df["dif_esc"] = ESC["diferencia"].transform(df[["dif_semanal"]]).ravel()
    df["temp_esc"] = ESC["temperatura"].transform(df[["temp_imp"]]).ravel()
    return df


def pronosticar(df, pos, info):
    """Pronóstico de las H horas siguientes al origen 'pos' (último dato observado)."""
    cols = info["columnas_entrada"]
    ventana = df[cols].iloc[pos - L + 1:pos + 1].to_numpy(dtype="float32")
    if len(ventana) < L or np.isnan(ventana).any():
        return None
    x = ventana.reshape(1, -1) if info["arquitectura"] == "MLP" else ventana[None, ...]
    salida = cargar_modelo(info["archivo"]).predict(x, verbose=0)
    pred = ESC[info["objetivo"]].inverse_transform(salida.reshape(-1, 1)).ravel()
    if info["objetivo"] == "diferencia":
        pred = pred + df["demanda_imp"].to_numpy()[pos + 1 - 168:pos + 1 - 168 + H]
    horas = pd.date_range(df.index[pos] + pd.Timedelta(hours=1), periods=H, freq="h")
    return pd.DataFrame({"Hora": horas, "Horizonte (h)": range(1, H + 1),
                         "Demanda pronosticada (MW)": pred.astype(float).round(1)})


# =============================================================================
# Lectura de nuevas exportaciones del COES (para pronosticar el día real siguiente)
# =============================================================================
def a_numero(serie):
    if pd.api.types.is_numeric_dtype(serie):
        return serie.astype(float)
    s = serie.astype(str).str.strip().str.replace(r"[\s ]", "", regex=True)
    ambos = s.str.contains(",", regex=False) & s.str.contains(".", regex=False)
    s = s.where(~ambos, s.str.replace(".", "", regex=False)).str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def leer_fechas(serie):
    s = serie.astype(str).str.strip()
    for formato in ("%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%Y/%m/%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        f = pd.to_datetime(s, format=formato, errors="coerce")
        if f.notna().mean() > 0.99:
            return f
    return pd.to_datetime(s, errors="coerce", dayfirst=True, format="mixed")


def leer_exportacion_coes(archivo):
    nombre = archivo.name.lower()
    if nombre.endswith((".xlsx", ".xls")):
        crudo = pd.read_excel(archivo, header=None, dtype=str)
    else:
        crudo = pd.read_csv(archivo, header=None, dtype=str, sep=None, engine="python", encoding="latin-1")
    fila = crudo.index[crudo.apply(lambda r: r.astype(str).str.strip().str.lower().eq("fecha").any(), axis=1)][0]
    tabla = crudo.iloc[fila + 1:].copy()
    tabla.columns = crudo.iloc[fila].astype(str).str.strip()
    col = lambda clave: next(c for c in tabla.columns if clave in c.lower())
    d = pd.DataFrame({"fecha": leer_fechas(tabla[col("fecha")]),
                      "ejecutado": a_numero(tabla[col("ejecut")]),
                      "prog_diaria": a_numero(tabla[col("diaria")])}).dropna(subset=["fecha"])
    d["hora"] = (d["fecha"] - pd.Timedelta(minutes=1)).dt.floor("h")
    horario = d.groupby("hora").agg(demanda_mw=("ejecutado", "mean"), n=("ejecutado", "count"),
                                    prog_diaria_mw=("prog_diaria", "mean"))
    horario.loc[horario["n"] < 2, "demanda_mw"] = np.nan   # horas incompletas no cuentan como observadas
    return horario.drop(columns="n")


def temperatura_reciente(desde, hasta):
    """Temperatura horaria de Lima de los últimos días (API de pronóstico de Open-Meteo, incluye días pasados)."""
    import requests
    dias = int(np.clip((pd.Timestamp.now().normalize() - desde.normalize()).days + 2, 1, 92))
    r = requests.get("https://api.open-meteo.com/v1/forecast",
                     params=dict(latitude=LAT_LIMA, longitude=LON_LIMA, hourly="temperature_2m",
                                 past_days=dias, forecast_days=2, timezone="America/Lima"), timeout=60)
    r.raise_for_status()
    h = r.json()["hourly"]
    t = pd.Series(h["temperature_2m"], index=pd.to_datetime(h["time"]), name="temp_c")
    return t.loc[desde:hasta]


# =============================================================================
# Barra lateral
# =============================================================================
st.sidebar.title("Demanda SEIN")
st.sidebar.caption("Pronóstico horario de las próximas 24 h con redes neuronales")

recomendado = CONFIG["modelo_recomendado"]
orden_arq = ["MLP", "RNN", "LSTM", "GRU"]
arq_sel = st.sidebar.selectbox("Arquitectura", orden_arq,
                               index=orden_arq.index(recomendado.split(" / ")[0]))
enf_sel = st.sidebar.radio("Enfoque", ["univariado", "multivariado"],
                           index=["univariado", "multivariado"].index(recomendado.split(" / ")[1]),
                           horizontal=True)
MODELO = f"{arq_sel} / {enf_sel}"
INFO = CONFIG["modelos"][MODELO]

st.sidebar.markdown(f"**Modelo:** {MODELO}" + ("  ⭐ recomendado" if MODELO == recomendado else ""))
st.sidebar.markdown(
    f"- Objetivo aprendido: **{'diferencia semanal' if INFO['objetivo'] == 'diferencia' else 'nivel'}**\n"
    f"- MAE en validación: **{INFO['MAE_val_MW']:.1f} MW**\n"
    f"- MAE en prueba: **{METRICAS.loc[MODELO, 'MAE']:.1f} MW**")
st.sidebar.caption("El modelo recomendado es el de menor MAE en **validación**. "
                   "La prueba solo informa su desempeño.")

st.sidebar.divider()
st.sidebar.subheader("Actualizar datos (opcional)")
st.sidebar.caption("Sube una exportación reciente del portal del COES (Demanda) para pronosticar el día "
                   "siguiente real. Debe cubrir al menos las últimas 2 semanas.")
subidos = st.sidebar.file_uploader("Exportación COES (.xlsx o .csv)", type=["xlsx", "xls", "csv"],
                                   accept_multiple_files=True)

# =============================================================================
# Datos que se usarán para el pronóstico futuro
# =============================================================================
serie = SERIE_BASE[["demanda_mw", "prog_diaria_mw", "temp_c"]].copy()
prog_futura = pd.Series(dtype=float)
aviso_datos = None

if subidos:
    try:
        nuevo = pd.concat([leer_exportacion_coes(f) for f in subidos])
        nuevo = nuevo[~nuevo.index.duplicated(keep="last")].sort_index()
        ultimo_obs = nuevo["demanda_mw"].last_valid_index()
        prog_futura = nuevo.loc[nuevo.index > ultimo_obs, "prog_diaria_mw"]
        nuevo = nuevo.loc[:ultimo_obs]
        idx = pd.date_range(serie.index.min(), ultimo_obs, freq="h")
        serie = serie.reindex(idx)
        serie.update(nuevo[["demanda_mw", "prog_diaria_mw"]])
        faltan_temp = serie["temp_c"].isna()
        if faltan_temp.any():
            try:
                t = temperatura_reciente(serie.index[faltan_temp].min(), serie.index.max())
                serie.loc[t.index.intersection(serie.index), "temp_c"] = t
            except Exception:
                aviso_datos = ("No se pudo descargar la temperatura reciente de Open-Meteo. "
                               "Los modelos multivariados pueden quedar sin pronóstico; usa uno univariado.")
        aviso_datos = aviso_datos or f"Datos actualizados con la exportación subida hasta {ultimo_obs:%d/%m/%Y %H:%M}."
    except Exception as e:
        aviso_datos = f"No se pudo leer el archivo subido ({e}). Se usan los datos del entrenamiento."
        serie = SERIE_BASE[["demanda_mw", "prog_diaria_mw", "temp_c"]].copy()

DF = preparar(serie)
POS_FINAL = len(DF) - 1


# =============================================================================
# Pestañas
# =============================================================================
st.title("Pronóstico de la demanda eléctrica del SEIN")
st.caption(f"Demanda horaria del Sistema Eléctrico Interconectado Nacional · Unidades: **MW** · "
           f"Lookback: **{L} h** · Horizonte: **{H} h**")

tab_hist, tab_fut, tab_prueba, tab_met, tab_info = st.tabs(
    ["Serie histórica", "Pronóstico futuro", "Pronósticos de prueba", "Métricas", "Supuestos y fuentes"])

# ---------------------------------------------------------------- Serie histórica
with tab_hist:
    c1, c2, c3 = st.columns(3)
    c1.metric("Periodo", f"{DF.index.min():%Y} – {DF.index.max():%Y}")
    c2.metric("Horas", f"{len(DF):,}".replace(",", " "))
    c3.metric("Último dato", f"{DF.index.max():%d/%m/%Y %H:%M}")

    vista = st.radio("Resolución", ["Promedio diario", "Horaria (últimos 60 días)"], horizontal=True)
    if vista == "Promedio diario":
        datos = DF["demanda_mw"].resample("D").mean()
    else:
        datos = DF["demanda_mw"].iloc[-24 * 60:]
    fig = go.Figure(go.Scatter(x=datos.index, y=datos.values, mode="lines", line=dict(width=1),
                               name="Demanda ejecutada"))
    fig.add_vrect(x0="2020-01-01", x1="2020-12-31", fillcolor="grey", opacity=0.15, line_width=0,
                  annotation_text="2020 excluido (cuarentena)", annotation_position="top left")
    for fecha, nombre in [(CONFIG["corte_validacion"], "inicio validación"), (CONFIG["corte_prueba"], "inicio prueba")]:
        fig.add_vline(x=pd.Timestamp(fecha), line_dash="dash", line_color="black")
        fig.add_annotation(x=pd.Timestamp(fecha), y=1, yref="paper", text=nombre, showarrow=False,
                           xanchor="left", yanchor="bottom", font=dict(size=11))
    fig.update_layout(height=420, yaxis_title="MW", margin=dict(t=40, b=20),
                      xaxis=dict(rangeslider=dict(visible=vista == "Promedio diario")))
    st.plotly_chart(fig, width="stretch")
    st.caption("Fuente: COES — Portal de indicadores, Demanda. Las líneas punteadas marcan la partición cronológica "
               "70 / 15 / 15 usada para entrenar y evaluar.")

# ---------------------------------------------------------------- Pronóstico futuro
with tab_fut:
    st.subheader("Pronóstico de las próximas 24 horas")
    st.info("Este es un **pronóstico futuro**: parte del último dato disponible y todavía no tiene valor real "
            "para compararlo. Para ver qué tan bien acierta cada modelo, revisa la pestaña *Pronósticos de prueba*.")
    if aviso_datos:
        st.caption(aviso_datos)

    futuro = pronosticar(DF, POS_FINAL, INFO)
    if futuro is None:
        st.warning("El modelo seleccionado no tiene datos completos en las últimas 168 horas "
                   "(probablemente falta temperatura). Prueba con el enfoque univariado.")
    else:
        hist = DF["demanda_mw"].iloc[-72:]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Demanda real (últimas 72 h)",
                                 line=dict(color="black")))
        fig.add_trace(go.Scatter(x=futuro["Hora"], y=futuro["Demanda pronosticada (MW)"], name=f"Pronóstico {MODELO}",
                                 mode="lines+markers", marker=dict(size=5), line=dict(color="#e45756")))
        ingenuo = DF["demanda_imp"].to_numpy()[POS_FINAL + 1 - 168:POS_FINAL + 1 - 168 + H]
        fig.add_trace(go.Scatter(x=futuro["Hora"], y=ingenuo, name="Ingenuo semanal",
                                 line=dict(dash="dot", color="grey")))
        prog = prog_futura.reindex(futuro["Hora"])
        if prog.notna().any():
            fig.add_trace(go.Scatter(x=futuro["Hora"], y=prog.values, name="Programación diaria COES",
                                     line=dict(dash="dash", color="#4c78a8")))
        fig.add_vline(x=DF.index[POS_FINAL], line_dash="dot")
        fig.update_layout(height=430, yaxis_title="MW", margin=dict(t=30, b=20), legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, width="stretch")

        d0, d1 = futuro["Hora"].iloc[0], futuro["Hora"].iloc[-1]
        c1, c2, c3 = st.columns(3)
        c1.metric("Desde", f"{d0:%d/%m/%Y %H:%M}", help=f"Hasta {d1:%d/%m/%Y %H:%M} ({H} horas)")
        c2.metric("Máximo pronosticado", f"{futuro['Demanda pronosticada (MW)'].max():,.0f} MW".replace(",", " "),
                  help=f"a las {futuro.loc[futuro['Demanda pronosticada (MW)'].idxmax(), 'Hora']:%H:%M}")
        c3.metric("Energía del día (aprox.)", f"{futuro['Demanda pronosticada (MW)'].sum() / 1000:,.1f} GWh")

        tabla = futuro.copy()
        tabla["Ingenuo semanal (MW)"] = ingenuo.round(1)
        if prog.notna().any():
            tabla["Programación COES (MW)"] = prog.round(1).values
        tabla["Hora"] = tabla["Hora"].dt.strftime("%d/%m/%Y %H:%M")
        st.dataframe(tabla, hide_index=True, width="stretch")
        st.download_button("Descargar pronóstico (CSV)", tabla.to_csv(index=False).encode("utf-8"),
                           file_name=f"pronostico_{MODELO.replace(' / ', '_')}_{d0:%Y%m%d}.csv", mime="text/csv")
        st.caption("La hora indica el inicio del intervalo: '14/12 10:00' es la demanda media entre las 10:00 y las 11:00.")

# ---------------------------------------------------------------- Pronósticos de prueba
with tab_prueba:
    st.subheader("Pronósticos sobre el periodo de prueba")
    st.info("Aquí el valor real **sí se conoce**: son los días del bloque de prueba, que los modelos nunca vieron "
            "al entrenar. Cada pronóstico se hizo con datos hasta las 23:00 del día anterior.")
    dias = pd.Series(PRED_TEST["hora_objetivo"].dt.normalize().unique()).sort_values()
    dia = st.select_slider("Día pronosticado", options=list(dias), value=dias.iloc[len(dias) // 2],
                           format_func=lambda d: pd.Timestamp(d).strftime("%d/%m/%Y"))
    del_dia = PRED_TEST[PRED_TEST["hora_objetivo"].dt.normalize() == pd.Timestamp(dia)]
    comparar = [MODELO, "Programación COES", "Ingenuo semanal"]
    fig = go.Figure()
    real = del_dia[del_dia.modelo == MODELO]
    fig.add_trace(go.Scatter(x=real["hora_objetivo"], y=real["real_mw"], name="Real", line=dict(color="black", width=3)))
    colores = {MODELO: "#e45756", "Programación COES": "#4c78a8", "Ingenuo semanal": "grey"}
    filas = []
    for m in comparar:
        p = del_dia[del_dia.modelo == m]
        fig.add_trace(go.Scatter(x=p["hora_objetivo"], y=p["pred_mw"], name=m,
                                 line=dict(color=colores[m], dash=None if m == MODELO else "dash")))
        err = (p["real_mw"] - p["pred_mw"]).abs()
        filas.append({"Modelo": m, "MAE del día (MW)": round(err.mean(), 1),
                      "MAPE del día (%)": round(100 * (err / p["real_mw"]).mean(), 2)})
    fig.update_layout(height=420, yaxis_title="MW", margin=dict(t=30, b=20), legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")

# ---------------------------------------------------------------- Métricas
with tab_met:
    st.subheader("Desempeño en el conjunto de prueba")
    st.caption(f"Prueba: desde {pd.Timestamp(CONFIG['corte_prueba']):%d/%m/%Y}. Métricas en MW sobre todos los pares "
               "(día, hora). MAE y RMSE en MW, MAPE en %.")
    tabla = METRICAS.copy()
    tabla.index.name = "Modelo / enfoque"
    st.dataframe(tabla.style.format({"MAE": "{:.1f}", "RMSE": "{:.1f}", "MAPE (%)": "{:.2f}", "R2": "{:.3f}"})
                 .highlight_min(subset=["MAE", "RMSE", "MAPE (%)"], props="background-color: #c6efce; color: #1a1a1a; font-weight: bold")
                 .apply(lambda r: ["font-weight: bold" if r.name == MODELO else "" for _ in r], axis=1),
                 width="stretch", height=36 * (len(tabla) + 1) + 3)

    st.subheader("Error por horizonte")
    st.caption("Todos los pronósticos parten a las 23:00, así que el horizonte h coincide con una hora del día: "
               "h = 1 es de 00:00 a 01:00 y h = 12 es de 11:00 a 12:00.")
    fig = go.Figure()
    for m, estilo in [(MODELO, dict(color="#e45756", width=3)), ("Programación COES", dict(color="#4c78a8", dash="dash")),
                      ("Ingenuo semanal", dict(color="grey", dash="dot"))]:
        fig.add_trace(go.Scatter(x=MAE_H.index, y=MAE_H[m], name=m, mode="lines+markers", line=estilo))
    fig.update_layout(height=380, xaxis_title="Horizonte h (horas)", yaxis_title="MAE (MW)",
                      margin=dict(t=30, b=20), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")

    with st.expander("Configuraciones comparadas en validación (32 entrenamientos)"):
        cols = ["enfoque", "arquitectura", "objetivo", "config", "capas_unidades", "dropout", "lr",
                "mejor_epoca", "parametros", "MAE_val_MW"]
        st.dataframe(CFG_VAL[[c for c in cols if c in CFG_VAL.columns]].sort_values("MAE_val_MW"),
                     hide_index=True, width="stretch")

# ---------------------------------------------------------------- Supuestos
with tab_info:
    st.subheader("Supuestos del pronóstico")
    st.markdown(f"""
- **Predictores futuros:** no se necesitan. Los modelos usan solo las **{L} horas anteriores** al origen del pronóstico:
  la demanda (o su diferencia semanal) y, en el enfoque multivariado, la temperatura de Lima, los feriados y el calendario.
  No se usan temperaturas futuras, porque no se conocerían en el momento real del pronóstico.
- **Objetivo de diferencia semanal:** cuando el modelo aprendió la diferencia, el pronóstico en MW es
  *demanda de la misma hora de la semana anterior + diferencia pronosticada*.
- **Estrategia directa multisalida:** cada modelo entrega las {H} horas de una sola vez.
- **Periodo excluido:** 2020 (cuarentena) no se usó para entrenar ni evaluar.
- **Datos nuevos:** al subir una exportación del COES, la temperatura reciente se obtiene de la API de pronóstico de
  Open-Meteo, que no es la misma fuente del entrenamiento (reanálisis ERA5). Puede haber pequeñas diferencias.
""")
    st.subheader("Fuentes")
    for k, v in CONFIG["fuentes"].items():
        st.markdown(f"- **{k.capitalize()}:** {v}")
    st.caption(f"Datos de entrenamiento: {pd.Timestamp(CONFIG['fecha_inicio']):%d/%m/%Y} – "
               f"{pd.Timestamp(CONFIG['fecha_fin']):%d/%m/%Y}.")
