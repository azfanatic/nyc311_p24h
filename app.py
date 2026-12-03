import json
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ==========================================================
# 1. CONFIGURACIÓN GENERAL
# ==========================================================

st.set_page_config(
    page_title="Proyecto Final - Clasificación de solicitudes",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

# Colores de texto (se usan en CSS y en las gráficas)
TEXT_DARK = "#1E293B"
TEXT_MID = "#334155"
TEXT_SOFT = "#64748B"
GRID = "#E2E8F0"


# ==========================================================
# 2. IDENTIDAD VISUAL
# ==========================================================
# Nota: el tema claro también se fuerza en .streamlit/config.toml.
# Este CSS es un respaldo para que el texto se lea aunque el
# navegador o Streamlit estén en modo oscuro.

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Poppins:wght@400;500;600;700;800&display=swap');

/* Fondo general */

.stApp {
    background-color: #FFFFFF;
}

[data-testid="stAppViewContainer"] {
    background-color: #FFFFFF;
}

[data-testid="stHeader"] {
    background-color: #FFFFFF;
}

/* Tipografía */

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

h1, h2, h3 {
    font-family: 'Poppins', sans-serif !important;
    color: #1E293B !important;
}

h1 {
    font-weight: 700 !important;
    letter-spacing: -1px;
}

h2 {
    font-weight: 600 !important;
}

h3 {
    font-weight: 600 !important;
}

/* Texto legible en cualquier tema (párrafos, listas y notas) */

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong {
    color: #334155 !important;
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: #64748B !important;
}

/* Barra lateral */

[data-testid="stSidebar"] {
    background-color: #F8FAFC;
    border-right: 1px solid #E2E8F0;
}

[data-testid="stSidebar"] h1 {
    color: #1E293B !important;
    font-size: 1.35rem;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong {
    color: #334155 !important;
}

/* Tarjetas de métricas (van después del texto general para ganarle) */

[data-testid="stMetric"] {
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 18px 20px;
}

[data-testid="stMetric"] [data-testid="stMetricLabel"],
[data-testid="stMetric"] [data-testid="stMetricLabel"] p {
    color: #64748B !important;
    font-weight: 600;
}

[data-testid="stMetric"] [data-testid="stMetricValue"],
[data-testid="stMetric"] [data-testid="stMetricValue"] div {
    color: #2563EB !important;
    font-weight: 700;
}

/* Selectores */

.stSelectbox label,
.stRadio label,
.stCheckbox label {
    color: #334155 !important;
    font-weight: 600;
}

/* Tablas */

[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 10px;
}

/* Separadores */

hr {
    border-color: #E2E8F0;
}

/* Mensajes */

[data-testid="stAlert"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. PALETA DE COLORES POR MODELO
# ==========================================================

MODEL_COLORS = {
    "regresion_logistica": "#2563EB",
    "bosque_aleatorio": "#F97316",
    "baseline_tipo_queja": "#16A34A",
    "svm_rbf": "#9333EA",
    "knn": "#E11D48",
    "baseline_estratificada": "#0891B2",
    "baseline_mayoritaria": "#64748B"
}

# Referencias sin información (azar y clase mayoritaria): sirven de piso,
# pero con ellas incluidas la escala no deja ver las diferencias entre
# los modelos competitivos.
TRIVIAL_MODELS = ["baseline_estratificada", "baseline_mayoritaria"]


def format_model(name):

    names = {
        "regresion_logistica": "Regresión logística",
        "bosque_aleatorio": "Bosque aleatorio",
        "baseline_tipo_queja": "Baseline por tipo de queja",
        "svm_rbf": "SVM (RBF)",
        "knn": "KNN",
        "baseline_estratificada": "Baseline estratificado",
        "baseline_mayoritaria": "Baseline mayoritario"
    }

    return names.get(
        name,
        name.replace("_", " ").title()
    )


MODEL_COLOR_MAP = {
    format_model(name): color
    for name, color in MODEL_COLORS.items()
}

TRIVIAL_VISIBLE = [format_model(name) for name in TRIVIAL_MODELS]


# ==========================================================
# 4. CONFIGURACIÓN DE GRÁFICAS
# ==========================================================

def style_chart(fig, height=450, grid=True):

    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(
            family="Inter, sans-serif",
            size=13,
            color=TEXT_MID
        ),
        title_font=dict(
            family="Poppins, sans-serif",
            size=18,
            color=TEXT_DARK
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(
            l=25,
            r=25,
            t=65,
            b=40
        ),
        legend=dict(
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor=GRID,
            borderwidth=0,
            font=dict(color=TEXT_MID, size=13),
            title_font=dict(color=TEXT_MID)
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            font_family="Inter",
            font_color=TEXT_DARK
        )
    )

    # Texto de ejes explícito: así no depende del tema de Streamlit
    axis_style = dict(
        showgrid=grid,
        gridcolor=GRID,
        zeroline=False,
        tickfont=dict(color=TEXT_MID, size=12),
        title_font=dict(color=TEXT_MID, size=13),
        linecolor=GRID
    )

    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)

    return fig


def show_chart(fig, height=450, grid=True):
    """Dibuja la gráfica con el tema de Plotly (theme=None) para que
    Streamlit no sobrescriba los colores de texto."""

    st.plotly_chart(
        style_chart(fig, height, grid),
        use_container_width=True,
        theme=None
    )


def show_df(data, **kwargs):

    st.dataframe(
        data,
        use_container_width=True,
        **kwargs
    )


def padded_range(values, min_pad=0.01, upper=1.0):
    """Rango del eje ajustado a los datos, con un margen."""

    low = float(min(values))
    high = float(max(values))

    pad = max((high - low) * 0.25, min_pad)

    return [low - pad, min(high + pad, upper)]


def dot_chart(
    data,
    value_col,
    err_col=None,
    x_range=None,
    title="",
    axis_title="",
    height=450
):
    """Gráfica de puntos (con barras de error opcionales).

    A diferencia de las barras, un eje recortado no distorsiona
    la lectura: se compara la posición del punto, no su longitud.
    """

    data = data.sort_values(value_col, ascending=True)
    order = data["Modelo visible"].tolist()

    fig = go.Figure()

    for _, row in data.iterrows():

        name = row["Modelo visible"]
        color = MODEL_COLOR_MAP.get(name, "#2563EB")

        trace = dict(
            x=[row[value_col]],
            y=[name],
            mode="markers+text",
            name=name,
            showlegend=False,
            marker=dict(
                size=15,
                color=color,
                line=dict(width=2, color="#FFFFFF")
            ),
            text=[f"{row[value_col]:.3f}"],
            textposition="top center",
            textfont=dict(color=TEXT_DARK, size=12),
            hovertemplate="%{y}<br>%{x:.4f}<extra></extra>"
        )

        if err_col is not None:

            trace["error_x"] = dict(
                type="data",
                array=[row[err_col]],
                visible=True,
                color=color,
                thickness=2.5,
                width=6
            )

        fig.add_trace(go.Scatter(**trace))

    fig.update_layout(
        title=title,
        xaxis_title=axis_title,
        showlegend=False
    )

    fig.update_yaxes(
        categoryorder="array",
        categoryarray=order
    )

    if x_range is not None:
        fig.update_xaxes(range=x_range)

    return fig


def metric_range(frame, value_col, err_col=None, min_pad=0.005):
    """Rango del eje que incluye valor ± desviación."""

    values = frame[value_col]

    if err_col is not None:

        values = pd.concat([
            frame[value_col] - frame[err_col],
            frame[value_col] + frame[err_col]
        ])

    return padded_range(values, min_pad=min_pad)


def pretty_table(frame):

    columns = [
        "Modelo visible",
        "ROC-AUC",
        "ROC-AUC std",
        "f1_macro (media)",
        "balanced_accuracy (media)",
        "precision (media)",
        "recall (media)",
        "accuracy (media)"
    ]

    table = frame[columns].sort_values(
        "ROC-AUC",
        ascending=False
    ).rename(columns={
        "Modelo visible": "Modelo",
        "ROC-AUC std": "ROC-AUC ± std",
        "f1_macro (media)": "F1 macro",
        "balanced_accuracy (media)": "Balanced accuracy",
        "precision (media)": "Precision",
        "recall (media)": "Recall",
        "accuracy (media)": "Accuracy"
    })

    return table.round(3)


# ==========================================================
# 5. CARGA DE DATOS
# ==========================================================

@st.cache_data
def load_data():

    comparison = pd.read_csv(
        RESULTS_DIR / "model_comparison.csv"
    )

    grid = pd.read_csv(
        RESULTS_DIR / "grid_results.csv"
    )

    with open(
        RESULTS_DIR / "chosen_model.json",
        "r",
        encoding="utf-8"
    ) as file:

        chosen = json.load(file)

    with open(
        RESULTS_DIR / "data_summary.json",
        "r",
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    return comparison, grid, chosen, summary


@st.cache_data
def load_folds():

    path = RESULTS_DIR / "folds.csv"

    if path.exists():
        return pd.read_csv(path)

    return None


try:

    comparison, grid, chosen, summary = load_data()

except Exception as error:

    st.error(
        f"No fue posible cargar los archivos del proyecto: {error}"
    )

    st.stop()


# ==========================================================
# 6. PREPARACIÓN DE DATOS
# ==========================================================

def extract_roc_mean(value):

    match = re.search(
        r"(\d+\.\d+)",
        str(value)
    )

    return float(match.group(1)) if match else None


def extract_roc_std(value):

    match = re.search(
        r"±\s*(\d+\.\d+)",
        str(value)
    )

    return float(match.group(1)) if match else 0


comparison["ROC-AUC"] = comparison[
    "roc_auc media ± std"
].apply(extract_roc_mean)

comparison["ROC-AUC std"] = comparison[
    "roc_auc media ± std"
].apply(extract_roc_std)

comparison["Modelo visible"] = comparison[
    "Modelo"
].apply(format_model)

is_reference = comparison["Modelo"].str.startswith("baseline")
is_trivial = comparison["Modelo"].isin(TRIVIAL_MODELS)

n_references = int(is_reference.sum())
n_models = int((~is_reference).sum())

# Modelos y referencias con información real (sin azar ni mayoritaria)
competitive = comparison[~is_trivial].copy()


# ==========================================================
# 7. NAVEGACIÓN LATERAL
# ==========================================================

st.sidebar.title("Proyecto Final")

st.sidebar.markdown(
    """
    **Clasificación de solicitudes**

    Evaluación de modelos de Machine Learning
    """
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navegación",
    [
        "Resumen general",
        "Modelos individuales",
        "Comparación de modelos",
        "Validación temporal",
        "Modelo final"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    **Información del proyecto**

    Dataset: NYC 311

    Objetivo: Clasificar si una solicitud
    se cerrará en menos de 24 horas.

    Evaluación: Validación temporal y
    conjunto de prueba.
    """
)

st.sidebar.divider()

st.sidebar.caption(
    "Dashboard de Machine Learning"
)


# ==========================================================
# 8. RESUMEN GENERAL
# ==========================================================

if page == "Resumen general":

    st.title(
        "Proyecto Final - Clasificación de solicitudes"
    )

    st.markdown(
        """
        Análisis y comparación de modelos de Machine Learning
        para la clasificación de solicitudes NYC 311.
        """
    )

    st.divider()

    test_metrics = chosen["metricas_prueba"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Modelos evaluados",
        f"{n_models} + {n_references} ref."
    )

    col2.metric(
        "ROC-AUC en validación",
        f'{chosen["roc_auc_validacion_media"]:.3f}'
    )

    col3.metric(
        "Accuracy de prueba",
        f'{test_metrics["accuracy"]:.3f}'
    )

    col4.metric(
        "F1 Macro de prueba",
        f'{test_metrics["f1_macro"]:.3f}'
    )

    st.divider()

    st.subheader("Rendimiento de los modelos")

    tab_full, tab_zoom = st.tabs([
        "Vista completa",
        "Zoom entre modelos competitivos"
    ])

    with tab_full:

        fig = dot_chart(
            comparison,
            "ROC-AUC",
            err_col="ROC-AUC std",
            x_range=[0.45, 1.0],
            title="ROC-AUC medio por modelo (± desviación entre cortes)",
            axis_title="ROC-AUC"
        )

        show_chart(fig, 480)

        st.caption(
            "Las referencias sin información (azar y clase mayoritaria) "
            "quedan en 0.50. Todos los demás modelos se agrupan arriba."
        )

    with tab_zoom:

        fig = dot_chart(
            competitive,
            "ROC-AUC",
            err_col="ROC-AUC std",
            x_range=metric_range(
                competitive,
                "ROC-AUC",
                "ROC-AUC std"
            ),
            title="ROC-AUC medio entre modelos competitivos (eje ampliado)",
            axis_title="ROC-AUC"
        )

        show_chart(fig, 420)

        st.caption(
            "El eje está recortado para ver las diferencias. Las barras "
            "muestran ± 1 desviación estándar entre los 3 cortes: cuando "
            "se traslapan, la diferencia no es distinguible del ruido."
        )

    st.subheader("Resumen comparativo")

    show_df(
        pretty_table(comparison),
        hide_index=True
    )

    st.divider()

    st.subheader("Información del conjunto de datos")

    st.json(summary)


# ==========================================================
# 9. MODELOS INDIVIDUALES
# ==========================================================

elif page == "Modelos individuales":

    st.title("Análisis individual de modelos")

    selected_model = st.selectbox(
        "Selecciona un modelo",
        comparison["Modelo"].tolist(),
        format_func=format_model
    )

    model = comparison[
        comparison["Modelo"] == selected_model
    ].iloc[0]

    model_color = MODEL_COLORS.get(
        selected_model,
        "#2563EB"
    )

    st.divider()

    st.subheader(format_model(selected_model))

    st.caption(
        f'Configuración: {model["Configuración"]}'
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "ROC-AUC",
        f'{model["ROC-AUC"]:.4f}'
    )

    col2.metric(
        "F1 Macro",
        f'{model["f1_macro (media)"]:.4f}'
    )

    col3.metric(
        "Accuracy",
        f'{model["accuracy (media)"]:.4f}'
    )

    st.divider()

    st.subheader("Métricas del modelo")

    metrics = pd.DataFrame({
        "Métrica": [
            "ROC-AUC",
            "F1 Macro",
            "Balanced Accuracy",
            "Precision",
            "Recall",
            "Accuracy"
        ],

        "Valor": [
            model["ROC-AUC"],
            model["f1_macro (media)"],
            model["balanced_accuracy (media)"],
            model["precision (media)"],
            model["recall (media)"],
            model["accuracy (media)"]
        ]
    })

    fig = px.bar(
        metrics,
        x="Métrica",
        y="Valor",
        text="Valor",
        title="Rendimiento del modelo (media de los 3 cortes)",
        color_discrete_sequence=[model_color]
    )

    fig.update_traces(
        texttemplate="%{text:.3f}",
        textposition="outside",
        textfont=dict(color=TEXT_DARK, size=13)
    )

    fig.update_layout(
        showlegend=False,
        yaxis_range=[0, 1.12]
    )

    show_chart(fig)

    st.subheader("ROC-AUC por corte temporal")

    cuts = pd.DataFrame({
        "Corte": [
            "Corte 1",
            "Corte 2",
            "Corte 3"
        ],

        "ROC-AUC": [
            model["roc_auc corte 1"],
            model["roc_auc corte 2"],
            model["roc_auc corte 3"]
        ]
    })

    fig = px.line(
        cuts,
        x="Corte",
        y="ROC-AUC",
        markers=True,
        text="ROC-AUC",
        title="Estabilidad temporal del modelo",
        color_discrete_sequence=[model_color]
    )

    fig.update_traces(
        texttemplate="%{text:.3f}",
        textposition="top center",
        textfont=dict(color=TEXT_DARK, size=13),
        line=dict(width=3),
        marker=dict(size=10)
    )

    fig.update_layout(
        showlegend=False,
        yaxis_range=padded_range(cuts["ROC-AUC"], min_pad=0.02)
    )

    show_chart(fig)

    st.caption(
        "El eje vertical está ajustado al rango de los valores "
        "para que se vean las diferencias entre cortes."
    )


# ==========================================================
# 10. COMPARACIÓN DE MODELOS
# ==========================================================

elif page == "Comparación de modelos":

    st.title("Comparación de modelos")

    st.markdown(
        """
        Comparación del rendimiento de los diferentes
        algoritmos utilizando las métricas de evaluación.
        """
    )

    st.divider()

    metric_options = {
        "ROC-AUC": "ROC-AUC",
        "F1 Macro": "f1_macro (media)",
        "Balanced Accuracy": "balanced_accuracy (media)",
        "Precision": "precision (media)",
        "Recall": "recall (media)",
        "Accuracy": "accuracy (media)"
    }

    selected_metric = st.selectbox(
        "Selecciona la métrica que deseas comparar",
        list(metric_options.keys())
    )

    zoom = st.checkbox(
        "Ampliar la escala (oculta las referencias sin información)",
        value=True
    )

    metric_column = metric_options[selected_metric]

    error_column = (
        "ROC-AUC std" if selected_metric == "ROC-AUC" else None
    )

    plot_data = comparison if not zoom else competitive

    if zoom:
        x_range = metric_range(
            plot_data,
            metric_column,
            error_column
        )
    else:
        x_range = [0, 1.05]

    fig = dot_chart(
        plot_data,
        metric_column,
        err_col=error_column,
        x_range=x_range,
        title=f"Comparación de {selected_metric}",
        axis_title=selected_metric
    )

    show_chart(fig, 480)

    if zoom:

        st.caption(
            "Eje ampliado: se muestran solo los modelos competitivos. "
            "Desactiva la casilla para ver también el azar y la clase "
            "mayoritaria."
        )

    if error_column is not None:

        st.caption(
            "Las barras de error son ± 1 desviación estándar entre "
            "los 3 cortes."
        )

    st.divider()

    st.subheader("Tabla comparativa")

    show_df(
        pretty_table(comparison),
        hide_index=True
    )

    st.divider()

    st.subheader("Relación entre Precision y Recall")

    pr_data = plot_data

    fig = px.scatter(
        pr_data,
        x="precision (media)",
        y="recall (media)",
        color="Modelo visible",
        color_discrete_map=MODEL_COLOR_MAP,
        hover_name="Modelo visible",
        title="Precision vs Recall",
        labels={
            "precision (media)": "Precision",
            "recall (media)": "Recall",
            "Modelo visible": "Modelo"
        }
    )

    fig.update_traces(
        marker=dict(
            size=16,
            opacity=0.9,
            line=dict(width=2, color="#FFFFFF")
        )
    )

    if zoom:

        fig.update_layout(
            xaxis_range=padded_range(
                pr_data["precision (media)"],
                min_pad=0.01
            ),
            yaxis_range=padded_range(
                pr_data["recall (media)"],
                min_pad=0.01
            )
        )

    else:

        fig.update_layout(
            xaxis_range=[0, 1.05],
            yaxis_range=[0, 1.05]
        )

    show_chart(fig, 500)


# ==========================================================
# 11. VALIDACIÓN TEMPORAL
# ==========================================================

elif page == "Validación temporal":

    st.title("Validación temporal")

    st.markdown(
        """
        Análisis del comportamiento de los modelos
        durante los tres cortes temporales de validación.
        """
    )

    st.divider()

    folds = load_folds()

    if folds is not None:

        st.subheader("Cortes temporales")

        st.markdown(
            """
            Cada corte entrena con una ventana de 14 días, deja un día
            de hueco (para que todas las etiquetas ya se conozcan) y
            evalúa en los 3 días siguientes. La última fila es el bloque
            de prueba final, que no participa en la selección.
            """
        )

        show_df(
            folds,
            hide_index=True
        )

        st.divider()

    temporal_data = comparison[
        [
            "Modelo visible",
            "roc_auc corte 1",
            "roc_auc corte 2",
            "roc_auc corte 3"
        ]
    ].melt(
        id_vars="Modelo visible",
        var_name="Corte",
        value_name="ROC-AUC"
    )

    temporal_data["Corte"] = temporal_data[
        "Corte"
    ].replace({
        "roc_auc corte 1": "Corte 1",
        "roc_auc corte 2": "Corte 2",
        "roc_auc corte 3": "Corte 3"
    })

    def temporal_chart(frame, title, y_range):

        fig = px.line(
            frame,
            x="Corte",
            y="ROC-AUC",
            color="Modelo visible",
            color_discrete_map=MODEL_COLOR_MAP,
            markers=True,
            title=title,
            labels={"Modelo visible": "Modelo"}
        )

        fig.update_traces(
            line=dict(width=3),
            marker=dict(size=9)
        )

        # Las referencias van punteadas para distinguirlas de los modelos
        for trace in fig.data:

            if str(trace.name).startswith("Baseline"):
                trace.line.dash = "dash"

        fig.update_layout(
            yaxis_range=y_range,
            hovermode="x unified"
        )

        return fig

    st.subheader("ROC-AUC por corte")

    tab_full, tab_zoom = st.tabs([
        "Todos los modelos",
        "Zoom entre modelos competitivos"
    ])

    with tab_full:

        show_chart(
            temporal_chart(
                temporal_data,
                "ROC-AUC por modelo y corte temporal",
                [0.45, 1.0]
            ),
            520
        )

    with tab_zoom:

        zoom_data = temporal_data[
            ~temporal_data["Modelo visible"].isin(TRIVIAL_VISIBLE)
        ]

        show_chart(
            temporal_chart(
                zoom_data,
                "ROC-AUC entre modelos competitivos (eje ampliado)",
                padded_range(zoom_data["ROC-AUC"], min_pad=0.005)
            ),
            520
        )

        st.caption(
            "Eje ampliado. Las líneas punteadas son referencias. "
            "El corte 2 evalúa del 19 al 21 de enero, e incluye el "
            "feriado del 20 de enero."
        )

    st.divider()

    st.subheader("Resultados por corte")

    temporal_table = temporal_data.pivot(
        index="Modelo visible",
        columns="Corte",
        values="ROC-AUC"
    ).round(3)

    temporal_table.index.name = "Modelo"

    show_df(temporal_table)

    st.divider()

    st.subheader("Evaluación de hiperparámetros")

    st.markdown(
        """
        Resultados de las distintas configuraciones
        evaluadas durante el proceso de experimentación.
        """
    )

    show_df(
        grid,
        hide_index=True
    )


# ==========================================================
# 12. MODELO FINAL
# ==========================================================

elif page == "Modelo final":

    st.title("Evaluación del modelo final")

    st.success(
        f'Modelo seleccionado: {format_model(chosen["modelo"])}'
    )

    st.markdown(
        f"""
        ROC-AUC medio de validación:
        **{chosen["roc_auc_validacion_media"]:.4f}**
        """
    )

    final_metrics = chosen["metricas_prueba"]

    st.divider()

    st.subheader("Métricas del conjunto de prueba")

    final_names = [
        ("ROC-AUC", "roc_auc"),
        ("Average Precision", "average_precision"),
        ("F1 Macro", "f1_macro"),
        ("Balanced Accuracy", "balanced_accuracy"),
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1", "f1")
    ]

    for row_start in range(0, len(final_names), 4):

        cols = st.columns(4)

        for index, (label, key) in enumerate(
            final_names[row_start:row_start + 4]
        ):

            cols[index].metric(
                label,
                f'{final_metrics[key]:.4f}'
            )

    st.divider()

    st.subheader("Matriz de confusión")

    matrix = chosen[
        "matriz_confusion_[[TN,FP],[FN,TP]]"
    ]

    tn, fp = matrix[0]
    fn, tp = matrix[1]

    slow = "≥ 24 h (cierre lento)"
    fast = "< 24 h (cierre rápido)"

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=[f"Predicho {slow}", f"Predicho {fast}"],
            y=[f"Real {slow}", f"Real {fast}"],
            text=[
                [f"TN: {tn:,}", f"FP: {fp:,}"],
                [f"FN: {fn:,}", f"TP: {tp:,}"]
            ],
            texttemplate="%{text}",
            textfont=dict(
                size=19,
                family="Inter",
                color="#0F172A"
            ),
            # Colores claros para que el texto oscuro se lea en todas las celdas
            colorscale=[
                [0, "#EFF6FF"],
                [1, "#60A5FA"]
            ],
            showscale=False,
            hovertemplate=(
                "%{y}<br>%{x}<br>Solicitudes: %{z:,}<extra></extra>"
            )
        )
    )

    fig.update_layout(
        title="Matriz de confusión - Conjunto de prueba",
        xaxis_title="Predicción del modelo",
        yaxis_title="Clase real"
    )

    # Plotly dibuja la primera fila abajo; se invierte para que
    # los verdaderos negativos queden arriba a la izquierda.
    fig.update_yaxes(autorange="reversed")

    show_chart(fig, 500, grid=False)

    st.markdown(
        f"""
        **Cómo leer la matriz** (la clase positiva es
        "se cierra en menos de 24 horas")

        - **TN ({tn:,}):** predijo cierre lento y fue lento.
        - **FP ({fp:,}):** predijo cierre rápido, pero tardó 24 horas o más.
          Es la promesa incumplida, el error que consideramos más costoso.
        - **FN ({fn:,}):** predijo cierre lento, pero se cerró antes de
          24 horas. Es una falsa alarma.
        - **TP ({tp:,}):** predijo cierre rápido y fue rápido.
        """
    )

    st.divider()

    st.subheader("Configuración del modelo seleccionado")

    st.json({
        "Modelo": chosen["modelo"],
        "Hiperparámetros": json.loads(
            chosen["hiperparametros"]
        )
    })


# ==========================================================
# 13. PIE DE PÁGINA
# ==========================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align: center;
        color: #94A3B8;
        font-size: 12px;
        padding: 10px;
        font-family: Inter, sans-serif;
    ">
        Proyecto Final - Clasificación de solicitudes
        <br>
        Dashboard de evaluación de modelos de Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)