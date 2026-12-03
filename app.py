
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


# ==========================================================
# 2. IDENTIDAD VISUAL
# ==========================================================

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

/* Barra lateral */

[data-testid="stSidebar"] {
    background-color: #F8FAFC;
    border-right: 1px solid #E2E8F0;
}

[data-testid="stSidebar"] h1 {
    color: #1E293B !important;
    font-size: 1.35rem;
}

/* Tarjetas de métricas */

[data-testid="stMetric"] {
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 18px 20px;
}

[data-testid="stMetricLabel"] {
    color: #64748B;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #2563EB;
    font-weight: 700;
}

/* Selectores */

.stSelectbox label,
.stRadio label {
    color: #334155;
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


# ==========================================================
# 4. CONFIGURACIÓN DE GRÁFICAS
# ==========================================================

def style_chart(fig, height=450):

    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(
            family="Inter, sans-serif",
            size=12,
            color="#334155"
        ),
        title_font=dict(
            family="Poppins, sans-serif",
            size=18,
            color="#1E293B"
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(
            l=25,
            r=25,
            t=65,
            b=35
        ),
        legend=dict(
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="#E2E8F0",
            borderwidth=0
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            font_family="Inter"
        )
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="#E2E8F0",
        zeroline=False
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#E2E8F0",
        zeroline=False
    )

    return fig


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

    best_model = comparison.loc[
        comparison["ROC-AUC"].idxmax()
    ]

    test_metrics = chosen["metricas_prueba"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Modelos evaluados",
        len(comparison)
    )

    col2.metric(
        "Mejor ROC-AUC",
        f'{best_model["ROC-AUC"]:.3f}'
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

    chart_data = comparison.sort_values(
        "ROC-AUC",
        ascending=True
    )

    fig = px.bar(
        chart_data,
        x="ROC-AUC",
        y="Modelo visible",
        color="Modelo visible",
        color_discrete_map=MODEL_COLOR_MAP,
        text="ROC-AUC",
        orientation="h",
        title="ROC-AUC medio por modelo"
    )

    fig.update_traces(
        texttemplate="%{text:.3f}",
        textposition="outside"
    )

    fig.update_layout(
        showlegend=False,
        xaxis_range=[0, 1.08]
    )

    st.plotly_chart(
        style_chart(fig, 480),
        use_container_width=True
    )

    st.subheader("Resumen comparativo")

    overview = comparison[
        [
            "Modelo visible",
            "ROC-AUC",
            "f1_macro (media)",
            "balanced_accuracy (media)",
            "precision (media)",
            "recall (media)",
            "accuracy (media)"
        ]
    ].copy()

    overview = overview.sort_values(
        "ROC-AUC",
        ascending=False
    )

    st.dataframe(
        overview,
        use_container_width=True,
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
        title="Rendimiento del modelo",
        color_discrete_sequence=[model_color]
    )

    fig.update_traces(
        texttemplate="%{text:.3f}",
        textposition="outside"
    )

    fig.update_layout(
        showlegend=False,
        yaxis_range=[0, 1.12]
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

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
        line=dict(width=3),
        marker=dict(size=10)
    )

    fig.update_layout(
        showlegend=False,
        yaxis_range=[0.45, 1]
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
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

    metric_column = metric_options[selected_metric]

    if selected_metric == "ROC-AUC":

        comparison_values = comparison["ROC-AUC"]

    else:

        comparison_values = comparison[metric_column]

    chart_data = pd.DataFrame({
        "Modelo": comparison["Modelo visible"],
        "Valor": comparison_values
    }).sort_values(
        "Valor",
        ascending=True
    )

    fig = px.bar(
        chart_data,
        x="Valor",
        y="Modelo",
        color="Modelo",
        color_discrete_map=MODEL_COLOR_MAP,
        orientation="h",
        text="Valor",
        title=f"Comparación de {selected_metric}"
    )

    fig.update_traces(
        texttemplate="%{text:.4f}",
        textposition="outside"
    )

    fig.update_layout(
        showlegend=False,
        xaxis_range=[0, 1.1]
    )

    st.plotly_chart(
        style_chart(fig, 480),
        use_container_width=True
    )

    st.divider()

    st.subheader("Tabla comparativa")

    st.dataframe(
        comparison[
            [
                "Modelo visible",
                "ROC-AUC",
                "f1_macro (media)",
                "balanced_accuracy (media)",
                "precision (media)",
                "recall (media)",
                "accuracy (media)"
            ]
        ].sort_values(
            "ROC-AUC",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Relación entre Precision y Recall")

    fig = px.scatter(
        comparison,
        x="precision (media)",
        y="recall (media)",
        color="Modelo visible",
        color_discrete_map=MODEL_COLOR_MAP,
        size="f1_macro (media)",
        hover_name="Modelo visible",
        title="Precision vs Recall",
        labels={
            "precision (media)": "Precision",
            "recall (media)": "Recall"
        }
    )

    fig.update_layout(
        xaxis_range=[0, 1],
        yaxis_range=[0, 1]
    )

    st.plotly_chart(
        style_chart(fig, 500),
        use_container_width=True
    )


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

    fig = px.line(
        temporal_data,
        x="Corte",
        y="ROC-AUC",
        color="Modelo visible",
        color_discrete_map=MODEL_COLOR_MAP,
        markers=True,
        title="ROC-AUC por modelo y corte temporal"
    )

    fig.update_traces(
        line=dict(width=3),
        marker=dict(size=9)
    )

    fig.update_layout(
        yaxis_range=[0.45, 1],
        hovermode="x unified"
    )

    st.plotly_chart(
        style_chart(fig, 550),
        use_container_width=True
    )

    st.divider()

    st.subheader("Resultados por corte")

    temporal_table = temporal_data.pivot(
        index="Modelo visible",
        columns="Corte",
        values="ROC-AUC"
    )

    st.dataframe(
        temporal_table,
        use_container_width=True
    )

    st.divider()

    st.subheader("Evaluación de hiperparámetros")

    st.markdown(
        """
        Resultados de las distintas configuraciones
        evaluadas durante el proceso de experimentación.
        """
    )

    st.dataframe(
        grid,
        use_container_width=True,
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

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=[
                "Predicción negativa",
                "Predicción positiva"
            ],
            y=[
                "Clase real negativa",
                "Clase real positiva"
            ],
            text=[
                [f"TN: {tn:,}", f"FP: {fp:,}"],
                [f"FN: {fn:,}", f"TP: {tp:,}"]
            ],
            texttemplate="%{text}",
            textfont=dict(
                size=17,
                family="Inter"
            ),
            colorscale=[
                [0, "#EFF6FF"],
                [0.5, "#93C5FD"],
                [1, "#2563EB"]
            ],
            showscale=True,
            hovertemplate=(
                "Valor: %{z}<extra></extra>"
            )
        )
    )

    fig.update_layout(
        title="Matriz de confusión - Conjunto de prueba",
        xaxis_title="Predicción",
        yaxis_title="Valor real"
    )

    st.plotly_chart(
        style_chart(fig, 500),
        use_container_width=True
    )

    st.markdown(
        f"""
        **Interpretación de la matriz de confusión**

        - Verdaderos negativos (TN): {tn:,}
        - Falsos positivos (FP): {fp:,}
        - Falsos negativos (FN): {fn:,}
        - Verdaderos positivos (TP): {tp:,}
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
