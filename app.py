from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.inspection import permutation_importance

from model_pipeline import FEATURES, load_dataset, train_and_evaluate

PALETTE = {
    "burgundy": "#6B1D2F",
    "maroon": "#8E2438",
    "rose": "#C98A95",
    "dark": "#4A121F",
    "pale": "#F0E2E5",
    "cream": "#FAF7F5",
    "ink": "#2B1B1E",
    "border": "#EADDDD",
}

st.set_page_config(
    page_title="InsureSense | Purchase Intelligence",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
    :root {{ --burgundy: {PALETTE['burgundy']}; --maroon: {PALETTE['maroon']}; --ink: {PALETTE['ink']}; }}
    html, body, [class*="css"] {{ font-family: 'DM Sans', sans-serif; color: {PALETTE['ink']} !important; }}
    .stApp, [data-testid="stAppViewContainer"] {{ background: {PALETTE['cream']}; color: {PALETTE['ink']}; }}
    header[data-testid="stHeader"] {{ background: {PALETTE['cream']}; }}
    header[data-testid="stHeader"] button, header[data-testid="stHeader"] svg {{ color: {PALETTE['ink']} !important; fill: {PALETTE['ink']}; }}
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {{ background: #F3ECEE; border-right: 1px solid #E2D2D6; }}
    [data-testid="stSidebar"] * {{ color: {PALETTE['ink']}; }}
    [data-testid="stMain"] *, [data-testid="stSidebar"] * {{ color: {PALETTE['ink']}; }}
    h1, h2, h3, h4, h5, h6 {{ color: {PALETTE['ink']} !important; font-family: 'Playfair Display', Georgia, serif; }}
    p, label, small, [data-testid="stCaptionContainer"], [data-testid="stMarkdownContainer"] {{ color: {PALETTE['ink']}; }}
    .hero {{ padding: 1.15rem 0 0.6rem; }}
    .hero h1 {{ color: {PALETTE['ink']} !important; }}
    .eyebrow {{ color: {PALETTE['maroon']}; font-weight: 700; font-size: .75rem; letter-spacing: .13em; text-transform: uppercase; }}
    .metric-card {{ box-sizing: border-box; display: flex; flex-direction: column; justify-content: flex-start; background: #FFFFFF; border: 1px solid {PALETTE['border']}; border-radius: 16px; padding: 1rem 1.1rem; box-shadow: 0 5px 18px rgba(74,18,31,.07); height: 132px; overflow: hidden; }}
    .metric-label {{ color: {PALETTE['ink']}; font-size: .8rem; font-weight: 600; }}
    .metric-value {{ color: {PALETTE['burgundy']}; font-size: clamp(1.05rem, 1.45vw, 1.55rem); line-height: 1.2; font-weight: 700; margin-top: .35rem; overflow-wrap: anywhere; }}
    .metric-note {{ color: {PALETTE['ink']}; font-size: .76rem; margin-top: auto; padding-top: .2rem; }}
    .info-card {{ background: #FFFFFF; border: 1px solid {PALETTE['border']}; border-radius: 16px; padding: 1.1rem 1.2rem; height: 100%; color: {PALETTE['ink']}; }}
    .info-card p, .info-card li {{ color: {PALETTE['ink']}; }}
    .callout {{ padding: .8rem 1rem; border-radius: 12px; background: {PALETTE['pale']}; border: 1px solid {PALETTE['rose']}; color: {PALETTE['ink']}; margin: .6rem 0 1rem; }}
    .verdict {{ background: #FFFFFF; border-left: 5px solid {PALETTE['burgundy']}; border-radius: 12px; padding: 1rem 1.2rem; box-shadow: 0 4px 16px rgba(74,18,31,.06); color: {PALETTE['ink']}; }}
    div.stButton > button, div.stDownloadButton > button {{ border-radius: 10px; border: 1px solid {PALETTE['burgundy']}; color: {PALETTE['burgundy']} !important; background: #FFFFFF; font-weight: 600; }}
    div.stButton > button[kind="primary"], div.stButton > button[data-testid="stBaseButton-primary"] {{ color: #FFFFFF !important; background: {PALETTE['burgundy']}; border-color: {PALETTE['burgundy']}; }}
    div.stButton > button:hover, div.stDownloadButton > button:hover {{ color: #FFFFFF !important; background: {PALETTE['burgundy']}; border-color: {PALETTE['burgundy']}; }}
    .stTabs [data-baseweb="tab-list"] {{ display: flex; flex-wrap: nowrap; gap: .35rem; overflow-x: auto; overflow-y: hidden; border-bottom: 1px solid {PALETTE['border']}; scrollbar-width: thin; scrollbar-color: {PALETTE['rose']} transparent; }}
    .stTabs [data-baseweb="tab-list"]::-webkit-scrollbar {{ height: 4px; }}
    .stTabs [data-baseweb="tab-list"]::-webkit-scrollbar-thumb {{ background: {PALETTE['rose']}; border-radius: 4px; }}
    .stTabs [data-baseweb="tab"] {{ flex: 0 0 auto; border-radius: 9px 9px 0 0; color: {PALETTE['ink']} !important; font-weight: 600; white-space: nowrap; }}
    .stTabs [data-baseweb="tab"] p, .stTabs [data-baseweb="tab"] div {{ color: {PALETTE['ink']} !important; }}
    .stTabs [data-baseweb="tab"][aria-selected="true"], .stTabs [data-baseweb="tab"][aria-selected="true"] p {{ color: {PALETTE['burgundy']} !important; }}
    .stTabs [data-baseweb="tab-highlight"] {{ background-color: {PALETTE['burgundy']} !important; }}
    @media (max-width: 700px) {{
        .metric-card {{ height: 124px; padding: .85rem; }}
        .metric-value {{ font-size: 1.15rem; }}
        .stTabs [data-baseweb="tab"] {{ padding-left: .65rem; padding-right: .65rem; }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_data() -> pd.DataFrame:
    return load_dataset(str(Path(__file__).with_name("Social_Network_Ads.csv")))


@st.cache_resource
def get_results(data: pd.DataFrame):
    return train_and_evaluate(data)


@st.cache_data
def get_permutation_importance(model_name: str, X_test: pd.DataFrame, y_test: pd.Series, _model):
    result = permutation_importance(
        _model,
        X_test,
        y_test,
        scoring="f1",
        n_repeats=15,
        random_state=42,
        n_jobs=-1,
    )
    return pd.DataFrame(
        {"Feature": FEATURES, "Importance": result.importances_mean}
    ).sort_values("Importance", ascending=False)


def metric_card(label: str, value: str, note: str = "") -> str:
    return (
        '<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-note">{note}</div>'
        "</div>"
    )


def style_plotly_figure(figure: go.Figure) -> go.Figure:
    figure.update_layout(
        font={"family": "DM Sans, sans-serif", "color": PALETTE["ink"]},
        legend={"font": {"color": PALETTE["ink"]}},
    )
    figure.update_xaxes(
        color=PALETTE["ink"],
        title_font={"color": PALETTE["ink"]},
        tickfont={"color": PALETTE["ink"]},
        gridcolor=PALETTE["pale"],
        zerolinecolor=PALETTE["border"],
    )
    figure.update_yaxes(
        color=PALETTE["ink"],
        title_font={"color": PALETTE["ink"]},
        tickfont={"color": PALETTE["ink"]},
        gridcolor=PALETTE["pale"],
        zerolinecolor=PALETTE["border"],
    )
    return figure


data = get_data()
results = get_results(data)
metrics = results["metrics"]
optimal_name = results["optimal_model_name"]
optimal_model = results["optimal_model"]
optimal_metrics = metrics.loc[metrics["Model"] == optimal_name].iloc[0]

with st.sidebar:
    st.markdown("## ◆ InsureSense")
    st.caption("Purchase intelligence studio")
    st.markdown("---")
    st.markdown("**Dataset snapshot**")
    st.write(f"{len(data):,} customer records")
    st.write(f"{data['Purchased'].sum():,} purchases observed")
    st.write("75 / 25 stratified split")
    st.markdown("---")
    st.caption("Educational model comparison · Not financial advice")

st.markdown(
    '<div class="hero"><div class="eyebrow">Customer intelligence · Model lab</div>'
    "<h1>Bank Insurance Purchase Prediction</h1>"
    "<p>Explore customer signals, compare five classifiers, and test purchase scenarios.</p></div>",
    unsafe_allow_html=True,
)

overview_tab, comparison_tab, predictor_tab, hypothesis_tab, insights_tab = st.tabs(
    [
        "Overview & EDA",
        "Model Comparison",
        "Interactive Predictor",
        "Hypothesis Lab",
        "Insights & Case Studies",
    ]
)

with overview_tab:
    kpis = st.columns(4)
    kpis[0].markdown(metric_card("Total customers", f"{len(data):,}", "Records in the study"), unsafe_allow_html=True)
    kpis[1].markdown(
        metric_card("Purchase rate", f"{data['Purchased'].mean():.2%}", "Observed positive class"),
        unsafe_allow_html=True,
    )
    kpis[2].markdown(metric_card("Optimal model", optimal_name, "Balanced validation score"), unsafe_allow_html=True)
    kpis[3].markdown(
        metric_card("Best test accuracy", f"{metrics['Testing Accuracy'].max():.1%}", "Top held-out score"),
        unsafe_allow_html=True,
    )

    st.markdown("")
    left, right = st.columns([1.65, 1])
    with left:
        st.subheader("Customer profile")
        status_filter = st.multiselect(
            "Show purchase status",
            options=[0, 1],
            default=[0, 1],
            format_func=lambda value: "Purchased" if value == 1 else "Did not purchase",
        )
        scatter_data = data[data["Purchased"].isin(status_filter)].copy()
        scatter_data["Purchase status"] = scatter_data["Purchased"].map(
            {0: "Did not purchase", 1: "Purchased"}
        )
        scatter = px.scatter(
            scatter_data,
            x="Age",
            y="EstimatedSalary",
            color="Purchase status",
            color_discrete_map={
                "Did not purchase": PALETTE["rose"],
                "Purchased": PALETTE["burgundy"],
            },
            opacity=0.82,
            hover_data={"Age": True, "EstimatedSalary": ":,.0f", "Purchased": False},
        )
        scatter.update_traces(marker={"size": 9, "line": {"width": 0.5, "color": "white"}})
        scatter.update_layout(
            height=390,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="white",
            legend_title_text="",
            margin={"l": 8, "r": 8, "t": 12, "b": 8},
        )
        style_plotly_figure(scatter)
        st.plotly_chart(scatter, width="stretch")
    with right:
        st.subheader("Class distribution")
        class_counts = data["Purchased"].value_counts().reindex([0, 1], fill_value=0)
        distribution = go.Figure(
            go.Bar(
                x=["No purchase", "Purchased"],
                y=class_counts.values,
                marker_color=[PALETTE["rose"], PALETTE["burgundy"]],
                text=class_counts.values,
                textposition="outside",
            )
        )
        distribution.update_layout(
            height=250,
            yaxis_title="Customers",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="white",
            margin={"l": 8, "r": 8, "t": 12, "b": 8},
        )
        style_plotly_figure(distribution)
        st.plotly_chart(distribution, width="stretch")
        st.markdown("#### Summary statistics")
        summary = data[FEATURES].describe().T.rename(
            columns={"mean": "Mean", "std": "Std. dev.", "min": "Min", "max": "Max"}
        )[["Mean", "Std. dev.", "Min", "Max"]]
        st.dataframe(summary.style.format("{:,.1f}"), width="stretch")

with comparison_tab:
    st.subheader("Five tuned classifiers, one held-out test set")
    st.caption(
        "The selection score combines test accuracy, F1, cross-validation accuracy, "
        "and a penalty for the train–test accuracy gap."
    )
    comparison_columns = [
        "Model",
        "Training Accuracy",
        "Testing Accuracy",
        "Cross-Validation Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC",
        "Training Time (s)",
        "Accuracy Gap",
    ]
    display_metrics = metrics[comparison_columns].set_index("Model")

    def highlight_optimal(row):
        color = PALETTE["pale"] if row.name == optimal_name else "white"
        return [f"background-color: {color}"] * len(row)

    st.dataframe(
        display_metrics.style.apply(highlight_optimal, axis=1).format(
            {
                "Training Accuracy": "{:.1%}",
                "Testing Accuracy": "{:.1%}",
                "Cross-Validation Accuracy": "{:.1%}",
                "Precision": "{:.1%}",
                "Recall": "{:.1%}",
                "F1-Score": "{:.1%}",
                "ROC-AUC": "{:.3f}",
                "Training Time (s)": "{:.2f}",
                "Accuracy Gap": "{:.1%}",
            }
        ),
        width="stretch",
    )
    chart_metrics = metrics.melt(
        id_vars="Model",
        value_vars=["Testing Accuracy", "F1-Score", "ROC-AUC"],
        var_name="Metric",
        value_name="Score",
    )
    bars = px.bar(
        chart_metrics,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        color_discrete_map={
            "Testing Accuracy": PALETTE["burgundy"],
            "F1-Score": PALETTE["maroon"],
            "ROC-AUC": PALETTE["rose"],
        },
        title="Held-out performance by algorithm",
    )
    bars.update_layout(
        height=390,
        yaxis={"range": [0, 1]},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        legend_title_text="",
        margin={"l": 10, "r": 10, "t": 50, "b": 8},
    )
    style_plotly_figure(bars)
    st.plotly_chart(bars, width="stretch")

    matrix_model = st.selectbox("Confusion matrix model", metrics["Model"].tolist())
    matrix = metrics.loc[metrics["Model"] == matrix_model, "Confusion Matrix"].iloc[0]
    confusion_chart = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["Predicted: No", "Predicted: Yes"],
            y=["Actual: No", "Actual: Yes"],
            text=[[str(value) for value in row] for row in matrix],
            texttemplate="%{text}",
            colorscale=[[0, "#FFFFFF"], [1, PALETTE["burgundy"]]],
            showscale=False,
            hovertemplate="%{y}<br>%{x}<br>Customers: %{z}<extra></extra>",
        )
    )
    confusion_chart.update_layout(
        title=f"Confusion matrix · {matrix_model}",
        height=300,
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 8, "r": 8, "t": 50, "b": 8},
    )
    style_plotly_figure(confusion_chart)
    st.plotly_chart(confusion_chart, width="stretch")

    st.subheader("Decision boundaries")
    st.caption("Contours are estimated from each model across the observed feature range; points show test customers.")
    X_train = results["X_train"]
    X_test = results["X_test"]
    y_test = results["y_test"]
    age_values = np.linspace(data["Age"].min() - 2, data["Age"].max() + 2, 100)
    salary_values = np.linspace(data["EstimatedSalary"].min(), data["EstimatedSalary"].max(), 100)
    xx, yy = np.meshgrid(age_values, salary_values)
    mesh = pd.DataFrame({"Age": xx.ravel(), "EstimatedSalary": yy.ravel()})
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8), sharex=True, sharey=True)
    for axis, (name, model) in zip(axes, results["models"].items()):
        probabilities = model.predict_proba(mesh)[:, 1].reshape(xx.shape)
        axis.contourf(
            xx,
            yy,
            probabilities,
            levels=[0, 0.5, 1],
            colors=[PALETTE["pale"], PALETTE["rose"]],
            alpha=0.8,
        )
        axis.contour(xx, yy, probabilities, levels=[0.5], colors=[PALETTE["burgundy"]], linewidths=1.5)
        axis.scatter(
            X_test["Age"],
            X_test["EstimatedSalary"],
            c=y_test,
            cmap=plt.matplotlib.colors.ListedColormap([PALETTE["dark"], PALETTE["burgundy"]]),
            s=13,
            edgecolors="white",
            linewidths=0.25,
        )
        axis.set_title(name.replace(" ", "\n", 1), fontsize=9, color=PALETTE["dark"])
        axis.set_xlabel("Age")
        axis.tick_params(colors=PALETTE["ink"])
        for spine in axis.spines.values():
            spine.set_color(PALETTE["border"])
        axis.grid(alpha=0.12)
    axes[0].set_ylabel("Estimated salary", color=PALETTE["ink"])
    fig.patch.set_facecolor(PALETTE["cream"])
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

with predictor_tab:
    st.subheader("Try a customer profile")
    st.write("Choose inputs in the observed feature space or test an out-of-range salary.")

    set_one = [(30, 87000), (40, 0), (40, 100000), (50, 0)]
    set_two = [(18, 0), (22, 600000), (35, 2500000), (60, 100000000)]

    def load_scenario(age: int, salary: int) -> None:
        st.session_state["age_input"] = age
        st.session_state["salary_input"] = salary

    preset_left, preset_right = st.columns(2)
    with preset_left:
        st.markdown("**Set 1**")
        for case_number, (case_age, case_salary) in enumerate(set_one, start=1):
            st.button(
                f"Case {case_number} · Age {case_age} · ${case_salary:,}",
                key=f"set_one_{case_number}",
                on_click=load_scenario,
                args=(case_age, case_salary),
            )
    with preset_right:
        st.markdown("**Set 2**")
        for case_number, (case_age, case_salary) in enumerate(set_two, start=1):
            st.button(
                f"Case {case_number} · Age {case_age} · ${case_salary:,}",
                key=f"set_two_{case_number}",
                on_click=load_scenario,
                args=(case_age, case_salary),
            )

    input_col, output_col = st.columns([0.85, 1.15])
    with input_col:
        with st.form("prediction_form"):
            age = st.number_input(
                "Customer age",
                min_value=1,
                max_value=120,
                value=30,
                step=1,
                key="age_input",
            )
            salary = st.number_input(
                "Estimated annual salary",
                min_value=0,
                max_value=100_000_000,
                value=87_000,
                step=5_000,
                key="salary_input",
            )
            predict_clicked = st.form_submit_button("Predict purchase likelihood", type="primary")

    if predict_clicked or "latest_prediction" not in st.session_state:
        sample = pd.DataFrame([[age, salary]], columns=FEATURES)
        predicted = int(optimal_model.predict(sample)[0])
        probability = float(optimal_model.predict_proba(sample)[0, 1])
        st.session_state["latest_prediction"] = {
            "age": age,
            "salary": salary,
            "class": predicted,
            "probability": probability,
        }
    prediction = st.session_state["latest_prediction"]
    with output_col:
        status_label = "Likely to purchase" if prediction["class"] else "Less likely to purchase"
        st.markdown(
            f'<div class="verdict"><div class="eyebrow">Optimal model · {optimal_name}</div>'
            f"<h3>{status_label}</h3>"
            f"<p>Estimated purchase probability: <b>{prediction['probability']:.1%}</b></p></div>",
            unsafe_allow_html=True,
        )
        st.progress(prediction["probability"], text=f"Purchase probability · {prediction['probability']:.1%}")
        if prediction["salary"] < data["EstimatedSalary"].min() or prediction["salary"] > data["EstimatedSalary"].max():
            st.markdown(
                '<div class="callout"><b>Out-of-distribution salary</b><br>'
                f"Salary ${prediction['salary']:,.0f} is outside the training range "
                f"(${data['EstimatedSalary'].min():,.0f}–${data['EstimatedSalary'].max():,.0f}). "
                "Standardization uses training-set statistics, so this is extrapolation—not a reliable "
                "estimate of real-world behavior.</div>",
                unsafe_allow_html=True,
            )

    st.markdown("#### Customer on the decision boundary")
    pred_x = prediction["age"]
    pred_y = prediction["salary"]
    plot_age_min = min(float(data["Age"].min()) - 2, pred_x - 2)
    plot_age_max = max(float(data["Age"].max()) + 2, pred_x + 2)
    plot_salary_min = min(float(data["EstimatedSalary"].min()), pred_y)
    plot_salary_max = max(float(data["EstimatedSalary"].max()), pred_y)
    if plot_salary_max == plot_salary_min:
        plot_salary_max += 1
    boundary_ages = np.linspace(data["Age"].min() - 2, data["Age"].max() + 2, 70)
    boundary_salaries = np.linspace(data["EstimatedSalary"].min(), data["EstimatedSalary"].max(), 70)
    bx, by = np.meshgrid(boundary_ages, boundary_salaries)
    boundary_frame = pd.DataFrame({"Age": bx.ravel(), "EstimatedSalary": by.ravel()})
    boundary_probability = optimal_model.predict_proba(boundary_frame)[:, 1].reshape(bx.shape)
    boundary_fig = go.Figure(
        go.Contour(
            x=boundary_ages,
            y=boundary_salaries,
            z=boundary_probability,
            contours={"start": 0, "end": 1, "size": 0.5, "showlines": True},
            colorscale=[[0, PALETTE["pale"]], [0.5, PALETTE["rose"]], [1, PALETTE["burgundy"]]],
            opacity=0.75,
            colorbar={"title": "P(purchase)"},
            hovertemplate="Age: %{x:.0f}<br>Salary: $%{y:,.0f}<br>Probability: %{z:.1%}<extra></extra>",
        )
    )
    boundary_fig.add_trace(
        go.Scatter(
            x=data["Age"],
            y=data["EstimatedSalary"],
            mode="markers",
            marker={
                "color": data["Purchased"].map({0: PALETTE["rose"], 1: PALETTE["dark"]}),
                "size": 6,
                "opacity": 0.5,
            },
            name="Observed customers",
            hovertemplate="Age: %{x}<br>Salary: $%{y:,.0f}<extra></extra>",
        )
    )
    boundary_fig.add_trace(
        go.Scatter(
            x=[pred_x],
            y=[pred_y],
            mode="markers",
            marker={"color": PALETTE["maroon"], "size": 15, "symbol": "star", "line": {"color": "white", "width": 2}},
            name="Current profile",
        )
    )
    boundary_fig.update_layout(
        height=370,
        xaxis={"title": "Age", "range": [plot_age_min, plot_age_max]},
        yaxis={"title": "Estimated salary", "range": [plot_salary_min, plot_salary_max]},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        margin={"l": 8, "r": 8, "t": 8, "b": 8},
    )
    style_plotly_figure(boundary_fig)
    st.plotly_chart(boundary_fig, width="stretch")

    st.subheader("Preset scenario predictions")
    scenario_rows = []
    for set_name, scenarios in [("Set 1", set_one), ("Set 2", set_two)]:
        for case_number, (case_age, case_salary) in enumerate(scenarios, start=1):
            case = pd.DataFrame([[case_age, case_salary]], columns=FEATURES)
            case_probability = float(optimal_model.predict_proba(case)[0, 1])
            case_class = int(optimal_model.predict(case)[0])
            scenario_rows.append(
                {
                    "Scenario set": set_name,
                    "Case": case_number,
                    "Age": case_age,
                    "Estimated salary": case_salary,
                    "Prediction": "Purchased" if case_class else "Not purchased",
                    "Purchase probability": case_probability,
                    "Out of salary range": case_salary < data["EstimatedSalary"].min()
                    or case_salary > data["EstimatedSalary"].max(),
                }
            )
    scenario_df = pd.DataFrame(scenario_rows)
    st.dataframe(
        scenario_df.style.format({"Estimated salary": "${:,.0f}", "Purchase probability": "{:.1%}"}),
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        "Download scenario predictions (CSV)",
        data=scenario_df.to_csv(index=False).encode("utf-8"),
        file_name="insuresense_scenario_predictions.csv",
        mime="text/csv",
    )

with hypothesis_tab:
    st.subheader("Test the assumptions against model behavior")
    st.caption("These are model-based associations in a small sample, not causal findings.")
    hypothesis_one, hypothesis_two, hypothesis_three = st.tabs(
        ["H1 · Salary sweep", "H2 · Age comparison", "H3 · Feature impact"]
    )

    with hypothesis_one:
        st.markdown("**Hypothesis 1:** Younger individuals with higher salaries are more likely to purchase.")
        salary_ceiling = st.slider(
            "Salary sweep ceiling",
            min_value=50_000,
            max_value=500_000,
            value=200_000,
            step=10_000,
        )
        sweep_salaries = np.linspace(data["EstimatedSalary"].min(), salary_ceiling, 80)
        sweep = pd.DataFrame({"Age": 25, "EstimatedSalary": sweep_salaries})
        sweep["Purchase probability"] = optimal_model.predict_proba(sweep)[:, 1]
        sweep_fig = px.line(
            sweep,
            x="EstimatedSalary",
            y="Purchase probability",
            color_discrete_sequence=[PALETTE["burgundy"]],
            markers=False,
        )
        sweep_fig.update_traces(line={"width": 3})
        sweep_fig.update_layout(
            height=340,
            yaxis={"range": [0, 1], "tickformat": ".0%"},
            xaxis_title="Estimated salary",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="white",
        )
        style_plotly_figure(sweep_fig)
        st.plotly_chart(sweep_fig, width="stretch")
        change = float(sweep["Purchase probability"].iloc[-1] - sweep["Purchase probability"].iloc[0])
        st.info(
            f"At age 25, the estimated probability changes by {change:+.1%} across this salary sweep. "
            f"Hypothesis direction: {'supported by this model' if change > 0 else 'not supported by this model'}."
        )

    with hypothesis_two:
        st.markdown("**Hypothesis 2:** Older individuals with higher salaries are less inclined to purchase.")
        high_salary = st.slider(
            "Salary for age comparison",
            min_value=50_000,
            max_value=500_000,
            value=150_000,
            step=10_000,
            key="h2_salary",
        )
        age_comparison = pd.DataFrame(
            {"Age": [30, 55], "EstimatedSalary": [high_salary, high_salary]},
            index=["Age 30", "Age 55"],
        )
        age_comparison["Purchase probability"] = optimal_model.predict_proba(age_comparison[FEATURES])[:, 1]
        comparison_fig = px.bar(
            age_comparison.rename_axis("Profile").reset_index(),
            x="Profile",
            y="Purchase probability",
            color="Profile",
            color_discrete_sequence=[PALETTE["burgundy"], PALETTE["rose"]],
            text=age_comparison["Purchase probability"].map("{:.1%}".format).values,
        )
        comparison_fig.update_layout(
            height=310,
            yaxis={"range": [0, 1], "tickformat": ".0%"},
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="white",
        )
        style_plotly_figure(comparison_fig)
        st.plotly_chart(comparison_fig, width="stretch")
        probability_30, probability_55 = age_comparison["Purchase probability"].tolist()
        st.info(
            f"At ${high_salary:,.0f}, age 30 scores {probability_30:.1%} and age 55 scores {probability_55:.1%}. "
            f"Hypothesis direction: {'supported by this comparison' if probability_55 < probability_30 else 'not supported by this comparison'}."
        )

    with hypothesis_three:
        st.markdown("**Hypothesis 3:** Salary has a stronger impact than age.")
        importance = get_permutation_importance(
            optimal_name, results["X_test"], results["y_test"], optimal_model
        )
        logistic_model = results["models"]["Logistic Regression"]
        logistic_classifier = logistic_model.named_steps["classifier"]
        coefficient_data = pd.DataFrame(
            {
                "Feature": FEATURES,
                "Absolute standardized coefficient": np.abs(logistic_classifier.coef_[0]),
            }
        )
        importance_col, coefficient_col = st.columns(2)
        with importance_col:
            st.markdown("**Permutation importance · Optimal model**")
            importance_fig = px.bar(
                importance.sort_values("Importance"),
                x="Importance",
                y="Feature",
                orientation="h",
                color_discrete_sequence=[PALETTE["burgundy"]],
            )
            importance_fig.update_layout(
                height=300,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="white",
                xaxis_title="Mean decrease in F1",
                yaxis_title="",
            )
            style_plotly_figure(importance_fig)
            st.plotly_chart(importance_fig, width="stretch")
        with coefficient_col:
            st.markdown("**Logistic regression · Coefficient magnitude**")
            coefficient_fig = px.bar(
                coefficient_data.sort_values("Absolute standardized coefficient"),
                x="Absolute standardized coefficient",
                y="Feature",
                orientation="h",
                color_discrete_sequence=[PALETTE["maroon"]],
            )
            coefficient_fig.update_layout(
                height=300,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="white",
                xaxis_title="Absolute coefficient (standardized features)",
                yaxis_title="",
            )
            style_plotly_figure(coefficient_fig)
            st.plotly_chart(coefficient_fig, width="stretch")
        stronger_feature = importance.iloc[0]["Feature"] if not importance.empty else "No clear feature"
        coefficient_feature = coefficient_data.loc[
            coefficient_data["Absolute standardized coefficient"].idxmax(), "Feature"
        ]
        st.info(
            f"Permutation importance ranks **{stronger_feature}** highest for the selected model; "
            f"Logistic Regression's larger standardized coefficient is **{coefficient_feature}**. "
            f"The two methods {'agree' if stronger_feature == coefficient_feature else 'do not fully agree'}, "
            "so treat the salary-vs-age hypothesis as model-dependent rather than causal."
        )

with insights_tab:
    st.subheader("Algorithm field notes")
    model_notes = [
        (
            "Logistic Regression",
            "Fast, interpretable baseline with probability outputs.",
            "A linear boundary can miss nonlinear behavior.",
        ),
        (
            "K-Nearest Neighbors",
            "Intuitive local pattern matching; scaling is essential.",
            "Sensitive to neighborhood size and slower at prediction time.",
        ),
        (
            "Support Vector Machine",
            "Flexible margin-based classifier; RBF captures nonlinear boundaries.",
            "Requires scaling and can be harder to explain.",
        ),
        (
            "Decision Tree",
            "Readable decision rules and nonlinear splits.",
            "Deep trees can overfit small datasets.",
        ),
        (
            "Random Forest",
            "Ensemble averages reduce single-tree variance.",
            "Less transparent and may need tuning for calibration.",
        ),
    ]
    card_columns = st.columns(3)
    for index, (name, strength, tradeoff) in enumerate(model_notes):
        with card_columns[index % 3]:
            st.markdown(
                f'<div class="info-card"><div class="eyebrow">Classifier</div><h3>{name}</h3>'
                f"<p><b>Strength</b><br>{strength}</p><p><b>Trade-off</b><br>{tradeoff}</p></div>",
                unsafe_allow_html=True,
            )
            st.markdown("")

    st.subheader("Lessons from this study")
    lesson_left, lesson_right = st.columns(2)
    with lesson_left:
        st.markdown(
            f'<div class="info-card"><h3>What the metrics say</h3><ul>'
            f"<li>Class prevalence is {data['Purchased'].mean():.1%}; accuracy should be considered alongside F1 and recall.</li>"
            "<li>Scaling is fit only on training folds through each model pipeline.</li>"
            "<li>Cross-validation and held-out results help distinguish robust patterns from a lucky split.</li>"
            "<li>Extreme salary inputs are outside the evidence base and should be treated as extrapolations.</li>"
            "</ul></div>",
            unsafe_allow_html=True,
        )
    with lesson_right:
        st.markdown(
            f'<div class="info-card"><h3>Selected model</h3><p><b>{optimal_name}</b> achieved '
            f"{optimal_metrics['Testing Accuracy']:.1%} test accuracy, "
            f"{optimal_metrics['F1-Score']:.1%} F1, and an accuracy gap of "
            f"{optimal_metrics['Accuracy Gap']:.1%}.</p><p>Selection balances held-out performance, "
            "cross-validation, and the train–test gap rather than choosing by training accuracy alone.</p></div>",
            unsafe_allow_html=True,
        )

    st.subheader("Where these classifiers appear in practice")
    case_one, case_two = st.columns(2)
    with case_one:
        st.markdown(
            f'<div class="info-card"><div class="eyebrow">Case study 01</div><h3>Bank transaction fraud triage</h3>'
            "<p>Classification systems can prioritize suspicious transactions for review using transaction "
            "attributes and historical outcomes. Because fraud is rare, teams typically emphasize recall, "
            "precision-recall trade-offs, class imbalance handling, and human investigation—not raw accuracy alone.</p>"
            "<p><b>Connection:</b> the same binary-classification workflow, with substantially different risk controls.</p></div>",
            unsafe_allow_html=True,
        )
    with case_two:
        st.markdown(
            f'<div class="info-card"><div class="eyebrow">Case study 02</div><h3>Insurance uptake & underwriting support</h3>'
            "<p>Insurers and banks may estimate propensity to accept an offer or flag applications for additional "
            "review. Models can help prioritize outreach, but eligibility decisions require validated data, "
            "fairness testing, explainability, privacy safeguards, and regulatory review.</p>"
            "<p><b>Connection:</b> this demo estimates purchase propensity from age and salary, not eligibility or risk.</p></div>",
            unsafe_allow_html=True,
        )
