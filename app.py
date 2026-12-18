"""Streamlit demonstration app for the mobile signal-strength project.

Run from this folder with:
    streamlit run app.py

The prediction page loads the saved Random Forest pipeline from
explainability_results/best_random_forest.joblib. Keep
preprocess_signal_strength.py beside this file because the saved pipeline
contains its IQRCapper transformer.
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "raw_dataset.csv"
MODEL_PATH = ROOT / "explainability_results" / "best_random_forest.joblib"
METRICS_PATH = ROOT / "evaluation_results" / "all_model_metrics.csv"
PREDICTIONS_PATH = ROOT / "best_model_analysis" / "individual_prediction_errors.csv"
MODEL_ARTIFACTS = {"Random Forest (baseline)": MODEL_PATH}

st.set_page_config(
    page_title="SignalLab | Mobile Network Analytics",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_ITEMS = ["Home", "Predict Signal", "Model Comparison", "Analytics", "Methodology"]


def add_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
        :root {
            --navy: #091426;
            --navy-2: #0d1d35;
            --cyan: #21d4fd;
            --teal: #37e0c2;
            --ink: #142338;
            --muted: #65758b;
            --line: #e6edf4;
        }
        html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
        .stApp { background: #f4f7fb; color: var(--ink); }
        [data-testid="stHeader"] { background: rgba(244,247,251,.88); }
        [data-testid="stToolbar"] { right: 1rem; }
        .block-container { max-width: 1480px; padding: 2rem clamp(1.1rem, 3vw, 2.8rem) 3rem; }
        h1, h2, h3, h4 { font-family: 'Manrope', 'DM Sans', sans-serif; color: var(--navy); letter-spacing: -.35px; }
        h4 { font-size: 17px; font-weight: 750; margin: 1.3rem 0 .7rem; }
        p { line-height: 1.62; }
        [data-testid="stVerticalBlock"] { gap: .9rem; }
        [data-testid="stMainBlockContainer"] { color: var(--ink); }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #091426 0%, #0d1d35 100%);
            border-right: 1px solid rgba(255,255,255,.08);
        }
        [data-testid="stSidebar"] * { color: #e9f2fb; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #a9bad0; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            border-radius: 10px; padding: .45rem .55rem; transition: background .15s ease, color .15s ease;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: rgba(33,212,253,.1); }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background: rgba(33,212,253,.14); box-shadow: inset 2px 0 #21d4fd; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label p { font-weight: 600; }
        [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.12); margin: 1rem 0; }
        .brand-lockup { display:flex; align-items:center; gap:11px; padding: 5px 0 18px; }
        .brand-icon { width:42px;height:42px;display:grid;place-items:center;border-radius:13px;
          color:#071526!important;font-size:22px;font-weight:800;
          background:linear-gradient(135deg,var(--cyan),var(--teal)); box-shadow:0 8px 22px rgba(33,212,253,.22); }
        .brand-name { font:800 17px 'Manrope',sans-serif; letter-spacing:.2px;color:#fff!important; }
        .brand-sub { font-size:9px;letter-spacing:1.7px;text-transform:uppercase;color:#93a8c1!important;margin-top:2px; }
        .side-caption { color:#6f879f!important;font-size:10px;letter-spacing:1.6px;text-transform:uppercase;font-weight:700; margin:12px 0 8px; }
        .hero {
            position:relative; overflow:hidden; border-radius:26px; padding: clamp(28px,5vw,58px);
            min-height:390px; color:#f4f9ff;
            background: radial-gradient(ellipse at 78% 25%, rgba(33,212,253,.2), transparent 37%),
                        radial-gradient(ellipse at 92% 95%, rgba(55,224,194,.13), transparent 35%),
                        linear-gradient(125deg,#081426 0%,#0c1d36 57%,#102847 100%);
            box-shadow:0 18px 55px rgba(12,29,54,.17);
        }
        .hero:before { content:''; position:absolute; inset:0; opacity:.2; pointer-events:none;
            background-image:linear-gradient(rgba(255,255,255,.07) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.07) 1px,transparent 1px);
            background-size:38px 38px; mask-image:linear-gradient(90deg,transparent 18%,black 100%); }
        .hero-grid { display:grid;grid-template-columns:1.1fr .9fr;gap:20px;align-items:center;position:relative;z-index:1; }
        .eyebrow { display:inline-flex;align-items:center;gap:8px;color:#83eaff;text-transform:uppercase;letter-spacing:1.8px;font-size:10px;font-weight:700;
            padding:8px 12px;border:1px solid rgba(33,212,253,.27);border-radius:99px;background:rgba(33,212,253,.08); }
        .live-dot { width:7px;height:7px;background:#37e0c2;border-radius:50%;box-shadow:0 0 12px #37e0c2; }
        .hero h1 { font:800 clamp(34px,4.6vw,56px)/1.05 'Manrope',sans-serif;letter-spacing:-1.8px;color:white;margin:22px 0 15px;max-width:690px; }
        .hero h1 span { color:var(--cyan); }
        .hero p { max-width:590px;color:#b7c7d9;font-size:15px;line-height:1.75;margin:0; }
        .hero-visual { display:flex;justify-content:center;align-items:center;min-height:260px; }
        .hero-visual svg { width:min(100%,360px);height:auto;filter:drop-shadow(0 14px 30px rgba(33,212,253,.15)); }
        .page-heading { margin: .1rem 0 1.15rem; }
        .section-kicker { color:#079ab7;font-size:10px;letter-spacing:1.65px;text-transform:uppercase;font-weight:800;margin-bottom:8px; }
        .section-title { font:800 27px 'Manrope',sans-serif;color:#10213a;letter-spacing:-.65px;margin:0 0 7px; }
        .section-copy { color:#687990;font-size:14px;line-height:1.7;margin:0;max-width:900px; }
        .section-divider { height:1px;background:linear-gradient(90deg,#20bed8 0%,#dce7f0 23%,rgba(220,231,240,0) 100%);margin-top:17px; }
        .metric-card { background:linear-gradient(145deg,#fff,#fbfdff);border:1px solid #e3ebf3;border-radius:17px;padding:19px 20px;box-shadow:0 7px 22px rgba(18,42,69,.055);height:100%; }
        .metric-label { color:#718198;text-transform:uppercase;font-size:10px;font-weight:700;letter-spacing:1.2px; }
        .metric-value { color:#10213a;font:800 27px 'Manrope',sans-serif;margin-top:7px; }
        .metric-note { color:#8694a7;font-size:11px;margin-top:4px; }
        .content-card { background:white;border:1px solid var(--line);border-radius:18px;padding:23px 24px;box-shadow:0 7px 24px rgba(18,42,69,.045); }
        .step-card { background:linear-gradient(150deg,#fff,#fbfdff);border:1px solid var(--line);border-radius:17px;padding:21px;height:100%;box-shadow:0 5px 18px rgba(18,42,69,.035); }
        .step-num { width:34px;height:34px;display:grid;place-items:center;background:#e5faff;color:#00a8c7;border-radius:10px;font-weight:800;margin-bottom:14px; }
        .step-title { color:#10213a;font:700 15px 'Manrope',sans-serif;margin-bottom:7px; }
        .step-copy { color:#74849a;font-size:12px;line-height:1.65; }
        .algorithm-chip { display:inline-block;padding:8px 11px;margin:4px 5px 4px 0;border:1px solid #dce8f1;border-radius:10px;background:#fff;color:#263b53;font-size:11px;font-weight:700; }
        .callout { border-left:3px solid #16c5e1;background:#eafaff;padding:13px 16px;border-radius:0 11px 11px 0;color:#34536b;font-size:12px;line-height:1.6; }
        .prediction-panel { background:linear-gradient(135deg,#091426,#102847);border-radius:20px;padding:24px;color:#fff;box-shadow:0 15px 36px rgba(9,20,38,.17); }
        .prediction-label { color:#a9c1d8;text-transform:uppercase;letter-spacing:1.5px;font-size:10px;font-weight:700; }
        .prediction-number { color:#fff;font:800 42px 'Manrope',sans-serif;letter-spacing:-1px;margin:7px 0 3px; }
        .prediction-unit { color:#7feaff;font-size:12px;font-weight:700; }
        .quality-tag { display:inline-block;background:rgba(55,224,194,.13);color:#8af3dc;border:1px solid rgba(55,224,194,.3);padding:7px 10px;border-radius:99px;font-size:11px;font-weight:700;margin-top:15px; }
        .footer-note { color:#94a2b3;font-size:10px;text-align:center;padding:22px 0 5px; }
        .stButton > button { min-height:43px;border-radius:11px;border:1px solid #dbe5ef;padding:.65rem 1.05rem;font-weight:700;transition:transform .15s ease,box-shadow .15s ease,border-color .15s ease; }
        .stButton > button[kind="primary"] { background:linear-gradient(100deg,#11b9db,#28d2d0);color:#06172a;border:none;box-shadow:0 7px 20px rgba(0,184,217,.2); }
        .stButton > button[kind="primary"]:hover { transform:translateY(-2px);box-shadow:0 11px 26px rgba(0,184,217,.27); }
        .stButton > button:not([kind="primary"]):hover { border-color:#18bcd7;color:#079bb6; }
        div[data-testid="stMetric"] { background:linear-gradient(145deg,#fff,#fbfdff);border:1px solid var(--line);border-radius:15px;padding:15px 17px;box-shadow:0 5px 18px rgba(18,42,69,.04); }
        div[data-testid="stMetricLabel"] { color:#708198; }
        div[data-testid="stMetricValue"] { color:#11243c;font-family:'Manrope','DM Sans',sans-serif;font-weight:800; }
        [data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid #e2eaf2;border-radius:14px;overflow:hidden;box-shadow:0 5px 18px rgba(18,42,69,.04);background:#fff; }
        [data-testid="stPlotlyChart"] { background:#fff;border:1px solid #e3ebf3;border-radius:16px;padding:9px 10px 3px;box-shadow:0 6px 20px rgba(18,42,69,.04); }
        [data-testid="stImage"] img { border-radius:15px; }
        [data-testid="stAlert"] { border-radius:13px;border:1px solid #e2eaf2; }
        [data-testid="stExpander"] { border:1px solid #e2eaf2;border-radius:13px;background:#fff; }
        [data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="textarea"] > div { border-radius:10px; }
        [data-baseweb="select"] > div:focus-within, [data-baseweb="input"] > div:focus-within { border-color:#14b9d3;box-shadow:0 0 0 1px #14b9d3; }
        .stCaption { color:#7c8ca0; }
        @media (max-width: 760px) {
            .block-container { padding: 1.2rem .9rem 2rem; }
            .hero { padding:26px 22px;min-height:unset; }
            .hero-grid { grid-template-columns:1fr; }
            .hero-visual { min-height:190px; }
            .hero h1 { font-size:35px;letter-spacing:-1px; }
            .section-title { font-size:23px; }
            .stButton > button { width:100%; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def read_dataset(path: str):
    if Path(path).exists():
        return pd.read_csv(path, low_memory=False)
    return None


@st.cache_data(show_spinner=False)
def read_metrics(path: str):
    if Path(path).exists():
        return pd.read_csv(path)
    return None


@st.cache_resource(show_spinner="Loading the trained Random Forest…")
def load_model(path: str):
    if not Path(path).exists():
        return None, f"Model artifact not found: {path}"
    try:
        # Importing this module registers the custom IQRCapper class for joblib.
        import preprocess_signal_strength  # noqa: F401
        return joblib.load(path), None
    except Exception as exc:  # explain environment/version issues in the UI
        return None, f"Could not load the saved model: {exc}"


def normalized_frame_for_model(frame: pd.DataFrame) -> pd.DataFrame:
    """Mirror the training script's text and identifier normalization."""
    result = frame.copy()
    for col in result.columns:
        if pd.api.types.is_object_dtype(result[col]) or pd.api.types.is_string_dtype(result[col]):
            result[col] = result[col].astype("string").str.strip().replace("", pd.NA)
    for col in result.columns:
        if not (pd.api.types.is_object_dtype(result[col]) or pd.api.types.is_string_dtype(result[col])) or col == "Level":
            continue
        parsed = pd.to_numeric(result[col], errors="coerce")
        populated = result[col].notna().sum()
        if populated and parsed.notna().sum() / populated >= 0.98:
            result[col] = parsed
    identifier_columns = [
        "Node", "CellID", "LAC", "PSC", "ARFCN", "SecondCell_NODE",
        "SecondCell_CELLID", "SecondCell_PSC", "SecondCell_ARFCN",
        "NLAC1", "NCell1", "NARFCN1",
    ]
    for col in identifier_columns:
        if col in result.columns:
            result[col] = result[col].map(lambda v: str(v) if pd.notna(v) else np.nan)
    return result


def metric_card(label, value, note):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def section_heading(kicker, title, copy):
    st.markdown(
        f'<div class="page-heading"><div class="section-kicker">{kicker}</div>'
        f'<div class="section-title">{title}</div><p class="section-copy">{copy}</p>'
        '<div class="section-divider"></div></div>', unsafe_allow_html=True
    )


def route_to(target):
    st.session_state["nav_choice"] = target


def sidebar():
    st.sidebar.markdown(
        '<div class="brand-lockup"><div class="brand-icon">⌁</div><div>'
        '<div class="brand-name">SignalLab</div><div class="brand-sub">Telecom intelligence</div></div></div>',
        unsafe_allow_html=True,
    )
    st.sidebar.markdown('<div class="side-caption">Workspace</div>', unsafe_allow_html=True)
    if st.session_state.get("nav_choice") not in NAV_ITEMS:
        st.session_state["nav_choice"] = "Home"
    choice = st.sidebar.radio("Navigation", NAV_ITEMS, key="nav_choice", label_visibility="collapsed")
    st.sidebar.markdown("---")
    st.sidebar.markdown('<div class="side-caption">Project status</div>', unsafe_allow_html=True)
    st.sidebar.markdown("**Model**  ·  Random Forest")
    st.sidebar.markdown("**Target**  ·  `Level`")
    st.sidebar.caption("Research demonstration · Local project data")
    return choice


HERO_SVG = """
<svg viewBox="0 0 420 320" role="img" aria-label="Telecommunications network signal illustration" xmlns="http://www.w3.org/2000/svg">
 <defs>
  <linearGradient id="tower" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#35e0d0"/><stop offset="1" stop-color="#21d4fd"/></linearGradient>
  <radialGradient id="glow"><stop stop-color="#21d4fd" stop-opacity=".32"/><stop offset="1" stop-color="#21d4fd" stop-opacity="0"/></radialGradient>
 </defs>
 <circle cx="238" cy="158" r="145" fill="url(#glow)"/>
 <g fill="none" stroke="#6ca2c8" stroke-opacity=".35" stroke-width="1.5">
  <path d="M52 238 129 187 208 221 291 143 368 184"/><path d="M75 112 150 142 230 89 337 107"/>
  <path d="M129 187 150 142M208 221 230 89M291 143 337 107" stroke-dasharray="4 7"/>
 </g>
 <g fill="#112d4b" stroke="#42d7e6" stroke-width="2">
  <circle cx="52" cy="238" r="7"/><circle cx="129" cy="187" r="7"/><circle cx="208" cy="221" r="7"/>
  <circle cx="291" cy="143" r="8"/><circle cx="368" cy="184" r="7"/><circle cx="75" cy="112" r="6"/>
  <circle cx="150" cy="142" r="6"/><circle cx="230" cy="89" r="6"/><circle cx="337" cy="107" r="6"/>
 </g>
 <g transform="translate(191 85)">
   <path d="M17 162 45 13 73 162M27 111h37M32 83h27M37 55h17M45 16V0" fill="none" stroke="url(#tower)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
   <path d="M31 28c-17 8-26 22-28 39M59 28c17 8 26 22 28 39M22 16C-2 28-15 48-18 75M68 16c24 12 37 32 40 59" fill="none" stroke="#21d4fd" stroke-width="3" stroke-linecap="round" opacity=".8"/>
   <circle cx="45" cy="1" r="5" fill="#37e0c2"/>
 </g>
 <g transform="translate(290 220)">
   <rect width="84" height="48" rx="12" fill="#0b1b31" stroke="#38cfe4" stroke-opacity=".65"/>
   <path d="M13 32h10l7-16 9 23 8-17 7 10h16" fill="none" stroke="#37e0c2" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
 </g>
</svg>
"""


def home_page(data, metrics):
    st.markdown(
        f"""<section class="hero"><div class="hero-grid"><div>
        <div class="eyebrow"><span class="live-dot"></span> Machine learning · Network analytics</div>
        <h1>Implementation and Comparison of Machine Learning Algorithms<br><span>for Predicting Mobile Network Signal Strength</span></h1>
        <p>An interactive engineering demonstration that learns patterns in urban mobile network measurements and estimates the dataset’s signal-related <b>Level</b> value from location and network context.</p>
        </div><div class="hero-visual">{HERO_SVG}</div></div></section>""",
        unsafe_allow_html=True,
    )

    st.write("")
    cta, secondary, _ = st.columns([1.05, 1.0, 3.4])
    with cta:
        st.button("Start Prediction", type="primary", use_container_width=True,
                  on_click=route_to, args=("Predict Signal",), key="start_prediction")
    with secondary:
        st.button("Explore Model Results", use_container_width=True,
                  on_click=route_to, args=("Model Comparison",), key="explore_results")

    st.write("")
    row = st.columns(4)
    if data is not None:
        count, cols = f"{len(data):,}", str(data.shape[1])
    else:
        count, cols = "30,925", "51"
    best_rmse = "8.1972"
    best_r2 = "0.425"
    if metrics is not None and not metrics.empty:
        baseline = metrics[metrics["model"].str.contains("Random Forest", case=False) &
                           metrics["stage"].str.contains("baseline", case=False)]
        if not baseline.empty:
            best_rmse = f"{baseline.iloc[0]['RMSE']:.4f}"
            best_r2 = f"{baseline.iloc[0]['R2']:.3f}"
    with row[0]: metric_card("Observations", count, "Supplied urban measurement records")
    with row[1]: metric_card("Dataset fields", cols, "Raw CSV columns")
    with row[2]: metric_card("Best test RMSE", best_rmse, "Baseline Random Forest · Level units")
    with row[3]: metric_card("Test R²", best_r2, "Single session-grouped holdout")

    st.write("")
    section_heading("The workflow", "From measurements to an estimate", "A transparent path from real network observations to a model output.")
    steps = st.columns(4)
    for col, number, title, body in zip(steps, ["01", "02", "03", "04"],
            ["Context goes in", "Pipeline prepares", "Model estimates", "Results stay visible"],
            ["Location, mobility and network characteristics describe the observation.",
             "Missing values and mixed data types are handled by the fitted preprocessing pipeline.",
             "The Random Forest combines patterns learned from the training sessions.",
             "Compare the estimate with measured results and inspect model performance."]):
        with col:
            st.markdown(f'<div class="step-card"><div class="step-num">{number}</div><div class="step-title">{title}</div><div class="step-copy">{body}</div></div>', unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1.05, .95], gap="large")
    with left:
        section_heading("Algorithms", "Five approaches. One fair comparison.", "Every model was scored on the same held-out sessions using regression metrics.")
        st.markdown("""
        <div style="margin-top:13px">
        <span class="algorithm-chip">Linear Regression</span><span class="algorithm-chip">Decision Tree</span>
        <span class="algorithm-chip">Random Forest</span><span class="algorithm-chip">Linear SVR</span>
        <span class="algorithm-chip">K-Nearest Neighbours</span></div>""", unsafe_allow_html=True)
    with right:
        st.markdown("""
        <div class="content-card"><div class="section-kicker">Best observed model</div>
        <div class="section-title" style="font-size:20px">Baseline Random Forest</div>
        <p class="section-copy">It produced the lowest test MAE and RMSE and highest test R² among the evaluated model versions. Performance is promising for a project demonstration, with room to improve generalization.</p>
        <div style="margin-top:15px" class="callout"><b>Interpret with care.</b> The target is named <code>Level</code>; the supplied CSV does not document its measurement unit. The test partition contains five sessions.</div></div>
        """, unsafe_allow_html=True)
    st.markdown('<div class="footer-note">Undergraduate engineering research demonstration · Results are specific to the supplied dataset and evaluation split.</div>', unsafe_allow_html=True)


def prediction_page(data, metrics):
    section_heading("Interactive inference", "Predict mobile network signal level", "Choose a saved model and submit a measurement profile that follows its original preprocessing pipeline.")
    st.warning("The supplied CSV names the target `Level` but does not document its unit. Predictions are therefore shown in Level units, not dBm. Confirm the source measurement definition before using dBm labels or formal signal-quality thresholds.")
    if data is None:
        st.warning("Place `raw_dataset.csv` beside app.py to supply feature defaults and the observed Level distribution.")
        return
    if metrics is None or metrics.empty:
        st.warning("Model score file not found. A model selector cannot be populated from the experiment records.")
        return

    recorded_models = metrics["model"].dropna().astype(str).tolist()
    available_models = [name for name in recorded_models if name in MODEL_ARTIFACTS and MODEL_ARTIFACTS[name].exists()]
    options = list(dict.fromkeys(recorded_models))
    if not options:
        st.error("No previously evaluated model names were found.")
        return
    default_choice = available_models[0] if available_models else options[0]
    selected_model = st.selectbox(
        "Select a previously evaluated algorithm",
        options,
        index=options.index(default_choice),
        format_func=lambda name: f"{name}  ·  saved estimator" if name in available_models else f"{name}  ·  scores only",
        help="A saved fitted model artifact is required for live inference. Evaluation scores alone cannot produce predictions.",
    )
    if selected_model not in MODEL_ARTIFACTS or not MODEL_ARTIFACTS[selected_model].exists():
        st.info(f"The experiment includes scores for {selected_model}, but its fitted estimator was not saved. This dashboard does not retrain models. The saved Random Forest baseline is available for prediction.")
        score = metrics[metrics["model"] == selected_model]
        if not score.empty:
            st.dataframe(score[["model", "stage", "MAE", "RMSE", "R2"]].rename(columns={"R2":"R²"}), hide_index=True, use_container_width=True)
        return

    model, error = load_model(str(MODEL_ARTIFACTS[selected_model]))
    if model is None:
        st.error(error or "The saved trained model could not be loaded.")
        st.info("The saved pipeline depends on `preprocess_signal_strength.py` and a compatible scikit-learn version. Install the packages in requirements.txt.")
        return

    normalized = normalized_frame_for_model(data)
    preprocessor = model.named_steps["preprocess"]
    columns = list(preprocessor.feature_names_in_)
    numeric_cols, categorical_cols = set(), set()
    for name, _, cols in preprocessor.transformers_:
        if name == "numeric": numeric_cols.update(cols)
        elif name == "categorical": categorical_cols.update(cols)
    sample_data = normalized[columns]
    defaults = {}
    for col in columns:
        if col in numeric_cols:
            series = pd.to_numeric(sample_data[col], errors="coerce")
            val = series.median()
            defaults[col] = float(val) if pd.notna(val) else 0.0
        else:
            modes = sample_data[col].dropna().astype(str).mode()
            defaults[col] = modes.iloc[0] if not modes.empty else "Unknown"

    st.markdown("#### Measurement profile")
    st.caption("Inputs below come directly from the saved model's fitted preprocessing schema. Numeric defaults are dataset medians; categorical defaults are the most frequent observed values. Expand advanced fields to edit every predictor.")
    primary_fields = ["Latitude", "Longitude", "Speed", "Altitude", "Operatorname", "NetworkTech", "Mobility"]
    visible_primary = [col for col in primary_fields if col in columns]
    values = dict(defaults)

    def render_feature(col, key=None):
        key = key or f"input_{col}"
        if col in numeric_cols:
            series = pd.to_numeric(sample_data[col], errors="coerce").dropna()
            default = float(defaults[col])
            if col in ("Latitude", "Longitude", "Speed") and series.nunique() > 1:
                low, high = float(series.min()), float(series.max())
                default = float(np.clip(default, low, high))
                step = 0.00001 if col in ("Latitude", "Longitude") else max((high-low)/1000, 0.1)
                fmt = "%.6f" if col in ("Latitude", "Longitude") else "%.2f"
                return st.slider(col, min_value=low, max_value=high, value=default, step=step, format=fmt, key=key,
                                 help="Range is based on observed values in the supplied dataset.")
            return st.number_input(col, value=default, step=0.1 if col in ("Latitude", "Longitude") else 0.5,
                                   format="%.6f" if col in ("Latitude", "Longitude") else "%.3f", key=key,
                                   help="Enter a value in the same form used by the dataset.")
        categories = sorted(sample_data[col].dropna().astype(str).unique().tolist())
        if categories and len(categories) <= 20:
            default = str(defaults[col])
            idx = categories.index(default) if default in categories else 0
            return st.selectbox(col, categories, index=idx, key=key)
        return st.text_input(col, value=str(defaults[col]), key=key,
                             help="This identifier/category is stored as text in the trained pipeline.")

    with st.form("prediction_form"):
        primary_cols = st.columns(2)
        for i, col in enumerate(visible_primary):
            with primary_cols[i % 2]: values[col] = render_feature(col)
        with st.expander("Advanced model inputs", expanded=False):
            other_fields = [c for c in columns if c not in visible_primary]
            advanced_cols = st.columns(2)
            for i, col in enumerate(other_fields):
                with advanced_cols[i % 2]: values[col] = render_feature(col, key=f"advanced_{col}")
        submitted = st.form_submit_button("Generate Prediction", type="primary", use_container_width=True)

    st.caption("The form preserves the feature names and order expected by the saved pipeline. Its preprocessing is applied by the model artifact; the interface does not fit or retrain a model.")
    if not submitted:
        return

    try:
        row = pd.DataFrame([{col: values[col] for col in columns}], columns=columns)
        for col in categorical_cols:
            row[col] = row[col].astype(str)
        prediction = float(model.predict(row)[0])
        observed = pd.to_numeric(data["Level"], errors="coerce").dropna()
        q1, median, q3 = [float(observed.quantile(q)) for q in (.25, .5, .75)]
        percentile = float((observed <= prediction).mean() * 100)
        if prediction <= q1:
            band = "Lower numeric quarter of observed Level values"
            interpretation = f"The estimate is at or below the 25th percentile (Q1 = {q1:.2f}) of Level values in this dataset."
        elif prediction >= q3:
            band = "Upper numeric quarter of observed Level values"
            interpretation = f"The estimate is at or above the 75th percentile (Q3 = {q3:.2f}) of Level values in this dataset."
        else:
            band = "Central half of observed Level values"
            interpretation = f"The estimate falls between the 25th and 75th percentiles of this dataset (Q1 = {q1:.2f}, Q3 = {q3:.2f})."

        st.write("")
        out, chart = st.columns([.85, 1.15], gap="large")
        with out:
            st.markdown(f'<div class="prediction-panel"><div class="prediction-label">Predicted signal field · {selected_model}</div><div class="prediction-number">{prediction:.2f}</div><div class="prediction-unit">Level units · not confirmed as dBm</div><div class="quality-tag">{band}</div></div>', unsafe_allow_html=True)
            st.markdown("")
            st.markdown(f'<div class="content-card"><b>Dataset-relative interpretation</b><p class="section-copy" style="margin-top:8px">{interpretation} This is a position within the sampled numeric distribution, not a standardized telecom quality grade.</p></div>', unsafe_allow_html=True)
            st.progress(min(max(percentile / 100, 0), 1), text=f"About the {percentile:.0f}th percentile of observed Level values")
        with chart:
            fig, ax = plt.subplots(figsize=(8, 4.4))
            ax.hist(observed, bins=32, color="#b9eaf2", edgecolor="white", alpha=.95)
            ax.axvline(prediction, color="#e76f51", linewidth=2.6, label=f"Prediction: {prediction:.2f}")
            ax.axvline(median, color="#17365d", linewidth=1.7, linestyle="--", label=f"Observed median: {median:.2f}")
            ax.set_title("Prediction within the observed Level distribution", loc="left", fontweight="bold")
            ax.set_xlabel("Level (dataset units)"); ax.set_ylabel("Record count")
            ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=.16); ax.legend(frameon=False)
            fig.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)
        st.markdown('<div class="callout"><b>Engineering interpretation:</b> the CSV does not define the `Level` unit, so this application cannot map the estimate to dBm thresholds or formal categories such as excellent, good, fair or poor. Confirm the data dictionary before making that mapping.</div>', unsafe_allow_html=True)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")


def comparison_page(metrics):
    section_heading(
        "Experiment results",
        "Compare model performance",
        "Explore saved held-out scores from the algorithms actually evaluated in this project. All evaluated versions use the same 7,724-record test partition grouped by SessionID.",
    )
    if metrics is None or metrics.empty:
        st.warning("Model metrics not found. Add `evaluation_results/all_model_metrics.csv` to view results.")
        return
    required = {"model", "MAE", "MSE", "RMSE", "R2"}
    if not required.issubset(metrics.columns):
        st.error(f"Evaluation table is missing required columns: {', '.join(sorted(required - set(metrics.columns)))}")
        return

    ranked = metrics.copy()
    # Rank every saved model version across all four evaluation metrics.
    # Lower MAE/MSE/RMSE are preferred; higher R2 is preferred.
    directions = {"MAE": True, "MSE": True, "RMSE": True, "R2": False}
    rank_cols = []
    for metric, ascending in directions.items():
        rank_name = f"{metric}_rank"
        ranked[rank_name] = ranked[metric].rank(method="average", ascending=ascending)
        rank_cols.append(rank_name)
    ranked["Composite rank"] = ranked[rank_cols].mean(axis=1)
    ranked = ranked.sort_values(["Composite rank", "RMSE"], ascending=[True, True]).reset_index(drop=True)
    best = ranked.iloc[0]

    def display_algorithm(model_name):
        name = str(model_name).lower()
        if "linear regression" in name:
            return "Linear Regression"
        if "decision tree" in name:
            return "Decision Tree Regressor"
        if "random forest" in name:
            return "Random Forest Regressor"
        if "svr" in name:
            return "Support Vector Regression"
        if "knn" in name:
            return "K-Nearest Neighbours Regressor"
        if "gradient boosting" in name:
            return "Gradient Boosting Regressor"
        return str(model_name)

    st.markdown(
        f'<div class="content-card"><div class="section-kicker">Automatically identified leader</div>'
        f'<div class="section-title" style="font-size:22px">{display_algorithm(best["model"])} - {best.get("stage", "evaluated")}</div>'
        '<p class="section-copy">Selected by the best mean rank across MAE, MSE, RMSE and R2. Error metrics rank low-to-high; R2 ranks high-to-low. Ties are resolved by lower RMSE.</p></div>',
        unsafe_allow_html=True,
    )
    st.write("")
    cards = st.columns(4)
    with cards[0]:
        st.metric("MAE", f"{best['MAE']:.4f}", help="Lower is better; average absolute error in Level units.")
    with cards[1]:
        st.metric("MSE", f"{best['MSE']:.4f}", help="Lower is better; squared Level units.")
    with cards[2]:
        st.metric("RMSE", f"{best['RMSE']:.4f}", help="Lower is better; root mean squared error in Level units.")
    with cards[3]:
        st.metric("R2 score", f"{best['R2']:.4f}", help="Higher is better; R2 can be negative if worse than the test-set mean predictor.")

    st.write("")
    st.markdown("#### Interactive metric comparison")
    labels = {
        "MAE": "MAE - lower is better",
        "MSE": "MSE - lower is better",
        "RMSE": "RMSE - lower is better",
        "R2": "R2 - higher is better",
    }
    control, _ = st.columns([1.1, 2.9])
    chosen_metric = control.selectbox(
        "Metric to chart", list(labels), format_func=lambda key: labels[key], key="comparison_metric"
    )
    chart_df = ranked.sort_values(chosen_metric, ascending=directions[chosen_metric]).copy()
    colors = ["#11b9db" if name == best["model"] else "#8a9bb0" for name in chart_df["model"]]
    custom_scores = np.column_stack([chart_df["MAE"], chart_df["MSE"], chart_df["RMSE"], chart_df["R2"]])
    fig = go.Figure(go.Bar(
        x=chart_df[chosen_metric],
        y=chart_df["model"],
        orientation="h",
        marker_color=colors,
        text=[f"{value:.4f}" for value in chart_df[chosen_metric]],
        textposition="outside",
        customdata=custom_scores,
        hovertemplate=(
            "<b>%{y}</b><br>Selected score: %{x:.4f}<br>MAE: %{customdata[0]:.4f}"
            "<br>MSE: %{customdata[1]:.4f}<br>RMSE: %{customdata[2]:.4f}"
            "<br>R2: %{customdata[3]:.4f}<extra></extra>"
        ),
    ))
    fig.update_layout(
        height=max(390, 48 * len(chart_df)),
        margin=dict(l=12, r=45, t=20, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color="#263b53"),
        xaxis_title=labels[chosen_metric],
        yaxis_title="",
        yaxis=dict(autorange="reversed", showgrid=False),
        xaxis=dict(showgrid=True, gridcolor="#e5edf4"),
        bargap=.28,
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown("#### Full held-out comparison")
    table_df = ranked[["model", "stage", "MAE", "MSE", "RMSE", "R2", "Composite rank"]].copy()
    table_df = table_df.rename(columns={"model": "Model version", "stage": "Training stage", "R2": "R2"})
    table_df.insert(0, "Algorithm", table_df["Model version"].map(display_algorithm))
    table_df.insert(1, "Status", "Evaluated")
    if "Gradient Boosting Regressor" not in table_df["Algorithm"].values:
        unavailable = pd.DataFrame([{
            "Algorithm": "Gradient Boosting Regressor",
            "Status": "Not implemented / not evaluated",
            "Model version": "N/A",
            "Training stage": "N/A",
            "MAE": np.nan,
            "MSE": np.nan,
            "RMSE": np.nan,
            "R2": np.nan,
            "Composite rank": np.nan,
        }])
        table_df = pd.concat([table_df, unavailable], ignore_index=True)
    styler = table_df.style.format(
        {"MAE": "{:.4f}", "MSE": "{:.4f}", "RMSE": "{:.4f}", "R2": "{:.4f}", "Composite rank": "{:.2f}"},
        na_rep="N/A",
    )
    winning_name = str(best["model"])
    styler = styler.apply(
        lambda row: ["background-color: #e5faff; font-weight: 700" if row.get("Model version") == winning_name else "" for _ in row],
        axis=1,
    )
    st.dataframe(styler, use_container_width=True, hide_index=True)
    st.markdown(
        '<div class="callout"><b>Result provenance:</b> numerical scores are read from the project evaluation CSV generated from the trained model held-out predictions. Linear Regression, Decision Tree, Random Forest, SVR and KNN have recorded results. Gradient Boosting has no score because it was not implemented in the recorded experiments. MAE and RMSE use Level units; MSE uses squared Level units. The dataset does not document Level as dBm.</div>',
        unsafe_allow_html=True,
    )
    actual_plot = ROOT / "evaluation_results" / "best_model_actual_vs_predicted.png"
    if actual_plot.exists():
        st.image(str(actual_plot), caption="Baseline Random Forest: actual versus predicted held-out values", use_container_width=True)

def analytics_page(data):
    section_heading("Explore the data", "Signal and context analytics", "Filter the dataset and inspect distributions and group-level patterns. The plots describe associations, not causes.")
    if data is None:
        st.warning("Add `raw_dataset.csv` beside app.py to enable interactive analytics.")
        return
    df = data.copy()
    selector_cols = st.columns(3)
    for col, field in zip(selector_cols, ["Operatorname", "NetworkTech", "Mobility"]):
        if field in df.columns:
            options = ["All"] + sorted(df[field].dropna().astype(str).unique().tolist())
            selected = col.selectbox(field, options, key=f"filter_{field}")
            if selected != "All": df = df[df[field].astype(str) == selected]
    m1,m2,m3 = st.columns(3)
    with m1: st.metric("Rows in view", f"{len(df):,}")
    with m2: st.metric("Mean Level", f"{df['Level'].mean():.2f}" if len(df) else "—")
    with m3: st.metric("Median Level", f"{df['Level'].median():.2f}" if len(df) else "—")
    left,right=st.columns(2,gap="large")
    with left:
        fig,ax=plt.subplots(figsize=(7,4)); ax.hist(df["Level"].dropna(),bins=30,color="#12b9d8",edgecolor="white",alpha=.95)
        ax.set(title="Level distribution",xlabel="Level (dataset units)",ylabel="Observation count"); ax.spines[["top","right"]].set_visible(False); ax.grid(axis="y",alpha=.16); fig.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
    with right:
        if "NetworkTech" in df.columns:
            summary=df.groupby("NetworkTech",dropna=False)["Level"].agg(["mean","median","count"]).reset_index()
            fig,ax=plt.subplots(figsize=(7,4)); ax.bar(summary["NetworkTech"].astype(str),summary["mean"],color=["#12b9d8","#193653","#3bd9bf"][:len(summary)])
            ax.set(title="Mean Level by network technology",xlabel="Network technology",ylabel="Mean Level"); ax.spines[["top","right","left"]].set_visible(False); ax.grid(axis="y",alpha=.16); ax.set_axisbelow(True); fig.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
            st.dataframe(summary.rename(columns={"mean":"Mean Level","median":"Median Level","count":"Records"}),hide_index=True,use_container_width=True)
    st.markdown('<div class="callout">`Level` has no documented unit in the supplied CSV. Differences by operator, technology or mobility may reflect the sampled locations, sessions and network context.</div>', unsafe_allow_html=True)


def methodology_page():
    section_heading("How it works", "A leakage-aware modelling workflow", "The pipeline is designed to keep training transformations separate from the held-out test sessions.")
    st.markdown("""
    <div class="content-card">
    <b>1 · Split by session.</b> An 80:20 GroupShuffleSplit held out complete SessionID groups (18 training sessions; 5 test sessions).<br><br>
    <b>2 · Fit preprocessing on training records.</b> Numeric values use median imputation, training-derived IQR clipping and RobustScaler. Categories use most-frequent imputation and one-hot encoding.<br><br>
    <b>3 · Train and compare regressors.</b> Linear Regression, Decision Tree, Random Forest, linear-kernel SVR and KNN use the same held-out split.<br><br>
    <b>4 · Evaluate on held-out sessions.</b> MAE, MSE, RMSE and R² summarize prediction errors and explained variation. Hyperparameter searches use training-fold grouped cross-validation only.
    </div>""", unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="callout"><b>Important scope note:</b> the operational model excludes contemporaneous radio readings such as SNR, CQI and secondary-cell signal measurements. The saved model predicts `Level` in the dataset’s numeric units; those units need confirmation before engineering deployment.</div>', unsafe_allow_html=True)
    st.subheader("Algorithms in the comparison")
    st.write("• **Linear Regression:** linear baseline.  • **Decision Tree:** nonlinear rules.  • **Random Forest:** ensemble of randomized trees.  • **SVR:** linear-kernel support vector regression.  • **KNN:** local-neighbour averaging.")
    st.caption("The baseline Random Forest had the best scores on this single split (RMSE 8.1972, R² 0.4250); this does not establish universal or deployment-level performance.")


def main():
    add_styles()
    data = read_dataset(str(DATA_PATH))
    metrics = read_metrics(str(METRICS_PATH))
    page = sidebar()
    if page == "Home": home_page(data, metrics)
    elif page == "Predict Signal": prediction_page(data, metrics)
    elif page == "Model Comparison": comparison_page(metrics)
    elif page == "Analytics": analytics_page(data)
    elif page == "Methodology": methodology_page()


if __name__ == "__main__":
    main()
