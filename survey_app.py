# survey_app.py
import importlib
import importlib.util
import sys
import os
import tempfile
import uuid
import json
from io import BytesIO
from typing import Optional, Dict, Any, Callable

try:
    import pandas as pd
    import numpy as np
    HAS_PANDAS = True
    HAS_NUMPY = True
except Exception:
    pd = None
    np = None
    HAS_PANDAS = False
    HAS_NUMPY = False

def is_module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False

def lazy_import(name: str):
    if not is_module_available(name):
        return None
    try:
        return importlib.import_module(name)
    except Exception:
        return None

def _ensure_pandas_numpy():
    if not (HAS_PANDAS and HAS_NUMPY):
        raise RuntimeError("This pipeline requires pandas and numpy. Install them to run.")

def read_survey_file_bytes(contents: bytes, filename: str = "") -> 'pd.DataFrame':
    _ensure_pandas_numpy()
    if isinstance(contents, str):
        contents = contents.encode('utf-8')
    filename = (filename or "").lower()
    head = contents[:2048]
    if filename.endswith('.csv') or (not filename and b',' in head):
        return pd.read_csv(BytesIO(contents))
    if filename.endswith(('.xls', '.xlsx', '.xlsm', '.xlsb')):
        return pd.read_excel(BytesIO(contents))
    try:
        return pd.read_csv(BytesIO(contents))
    except Exception:
        return pd.read_excel(BytesIO(contents))

def detect_column_types(df: 'pd.DataFrame') -> Dict[str, str]:
    _ensure_pandas_numpy()
    types = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            types[col] = 'numeric'
        else:
            nunique = int(df[col].nunique(dropna=True))
            types[col] = 'categorical' if nunique < 50 else 'text'
    return types

def impute_missing(df: 'pd.DataFrame', strategy: str = 'median', numeric_cols: Optional[list] = None, n_neighbors: int = 5) -> 'pd.DataFrame':
    _ensure_pandas_numpy()
    df = df.copy()
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    for c in cat_cols:
        mode = df[c].mode(dropna=True)
        if not mode.empty:
            df[c] = df[c].fillna(mode.iloc[0])
    if strategy == 'knn' and len(numeric_cols) > 0:
        if is_module_available('sklearn.impute'):
            skl_imp = lazy_import('sklearn.impute')
            if skl_imp is not None and hasattr(skl_imp, 'KNNImputer'):
                try:
                    KNNImputer = getattr(skl_imp, 'KNNImputer')
                    imputer = KNNImputer(n_neighbors=n_neighbors)
                    df_numeric = pd.DataFrame(imputer.fit_transform(df[numeric_cols]), columns=numeric_cols, index=df.index)
                    df[numeric_cols] = df_numeric
                    return df
                except Exception:
                    pass
        for c in numeric_cols:
            df[c] = df[c].fillna(df[c].median())
        return df
    if strategy == 'mean':
        for c in numeric_cols:
            df[c] = df[c].fillna(df[c].mean())
    if strategy == 'median':
        for c in numeric_cols:
            df[c] = df[c].fillna(df[c].median())
    return df

def detect_outliers_mad(df: 'pd.DataFrame', numeric_cols: Optional[list] = None, thresh: float = 3.5) -> 'pd.Series':
    _ensure_pandas_numpy()
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) == 0:
        return pd.Series([False] * len(df), index=df.index)
    X = df[numeric_cols].copy().fillna(df[numeric_cols].median())
    if is_module_available('sklearn.ensemble'):
        skl_ens = lazy_import('sklearn.ensemble')
        if skl_ens is not None and hasattr(skl_ens, 'IsolationForest'):
            try:
                IsolationForest = getattr(skl_ens, 'IsolationForest')
                iso = IsolationForest(contamination=0.01, random_state=42)
                iso.fit(X)
                preds = iso.predict(X)
                mask = preds == -1
                return pd.Series(mask, index=df.index)
            except Exception:
                pass
    med = X.median()
    mad = (X - med).abs().median().replace(0, 1e-9)
    z = ((X - med).abs() / mad)
    mask = (z > thresh).any(axis=1)
    return pd.Series(mask.values, index=df.index)

def apply_rule_checks(df: 'pd.DataFrame', rules: Optional[list] = None) -> 'pd.Series':
    _ensure_pandas_numpy()
    if not rules:
        return pd.Series([None] * len(df), index=df.index)
    flags = pd.DataFrame(index=df.index)
    for idx, rule in enumerate(rules):
        try:
            flags[f'rule_{idx}'] = df.eval(rule)
        except Exception:
            flags[f'rule_{idx}'] = False
    def combine_row(r):
        failed = [i for i, val in enumerate(r) if val]
        return failed if failed else None
    return flags.apply(lambda row: combine_row(row), axis=1)

def normalize_weights(weights: 'np.ndarray') -> 'np.ndarray':
    _ensure_pandas_numpy()
    weights = np.array(weights, dtype=float)
    n = len(weights)
    s = weights.sum()
    if s == 0:
        return np.ones_like(weights)
    return weights * (n / s)

def rake_weights(df: 'pd.DataFrame', weight_col: str, population_margins: Dict[str, Dict[Any, float]], max_iter: int = 50, tol: float = 1e-6) -> 'np.ndarray':
    _ensure_pandas_numpy()
    if weight_col not in df.columns:
        raise ValueError("weight_col not found")
    w = df[weight_col].astype(float).fillna(1.0).values
    margins_prop = {}
    for col, margin in population_margins.items():
        total = sum(margin.values())
        margins_prop[col] = {k: (v / total if total > 0 else 0.0) for k, v in margin.items()}
    for _ in range(max_iter):
        max_diff = 0.0
        for col, margin_prop in margins_prop.items():
            sum_w = w.sum() if w.sum() != 0 else 1.0
            for cat, desired_prop in margin_prop.items():
                mask = (df[col] == cat).values
                curr_prop = w[mask].sum() / sum_w if mask.any() else 0.0
                factor = (desired_prop / curr_prop) if curr_prop > 0 else 1.0
                w[mask] = w[mask] * factor
                max_diff = max(max_diff, abs(factor - 1.0))
        w = normalize_weights(w)
        if max_diff < tol:
            break
    return w

def bootstrap_replicate_weights(df: 'pd.DataFrame', weight_col: str = None, n_reps: int = 500, strat_col: Optional[str] = None, random_state: Optional[int] = None) -> 'np.ndarray':
    _ensure_pandas_numpy()
    rng = np.random.default_rng(random_state)
    n = len(df)
    base_weights = None
    if weight_col and weight_col in df.columns:
        base_weights = df[weight_col].astype(float).values
    else:
        base_weights = np.ones(n)
    reps = np.zeros((n_reps, n), dtype=float)
    if strat_col and strat_col in df.columns:
        groups = df.groupby(strat_col).indices
        for r in range(n_reps):
            w = np.zeros(n, dtype=float)
            for grp, idxs in groups.items():
                idxs = np.array(idxs)
                draw = rng.choice(idxs, size=len(idxs), replace=True)
                counts = np.bincount(draw, minlength=n)
                w += counts
            reps[r, :] = w * base_weights
    else:
        for r in range(n_reps):
            draw = rng.choice(np.arange(n), size=n, replace=True)
            counts = np.bincount(draw, minlength=n)
            reps[r, :] = counts * base_weights
    return reps

def jackknife_replicate_weights(df: 'pd.DataFrame', weight_col: str = None) -> 'np.ndarray':
    _ensure_pandas_numpy()
    n = len(df)
    if weight_col and weight_col in df.columns:
        base = df[weight_col].astype(float).values
    else:
        base = np.ones(n)
    reps = np.zeros((n, n), dtype=float)
    for i in range(n):
        w = base.copy()
        w[i] = 0.0
        s = w.sum()
        if s > 0:
            w = w * ((n - 1) / s)
        reps[i, :] = w
    return reps

def replicate_variance_estimate(point_estimator: Callable[[pd.Series, np.ndarray], float], series: 'pd.Series', base_weights: 'np.ndarray', replicate_weights: 'np.ndarray') -> float:
    point = point_estimator(series, base_weights)
    R = replicate_weights.shape[0]
    rep_ests = np.zeros(R, dtype=float)
    for r in range(R):
        w = replicate_weights[r, :]
        rep_ests[r] = point_estimator(series, w)
    var = rep_ests.var(ddof=1)
    return float(var)

def weighted_mean(series: 'pd.Series', weights: 'np.ndarray') -> float:
    _ensure_pandas_numpy()
    w = np.array(weights, dtype=float)
    y = series.fillna(series.mean()).values
    sum_w = w.sum()
    if sum_w == 0:
        return float('nan')
    return float((w * y).sum() / sum_w)

def estimate_variance_of_mean(series: 'pd.Series', weights: 'np.ndarray') -> float:
    _ensure_pandas_numpy()
    w = np.array(weights, dtype=float)
    y = series.fillna(series.mean()).values
    sum_w = w.sum()
    if sum_w == 0:
        return 0.0
    ybar = (w * y).sum() / sum_w
    num = (w ** 2 * (y - ybar) ** 2).sum()
    denom = sum_w ** 2
    return float(num / denom)

def margin_of_error_from_variance(var: float, z: float = 1.96) -> float:
    return float(z * (var ** 0.5))

def plot_variable_histogram(series: 'pd.Series', outpath: str):
    _ensure_pandas_numpy()
    if not is_module_available('matplotlib'):
        raise RuntimeError('Plotting is unavailable: matplotlib not installed')
    mpl = lazy_import('matplotlib.pyplot')
    if mpl is None:
        raise RuntimeError('Plotting failed to import matplotlib.pyplot')
    vals = series.dropna().values
    mpl.figure()
    try:
        mpl.hist(vals, bins=20)
    except Exception:
        try:
            counts, bins = np.histogram(vals, bins=20)
            mpl.plot(bins[:-1], counts)
        except Exception:
            pass
    try:
        mpl.tight_layout()
    except Exception:
        pass
    mpl.savefig(outpath)
    try:
        mpl.close()
    except Exception:
        pass

def generate_html_report(summary: Dict[str, Any], plots: Dict[str, str]) -> str:
    if is_module_available('jinja2'):
        jinja = lazy_import('jinja2')
        if jinja is not None and hasattr(jinja, 'Template'):
            Template = getattr(jinja, 'Template')
            template_text = """
            <html>
            <head><meta charset="utf-8"><title>Survey Report</title></head>
            <body>
            <h1>Survey Processing Report</h1>
            <h2>Input summary</h2>
            <pre>{{ input_summary }}</pre>
            <h2>Processing steps</h2>
            <pre>{{ steps }}</pre>
            <h2>Estimates</h2>
            {% for name, est in estimates.items() %}
              <h3>{{ name }}</h3>
              <ul>
                <li>Estimate: {{ est['estimate'] }}</li>
                <li>Standard error: {{ est['se'] }}</li>
                <li>Margin of error (95%): {{ est['moe_95'] }}</li>
              </ul>
            {% endfor %}
            <h2>Plots</h2>
            {% for p in plots.values() %}
              <div><img src="{{ p }}" style="max-width:600px;"></div>
            {% endfor %}
            </body>
            </html>
            """
            try:
                t = Template(template_text)
                html = t.render(input_summary=json.dumps(summary.get('input', {}), indent=2), steps=json.dumps(summary.get('steps', {}), indent=2), estimates=summary.get('estimates', {}), plots=plots)
                return html
            except Exception:
                pass
    html = '<html><head><meta charset="utf-8"><title>Survey Report</title></head><body>'
    html += '<h1>Survey Processing Report</h1>'
    html += '<h2>Input summary</h2><pre>' + json.dumps(summary.get('input', {}), indent=2) + '</pre>'
    html += '<h2>Processing steps</h2><pre>' + json.dumps(summary.get('steps', {}), indent=2) + '</pre>'
    html += '<h2>Estimates</h2>'
    for name, est in summary.get('estimates', {}).items():
        html += f"<h3>{name}</h3><ul><li>Estimate: {est['estimate']}</li><li>Standard error: {est['se']}</li><li>Margin of error (95%): {est['moe_95']}</li></ul>"
    if plots:
        html += '<h2>Plots</h2>'
        for p in plots.values():
            html += f'<div><img src="{p}" style="max-width:600px;"></div>'
    html += '</body></html>'
    return html

def generate_pdf_from_html_string(html_str: str, out_path: str) -> (bool, Optional[str]):
    if not is_module_available('weasyprint'):
        return False, 'weasyprint not installed'
    weasy = lazy_import('weasyprint')
    if weasy is None or not hasattr(weasy, 'HTML'):
        return False, 'weasyprint failed to import'
    try:
        HTML = getattr(weasy, 'HTML')
        HTML(string=html_str).write_pdf(out_path)
        return True, None
    except Exception as e:
        return False, str(e)

def process_pipeline(file_bytes: bytes, filename: str = "", config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    _ensure_pandas_numpy()
    if config is None:
        config = {}
    df = read_survey_file_bytes(file_bytes, filename)
    summary: Dict[str, Any] = {'input': {'rows': int(df.shape[0]), 'cols': int(df.shape[1])}, 'steps': {}, 'estimates': {}}
    try:
        col_types = detect_column_types(df)
    except Exception:
        col_types = {}
    summary['steps']['detected_types'] = col_types
    impute_cfg = (config.get('impute') or {})
    strategy = impute_cfg.get('strategy', 'median')
    numeric_cols = impute_cfg.get('numeric_cols', None)
    n_neighbors = int(impute_cfg.get('n_neighbors', 5))
    df_clean = impute_missing(df, strategy=strategy, numeric_cols=numeric_cols, n_neighbors=n_neighbors)
    summary['steps']['imputation'] = {'strategy': strategy, 'numeric_cols': numeric_cols}
    out_cfg = (config.get('outlier') or {})
    thresh = float(out_cfg.get('thresh', 3.5))
    out_mask = detect_outliers_mad(df_clean, numeric_cols=numeric_cols, thresh=thresh)
    df_clean['_is_outlier'] = out_mask
    summary['steps']['outlier'] = {'method': 'mad', 'n_outliers': int(out_mask.sum())}
    rules = config.get('rules', [])
    df_clean['_rule_flags'] = apply_rule_checks(df_clean, rules=rules)
    summary['steps']['rules'] = {'rules': rules, 'n_flagged': int(df_clean['_rule_flags'].notnull().sum())}
    weight_col = config.get('weight_col', None)
    if weight_col and weight_col in df_clean.columns:
        weights = df_clean[weight_col].astype(float).fillna(1.0).values
    else:
        weights = np.ones(len(df_clean))
    weights = normalize_weights(weights)
    df_clean['_weights_initial'] = weights
    pop_margins = config.get('population_margins', None)
    if pop_margins:
        try:
            tmp_df = df_clean.copy()
            tmp_df['_w'] = weights
            adjusted = rake_weights(tmp_df, weight_col='_w', population_margins=pop_margins)
            df_clean['_weights_final'] = adjusted
            used_weights = adjusted
            summary['steps']['weighting'] = {'method': 'raking', 'population_margins': list(pop_margins.keys())}
        except Exception:
            df_clean['_weights_final'] = weights
            used_weights = weights
            summary['steps']['weighting'] = {'method': 'normalized', 'note': 'raking failed'}
    else:
        df_clean['_weights_final'] = weights
        used_weights = weights
        summary['steps']['weighting'] = {'method': 'normalized', 'note': 'no population margins provided'}
    estimates_cfg = config.get('estimates', []) or []
    estimates_out = {}
    plots = {}
    tmpdir = tempfile.mkdtemp()
    variance_method = config.get('variance_method', 'analytic')
    replicate_method = config.get('replicate_method', 'bootstrap')
    replicate_params = config.get('replicate_params', {'n_reps': 500})
    for est in estimates_cfg:
        name = est.get('name') or est.get('variable')
        var = est.get('variable')
        etype = est.get('type', 'mean')
        if var not in df_clean.columns:
            continue
        if etype == 'mean':
            est_val = weighted_mean(df_clean[var], used_weights)
            if variance_method == 'analytic':
                var_est = estimate_variance_of_mean(df_clean[var], used_weights)
            else:
                base_w = used_weights
                if replicate_method == 'bootstrap':
                    reps = bootstrap_replicate_weights(df_clean, weight_col=None if weight_col is None else None, n_reps=int(replicate_params.get('n_reps', 500)), strat_col=replicate_params.get('strat_col', None), random_state=replicate_params.get('random_state', None))
                else:
                    reps = jackknife_replicate_weights(df_clean, weight_col=None if weight_col is None else None)
                var_est = replicate_variance_estimate(weighted_mean, df_clean[var], base_w, reps)
            se = float(np.sqrt(var_est))
            moe = float(margin_of_error_from_variance(var_est))
            estimates_out[name] = {'estimate': float(est_val), 'se': se, 'moe_95': moe}
            try:
                ppath = os.path.join(tmpdir, f'{uuid.uuid4().hex}.png')
                try:
                    plot_variable_histogram(df_clean[var], ppath)
                    plots[name] = ppath
                except Exception:
                    pass
            except Exception:
                pass
        elif etype == 'proportion':
            value = est.get('value')
            prop = float(( (used_weights * (df_clean[var] == value).astype(float)).sum() ) / used_weights.sum()) if used_weights.sum() != 0 else 0.0
            sum_w = used_weights.sum()
            n_eff = (used_weights.sum() ** 2) / (used_weights ** 2).sum() if (used_weights ** 2).sum() != 0 else 0
            var_prop = prop * (1 - prop) / n_eff if n_eff > 0 else 0.0
            se = float(np.sqrt(var_prop))
            moe = float(margin_of_error_from_variance(var_prop))
            estimates_out[name] = {'estimate': float(prop), 'se': se, 'moe_95': moe}
    summary['estimates'] = estimates_out
    artifacts = {'df_clean': df_clean, 'summary': summary, 'plots': plots}
    html = generate_html_report(summary, plots)
    html_path = os.path.join(tmpdir, 'report.html')
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)
    artifacts['report_html_path'] = html_path
    if config.get('export_pdf', False):
        pdf_path = os.path.join(tmpdir, 'report.pdf')
        ok, err = generate_pdf_from_html_string(html, pdf_path)
        if ok:
            artifacts['report_pdf_path'] = pdf_path
        else:
            artifacts['pdf_error'] = err
    return artifacts

if is_module_available('fastapi'):
    fastapi = lazy_import('fastapi')
    from fastapi import FastAPI, File, UploadFile, Form
    from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
    app = FastAPI(title='Survey Processor')
    @app.post('/process')
    async def process_endpoint(file: UploadFile = File(...), config_json: str = Form(None)):
        try:
            contents = await file.read()
            df = read_survey_file_bytes(contents, file.filename)
        except Exception as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        try:
            cfg = json.loads(config_json) if config_json else {}
        except Exception:
            return JSONResponse({'error': 'config_json invalid JSON'}, status_code=400)
        artifacts = process_pipeline(contents, filename=file.filename, config=cfg)
        resp = {'summary': artifacts.get('summary', {})}
        if artifacts.get('report_html_path'):
            resp['report_html_path'] = artifacts['report_html_path']
        if artifacts.get('report_pdf_path'):
            resp['report_pdf_path'] = artifacts['report_pdf_path']
        if artifacts.get('pdf_error'):
            resp['pdf_error'] = artifacts['pdf_error']
        return JSONResponse(resp)
    @app.get('/', response_class=HTMLResponse)
    async def index():
        return HTMLResponse('<h2>Survey Processor</h2><p>POST /process with file and config_json</p>')

if is_module_available('streamlit'):
    import streamlit as st
    def _streamlit_ui():
        st.set_page_config(page_title="Survey Processor", layout="wide")
        st.title("Survey Processor — Streamlit UI")
        st.markdown("Upload a CSV/XLSX file, configure options, and run the pipeline.")
        uploaded = st.file_uploader("Survey file (CSV/Excel)", type=["csv", "xls", "xlsx"])
        with st.expander("Imputation settings"):
            impute_strategy = st.selectbox("Imputation strategy", ["knn", "mean", "median"], index=0)
            n_neighbors = st.number_input("KNN neighbors", min_value=1, max_value=20, value=5)
        with st.expander("Outlier detection"):
            thresh = st.slider("MAD threshold", min_value=1.0, max_value=10.0, value=3.5, step=0.1)
        with st.expander("Rule checks"):
            st.markdown("Enter pandas-eval expressions, one per line (e.g., AGE < 0)")
            rules_text = st.text_area("Rules", value="", height=120)
        with st.expander("Weighting & raking"):
            weight_col = st.text_input("Weight column (leave blank to use equal weights)", value="")
            st.markdown("Population margins JSON (optional)")
            pop_margins_text = st.text_area("Population margins JSON", value="", height=120)
        with st.expander("Estimates"):
            est_type = st.selectbox("Estimate type", ["mean", "proportion"])
        export_pdf = st.checkbox("Export PDF (WeasyPrint)", value=False)
        if uploaded is not None:
            try:
                contents = uploaded.read()
                df = read_survey_file_bytes(contents, uploaded.name)
            except Exception as e:
                st.error(f"Failed to read file: {e}")
                st.stop()
            st.success(f"Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns")
            st.dataframe(df.head(200))
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
            if est_type == "mean":
                est_var = st.selectbox("Numeric variable", options=[None] + numeric_cols, index=1 if len(numeric_cols) > 0 else 0)
            else:
                est_var = st.selectbox("Categorical variable", options=[None] + cat_cols, index=1 if len(cat_cols) > 0 else 0)
                prop_value = st.text_input("Value for proportion", value="")
            if st.button("Run pipeline"):
                rules = [r.strip() for r in (rules_text or "").splitlines() if r.strip()]
                pop_margins = None
                if pop_margins_text.strip():
                    try:
                        pop_margins = json.loads(pop_margins_text)
                    except Exception as e:
                        st.error(f"population_margins JSON invalid: {e}")
                        pop_margins = None
                cfg = {
                    "impute": {"strategy": impute_strategy, "n_neighbors": int(n_neighbors)},
                    "outlier": {"thresh": float(thresh)},
                    "rules": rules,
                    "weight_col": weight_col if weight_col.strip() else None,
                    "population_margins": pop_margins,
                    "estimates": [],
                    "export_pdf": export_pdf,
                }
                if est_type == "mean" and est_var:
                    cfg["estimates"].append({"name": f"{est_var}_mean", "variable": est_var, "type": "mean"})
                if est_type == "proportion" and est_var and prop_value != "":
                    cfg["estimates"].append({"name": f"{est_var}_eq_{prop_value}", "variable": est_var, "type": "proportion", "value": prop_value})
                with st.spinner("Processing..."):
                    try:
                        artifacts = process_pipeline(contents, uploaded.name, cfg)
                    except Exception as e:
                        st.exception(e)
                        st.stop()
                summary = artifacts.get("summary", {})
                plots = artifacts.get("plots", {})
                st.subheader("Summary")
                st.json(summary)
                st.subheader("Cleaned Data (first 200 rows)")
                st.dataframe(artifacts.get("df_clean").head(200))
                if plots:
                    st.subheader("Plots")
                    for name, ppath in plots.items():
                        try:
                            st.image(ppath, caption=name)
                        except Exception:
                            st.write(f"Plot {name} saved at {ppath}")
                html = generate_html_report(summary, plots)
                st.download_button("Download HTML report", data=html, file_name="survey_report.html", mime="text/html")
                if export_pdf:
                    ok, err = generate_pdf_from_html_string(html, os.path.join(tempfile.mkdtemp(), "report.pdf"))
                    if ok:
                        pdf_path = os.path.join(tempfile.mkdtemp(), "report.pdf")
                        ok2, err2 = generate_pdf_from_html_string(html, pdf_path)
                        if ok2:
                            with open(pdf_path, "rb") as f:
                                pdf_bytes = f.read()
                            st.download_button("Download PDF report", data=pdf_bytes, file_name="survey_report.pdf", mime="application/pdf")
                        else:
                            st.error(f"PDF conversion failed: {err2}")
                    else:
                        st.error(f"PDF conversion unavailable: {err}")
    try:
        _streamlit_ui()
    except Exception:
        pass

def _make_sample_df():
    _ensure_pandas_numpy()
    df = pd.DataFrame({
        'AGE': [25, 30, None, 45, 22, 38, 1000],
        'INCOME': [50000, 60000, 55000, None, 30000, 45000, 999999],
        'GENDER': ['M', 'F', 'F', 'M', None, 'M', 'F'],
        'wt': [1, 1, 1, 1, 1, 1, 1]
    })
    return df

def run_tests():
    if not (HAS_PANDAS and HAS_NUMPY):
        print("Skipping tests: pandas/numpy required")
        return
    print("Running basic pipeline tests...")
    df = _make_sample_df()
    b = df.to_csv(index=False).encode('utf-8')
    cfg = {'impute': {'strategy': 'median'}, 'estimates': [{'name': 'age_mean', 'variable': 'AGE', 'type': 'mean'}]}
    artifacts = process_pipeline(b, 'sample.csv', cfg)
    print("Summary:", json.dumps(artifacts.get('summary', {}), indent=2))
    print("Tests finished.")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        run_tests()
    else:
        if not is_module_available('streamlit'):
            print("Streamlit not detected. To run the UI: install streamlit and run 'streamlit run survey_app.py'")
        else:
            print("If you started via 'streamlit run survey_app.py' the UI is already running.")

