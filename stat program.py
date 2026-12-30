import io
import itertools
import warnings
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, brier_score_loss, r2_score, mean_squared_error
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="AutoStats Studio",
    page_icon="📊",
    layout="wide",
)

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================
def infer_variable_types(df, exclude_cols):
    cont_vars, cat_vars = [], []
    for col in df.columns:
        if col in exclude_cols:
            continue
        series = df[col].dropna()
        if series.empty:
            continue
        if pd.api.types.is_numeric_dtype(series) and series.nunique() > 5:
            cont_vars.append(col)
        elif 2 <= series.nunique() <= 15:
            cat_vars.append(col)
    return cont_vars, cat_vars


def safe_shapiro(vals):
    vals = pd.Series(vals).dropna()
    if len(vals) < 3:
        return np.nan, np.nan
    sample = vals.sample(5000, random_state=42) if len(vals) > 5000 else vals
    w, p = stats.shapiro(sample)
    return float(w), float(p)


def calc_diag_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    ppv = tp / (tp + fp) if (tp + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    acc = (tp + tn) / len(y_true)
    return sens, spec, ppv, npv, acc


def welch_anova(groups):
    """One-way Welch's ANOVA for unequal variances (3+ groups)."""
    k = len(groups)
    ns = np.array([len(g) for g in groups], dtype=float)
    means = np.array([np.mean(g) for g in groups], dtype=float)
    vars_ = np.array([np.var(g, ddof=1) for g in groups], dtype=float)
    if np.any(vars_ == 0):
        return np.nan, np.nan
    w = ns / vars_
    w_sum = np.sum(w)
    grand_mean = np.sum(w * means) / w_sum
    num = np.sum(w * (means - grand_mean) ** 2) / (k - 1)
    tmp = np.sum(((1 - w / w_sum) ** 2) / (ns - 1))
    denom = 1 + (2 * (k - 2) / (k ** 2 - 1)) * tmp
    f_stat = num / denom
    df1 = k - 1
    df2 = (k ** 2 - 1) / (3 * tmp) if tmp > 0 else np.nan
    p_val = 1 - stats.f.cdf(f_stat, df1, df2) if np.isfinite(df2) else np.nan
    return float(f_stat), float(p_val)


def run_two_group_test(g0, g1, test_name):
    n0, n1 = len(g0), len(g1)
    if test_name == "Student's t-test":
        stat, p = stats.ttest_ind(g0, g1, equal_var=True)
        s_pool = np.sqrt(((n0 - 1) * g0.var(ddof=1) + (n1 - 1) * g1.var(ddof=1)) / max(n0 + n1 - 2, 1))
        d = (g1.mean() - g0.mean()) / s_pool if s_pool > 0 else 0.0
        g = d * (1 - 3 / (4 * (n0 + n1 - 2) - 1)) if (n0 + n1 - 2) > 1 else d
        eff = f"Hedges' g = {g:+.3f}"
        s0, s1 = f"{g0.mean():.2f} ± {g0.std():.2f}", f"{g1.mean():.2f} ± {g1.std():.2f}"
        metric = "Mean ± SD"
    elif test_name == "Welch's t-test":
        stat, p = stats.ttest_ind(g0, g1, equal_var=False)
        s_pool = np.sqrt((g0.var(ddof=1) + g1.var(ddof=1)) / 2)
        d = (g1.mean() - g0.mean()) / s_pool if s_pool > 0 else 0.0
        eff = f"Cohen's d = {d:+.3f}"
        s0, s1 = f"{g0.mean():.2f} ± {g0.std():.2f}", f"{g1.mean():.2f} ± {g1.std():.2f}"
        metric = "Mean ± SD"
    else:  # Mann-Whitney U
        stat, p = stats.mannwhitneyu(g0, g1, alternative="two-sided")
        r_rb = (2 * (n0 * n1 - stat)) / (n0 * n1) - 1
        eff = f"r_rb = {r_rb:+.3f}"
        s0 = f"{g0.median():.2f} ({np.percentile(g0, 25):.2f}–{np.percentile(g0, 75):.2f})"
        s1 = f"{g1.median():.2f} ({np.percentile(g1, 25):.2f}–{np.percentile(g1, 75):.2f})"
        metric = "Median (IQR)"
    return stat, float(p), eff, s0, s1, metric


def run_multi_group_test(groups, test_name):
    if test_name == "One-Way ANOVA":
        stat, p = stats.f_oneway(*groups)
        all_vals = np.concatenate(groups)
        grand_mean = np.mean(all_vals)
        ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
        ss_total = np.sum((all_vals - grand_mean) ** 2)
        eta2 = ss_between / ss_total if ss_total > 0 else 0.0
        eff = f"η² = {eta2:.3f}"
        metric = "Mean ± SD"
    elif test_name == "Welch's ANOVA":
        stat, p = welch_anova(groups)
        eff = "See group means"
        metric = "Mean ± SD"
    else:  # Kruskal-Wallis
        stat, p = stats.kruskal(*groups)
        n = sum(len(g) for g in groups)
        k = len(groups)
        eps2 = (stat - k + 1) / (n - k) if (n - k) > 0 else 0.0
        eff = f"ε² = {max(eps2, 0.0):.3f}"
        metric = "Median (IQR)"
    return stat, float(p), eff, metric


def calc_corr_with_pvals(df_num, method="spearman"):
    cols = df_num.columns
    n = len(cols)
    r_mat = pd.DataFrame(np.eye(n), index=cols, columns=cols)
    p_mat = pd.DataFrame(np.zeros((n, n)), index=cols, columns=cols)
    for i in range(n):
        for j in range(i + 1, n):
            sub = df_num[[cols[i], cols[j]]].dropna()
            if len(sub) < 3:
                r, p = np.nan, np.nan
            elif method == "pearson":
                r, p = stats.pearsonr(sub.iloc[:, 0], sub.iloc[:, 1])
            elif method == "kendall":
                r, p = stats.kendalltau(sub.iloc[:, 0], sub.iloc[:, 1])
            else:
                r, p = stats.spearmanr(sub.iloc[:, 0], sub.iloc[:, 1])
            r_mat.iloc[i, j] = r_mat.iloc[j, i] = r
            p_mat.iloc[i, j] = p_mat.iloc[j, i] = p
    return r_mat, p_mat


def to_excel_bytes(sheets_dict):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, table in sheets_dict.items():
            if table is not None and isinstance(table, pd.DataFrame) and not table.empty:
                safe_name = name[:31]
                table.to_excel(writer, sheet_name=safe_name, index=False)
    buf.seek(0)
    return buf


# ==============================================================================
# SIDEBAR: DATA UPLOAD & CONFIGURATION
# ==============================================================================
st.title("📊 AutoStats Studio")
st.caption(
    "Automated hypothesis testing with normality diagnostics, alternative-test switching, "
    "correlation analysis, and adaptive regression modeling."
)

with st.sidebar:
    st.header("1. Upload Data")
    uploaded_file = st.file_uploader("Upload Excel or CSV", type=["xlsx", "xls", "csv"])
    if uploaded_file is None:
        st.info("Upload an `.xlsx`, `.xls`, or `.csv` file to begin.")
        st.stop()

    if uploaded_file.name.lower().endswith(".csv"):
        df_raw = pd.read_csv(uploaded_file)
    else:
        xls = pd.ExcelFile(uploaded_file)
        sheet = st.selectbox("Select Excel sheet", xls.sheet_names)
        df_raw = pd.read_excel(uploaded_file, sheet_name=sheet)

    st.header("2. Analysis Setup")
    alpha = st.slider("Significance level (α)", 0.01, 0.10, 0.05, 0.01)
    mt_method = st.selectbox(
        "Multiple-testing correction",
        ["fdr_bh", "bonferroni", "holm", "None"],
        format_func=lambda x: {
            "fdr_bh": "Benjamini-Hochberg (FDR)",
            "bonferroni": "Bonferroni",
            "holm": "Holm-Bonferroni",
            "None": "None (Raw p-values)",
        }[x],
    )

    all_cols = list(df_raw.columns)
    target_col = st.selectbox(
        "Target / Grouping Variable (optional)",
        options=["<None — Explore / Correlate Only>"] + all_cols,
    )
    has_target = target_col != "<None — Explore / Correlate Only>"

    default_exclude = [c for c in all_cols if c.lower() in {"id", "patient_id", "subject_id", "index"}]
    exclude_cols = st.multiselect(
        "Columns to exclude",
        options=[c for c in all_cols if c != target_col],
        default=[c for c in default_exclude if c != target_col],
    )

    auto_cont, auto_cat = infer_variable_types(df_raw, set(exclude_cols) | ({target_col} if has_target else set()))

    with st.expander("Adjust variable types", expanded=False):
        selectable = [c for c in all_cols if c not in exclude_cols and c != target_col]
        cont_vars = st.multiselect("Continuous variables", options=selectable, default=auto_cont)
        cat_vars = st.multiselect(
            "Categorical variables",
            options=[c for c in selectable if c not in cont_vars],
            default=[c for c in auto_cat if c not in cont_vars],
        )

# Prepare working dataframe and classify target
df = df_raw.copy()
target_type = "none"
positive_label = None
group_labels = []

if has_target:
    df = df.dropna(subset=[target_col]).copy()
    uniq_vals = df[target_col].dropna().unique()
    n_uniq = len(uniq_vals)
    if n_uniq == 2:
        target_type = "binary"
        with st.sidebar:
            positive_label = st.selectbox(
                f"Positive / Event value for '{target_col}'",
                options=list(uniq_vals),
                index=min(1, len(uniq_vals) - 1),
            )
        df["_y"] = (df[target_col] == positive_label).astype(int)
        group_labels = [0, 1]
    elif pd.api.types.is_numeric_dtype(df[target_col]) and n_uniq > 5:
        target_type = "continuous"
        df["_y"] = pd.to_numeric(df[target_col], errors="coerce")
    elif 3 <= n_uniq <= 15:
        target_type = "multiclass"
        df["_y"] = df[target_col].astype(str)
        group_labels = sorted(df["_y"].unique().tolist())
    else:
        st.warning(
            f"Target '{target_col}' has {n_uniq} unique values and is not numeric. "
            "Switching to exploration/correlation mode."
        )
        has_target = False
        target_type = "none"

# Storage for Excel export
export_sheets = {}

# Quick summary metrics
m1, m2, m3, m4 = st.columns(4)
m1.metric("Rows (valid)", len(df))
m2.metric("Continuous Vars", len(cont_vars))
m3.metric("Categorical Vars", len(cat_vars))
if target_type == "binary":
    ev = int(df["_y"].sum())
    m4.metric("Events (y=1)", f"{ev} ({ev/len(df)*100:.1f}%)")
elif target_type == "continuous":
    m4.metric("Target Mean ± SD", f"{df['_y'].mean():.2f} ± {df['_y'].std():.2f}")
elif target_type == "multiclass":
    m4.metric("Groups", len(group_labels))
else:
    m4.metric("Mode", "Explore / Correlate")

# ==============================================================================
# TABS
# ==============================================================================
tab_overview, tab_tests, tab_corr, tab_model, tab_export = st.tabs([
    "1. Data & Normality",
    "2. Hypothesis Tests",
    "3. Correlations",
    "4. Modeling & Selection",
    "5. Export Excel",
])

# ------------------------------------------------------------------------------
# TAB 1: DATA OVERVIEW & NORMALITY DIAGNOSTICS
# ------------------------------------------------------------------------------
with tab_overview:
    st.subheader("Dataset Preview")
    st.dataframe(df_raw.head(20), use_container_width=True)

    missing_df = pd.DataFrame({
        "Column": df.columns,
        "Type": [str(df[c].dtype) for c in df.columns],
        "Missing_n": [int(df[c].isna().sum()) for c in df.columns],
        "Missing_%": [round(df[c].isna().mean() * 100, 1) for c in df.columns],
        "Unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
    with st.expander("Missing values & column summary"):
        st.dataframe(missing_df, use_container_width=True)
    export_sheets["Data_Summary"] = missing_df

    st.subheader("Normality & Variance Diagnostics")
    norm_rows = []
    norm_lookup = {}

    for col in cont_vars:
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(vals) < 3:
            continue
        w_all, p_sw_all = safe_shapiro(vals)
        skew_val = float(stats.skew(vals, bias=False)) if len(vals) > 2 else np.nan
        kurt_val = float(stats.kurtosis(vals, bias=False)) if len(vals) > 3 else np.nan

        p_lev = np.nan
        eq_var = True
        group_sw_ok = True
        if target_type in ("binary", "multiclass"):
            sub = df[["_y", col]].copy()
            sub[col] = pd.to_numeric(sub[col], errors="coerce")
            sub = sub.dropna()
            groups = [sub[sub["_y"] == g][col].values for g in group_labels if len(sub[sub["_y"] == g]) >= 3]
            if len(groups) >= 2:
                _, p_lev = stats.levene(*groups)
                eq_var = bool(p_lev > alpha)
                group_sw_ok = all(safe_shapiro(g)[1] > alpha for g in groups if not np.isnan(safe_shapiro(g)[1]))
        is_normal = (not np.isnan(p_sw_all)) and (p_sw_all > alpha) and group_sw_ok

        # Recommended & 2nd-most-relevant tests
        if target_type == "binary":
            if is_normal and eq_var:
                rec_test, alt_test = "Student's t-test", "Welch's t-test"
            elif is_normal and not eq_var:
                rec_test, alt_test = "Welch's t-test", "Mann-Whitney U"
            else:
                rec_test, alt_test = "Mann-Whitney U", "Welch's t-test"
        elif target_type == "multiclass":
            if is_normal and eq_var:
                rec_test, alt_test = "One-Way ANOVA", "Welch's ANOVA"
            elif is_normal and not eq_var:
                rec_test, alt_test = "Welch's ANOVA", "Kruskal-Wallis"
            else:
                rec_test, alt_test = "Kruskal-Wallis", "Welch's ANOVA"
        else:
            rec_test = "Pearson r" if is_normal else "Spearman ρ"
            alt_test = "Spearman ρ" if is_normal else "Kendall's τ"

        norm_lookup[col] = {
            "is_normal": is_normal,
            "eq_var": eq_var,
            "rec_test": rec_test,
            "alt_test": alt_test,
        }
        norm_rows.append({
            "Variable": col,
            "n": len(vals),
            "Shapiro_W": round(w_all, 3) if np.isfinite(w_all) else np.nan,
            "Shapiro_p": round(p_sw_all, 4) if np.isfinite(p_sw_all) else np.nan,
            "Skewness": round(skew_val, 2),
            "Kurtosis": round(kurt_val, 2),
            "Levene_p": round(p_lev, 4) if np.isfinite(p_lev) else "-",
            "Distribution": "Normal" if is_normal else "Non-Normal",
            "Recommended_Test": rec_test,
            "Second_Best_Test": alt_test,
        })

    norm_df = pd.DataFrame(norm_rows)
    if not norm_df.empty:
        st.dataframe(norm_df, use_container_width=True)
        export_sheets["Normality_Diagnostics"] = norm_df

        st.markdown("#### Visual Distribution & Q-Q Check")
        inspect_col = st.selectbox("Inspect variable", cont_vars)
        c1, c2 = st.columns(2)
        with c1:
            fig_hist = px.histogram(
                df, x=inspect_col, marginal="box", nbins=25,
                title=f"Distribution of {inspect_col}",
                color=target_col if target_type in ("binary", "multiclass") else None,
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        with c2:
            vals = pd.to_numeric(df[inspect_col], errors="coerce").dropna()
            (osm, osr), (slope, intercept, _) = stats.probplot(vals, dist="norm")
            fig_qq = go.Figure()
            fig_qq.add_trace(go.Scatter(x=osm, y=osr, mode="markers", name="Data"))
            fig_qq.add_trace(go.Scatter(
                x=osm, y=slope * osm + intercept, mode="lines", name="Normal Reference"
            ))
            fig_qq.update_layout(title=f"Normal Q-Q Plot: {inspect_col}", xaxis_title="Theoretical Quantiles", yaxis_title="Ordered Values")
            st.plotly_chart(fig_qq, use_container_width=True)
    else:
        st.info("No continuous variables detected.")

# ------------------------------------------------------------------------------
# TAB 2: AUTOMATIC HYPOTHESIS TESTING (+ ALTERNATIVE TEST SELECTOR)
# ------------------------------------------------------------------------------
with tab_tests:
    if target_type not in ("binary", "multiclass"):
        st.info(
            "Select a **binary** or **multi-group categorical** target in the sidebar to run "
            "automatic group-comparison tests. For continuous targets, check the **Correlations** "
            "and **Modeling & Selection** tabs."
        )
    else:
        st.subheader(
            f"Continuous Variables vs. '{target_col}' "
            f"({'2 groups' if target_type == 'binary' else f'{len(group_labels)} groups'})"
        )
        mode_choice = st.radio(
            "Test selection mode",
            [
                "Use Recommended (Auto)",
                "Use Second-Most Relevant Test",
                "Compare Recommended vs. Alternative Side-by-Side",
            ],
            horizontal=True,
        )

        test_rows = []
        raw_ps = []
        for col in cont_vars:
            if col not in norm_lookup:
                continue
            sub = df[["_y", col]].copy()
            sub[col] = pd.to_numeric(sub[col], errors="coerce")
            sub = sub.dropna()
            groups = [sub[sub["_y"] == g][col] for g in group_labels]
            if any(len(g) < 3 for g in groups):
                continue

            rec_name = norm_lookup[col]["rec_test"]
            alt_name = norm_lookup[col]["alt_test"]

            if target_type == "binary":
                r_stat, r_p, r_eff, s0, s1, metric = run_two_group_test(groups[0], groups[1], rec_name)
                a_stat, a_p, a_eff, _, _, _ = run_two_group_test(groups[0], groups[1], alt_name)
                row = {
                    "Variable": col,
                    "n": len(sub),
                    "Group_0 (Ref)": s0,
                    f"Group_1 ({positive_label})": s1,
                }
            else:
                r_stat, r_p, r_eff, metric = run_multi_group_test(groups, rec_name)
                a_stat, a_p, a_eff, _ = run_multi_group_test(groups, alt_name)
                row = {"Variable": col, "n": len(sub), "Summary": metric}

            if mode_choice == "Use Recommended (Auto)":
                row.update({
                    "Test_Used": rec_name,
                    "Effect_Size": r_eff,
                    "p_raw": r_p,
                })
                raw_ps.append(r_p)
            elif mode_choice == "Use Second-Most Relevant Test":
                row.update({
                    "Test_Used": alt_name,
                    "Recommended_Was": rec_name,
                    "Effect_Size": a_eff,
                    "p_raw": a_p,
                })
                raw_ps.append(a_p)
            else:
                row.update({
                    "Recommended_Test": rec_name,
                    "Rec_p": round(r_p, 4),
                    "Rec_Effect": r_eff,
                    "Alt_Test": alt_name,
                    "Alt_p": round(a_p, 4),
                    "Alt_Effect": a_eff,
                    "p_raw": r_p,
                })
                raw_ps.append(r_p)
            test_rows.append(row)

        if test_rows:
            t_df = pd.DataFrame(test_rows)
            if mt_method != "None":
                _, q_vals, _, _ = multipletests(t_df["p_raw"], method=mt_method)
                t_df["Adj_p"] = q_vals
                t_df["Significant"] = np.where(t_df["Adj_p"] < alpha, "Yes", "No")
                t_df["Adj_p"] = t_df["Adj_p"].apply(lambda x: f"{x:.2e}" if x < 0.001 else f"{x:.4f}")
            else:
                t_df["Significant"] = np.where(t_df["p_raw"] < alpha, "Yes", "No")
            t_df = t_df.sort_values("p_raw").reset_index(drop=True)
            t_df["p_raw"] = t_df["p_raw"].apply(lambda x: f"{x:.2e}" if x < 0.001 else f"{x:.4f}")
            st.dataframe(t_df, use_container_width=True)
            export_sheets["Group_Tests_Continuous"] = t_df

            st.markdown("#### Interactive Test Explorer (Single Variable Override)")
            pick_var = st.selectbox("Select a variable to test manually", [r["Variable"] for r in test_rows])
            if target_type == "binary":
                avail = ["Student's t-test", "Welch's t-test", "Mann-Whitney U"]
            else:
                avail = ["One-Way ANOVA", "Welch's ANOVA", "Kruskal-Wallis"]
            rec_for_pick = norm_lookup[pick_var]["rec_test"]
            chosen_test = st.selectbox(
                f"Test to run (Recommended: **{rec_for_pick}**)",
                avail,
                index=avail.index(rec_for_pick),
            )
            sub_p = df[["_y", pick_var]].dropna()
            sub_p[pick_var] = pd.to_numeric(sub_p[pick_var], errors="coerce")
            sub_p = sub_p.dropna()
            grps_p = [sub_p[sub_p["_y"] == g][pick_var] for g in group_labels]
            if target_type == "binary":
                st_val, p_val, eff_val, _, _, _ = run_two_group_test(grps_p[0], grps_p[1], chosen_test)
            else:
                st_val, p_val, eff_val, _ = run_multi_group_test(grps_p, chosen_test)
            c1, c2, c3 = st.columns(3)
            c1.metric("Statistic", f"{st_val:.3f}" if np.isfinite(st_val) else "N/A")
            c2.metric("p-value", f"{p_val:.4e}" if p_val < 0.001 else f"{p_val:.4f}")
            c3.metric("Effect Size", eff_val)

            fig_box = px.box(
                sub_p, x="_y", y=pick_var, points="all", color="_y",
                title=f"{pick_var} by {target_col} ({chosen_test})",
            )
            fig_box.update_layout(showlegend=False, xaxis_title=target_col)
            st.plotly_chart(fig_box, use_container_width=True)

            # Post-hoc pairwise comparisons for 3+ groups
            if target_type == "multiclass" and p_val < alpha:
                with st.expander("Post-Hoc Pairwise Comparisons (FDR-adjusted Mann-Whitney / Welch's t)"):
                    ph_rows = []
                    for g1_lbl, g2_lbl in itertools.combinations(group_labels, 2):
                        s1 = sub_p[sub_p["_y"] == g1_lbl][pick_var]
                        s2 = sub_p[sub_p["_y"] == g2_lbl][pick_var]
                        if len(s1) >= 3 and len(s2) >= 3:
                            t_use = "Welch's t-test" if norm_lookup[pick_var]["is_normal"] else "Mann-Whitney U"
                            _, pp, effp, _, _, _ = run_two_group_test(s1, s2, t_use)
                            ph_rows.append({"Pair": f"{g1_lbl} vs {g2_lbl}", "Test": t_use, "p_raw": pp, "Effect": effp})
                    if ph_rows:
                        ph_df = pd.DataFrame(ph_rows)
                        _, ph_q, _, _ = multipletests(ph_df["p_raw"], method="fdr_bh")
                        ph_df["FDR_q"] = np.round(ph_q, 4)
                        ph_df["p_raw"] = np.round(ph_df["p_raw"], 4)
                        ph_df["Significant"] = np.where(ph_df["FDR_q"] < alpha, "Yes", "No")
                        st.dataframe(ph_df, use_container_width=True)

        # Categorical variables
        st.subheader(f"Categorical Variables vs. '{target_col}'")
        cat_rows = []
        for col in cat_vars:
            sub = df[[col, "_y"]].dropna()
            ct = pd.crosstab(sub[col], sub["_y"])
            if ct.shape[0] < 2 or ct.shape[1] < 2:
                continue
            chi2, p_chi, _, expected = stats.chi2_contingency(ct)
            min_exp = float(expected.min())
            is_2x2 = ct.shape == (2, 2)
            if is_2x2 and min_exp < 5:
                rec_cat, alt_cat = "Fisher's exact", "Pearson Chi-square"
                or_val, p_rec = stats.fisher_exact(ct)
                p_alt = p_chi
            elif is_2x2:
                rec_cat, alt_cat = "Pearson Chi-square", "Fisher's exact"
                p_rec = p_chi
                or_val, p_alt = stats.fisher_exact(ct)
            else:
                rec_cat, alt_cat = "Pearson Chi-square", "N/A (>2×2)"
                p_rec, p_alt, or_val = p_chi, np.nan, np.nan
            cat_rows.append({
                "Variable": col,
                "n": len(sub),
                "Shape": f"{ct.shape[0]}×{ct.shape[1]}",
                "Min_Expected": round(min_exp, 2),
                "Recommended_Test": rec_cat,
                "Rec_p": round(p_rec, 4),
                "Alt_Test": alt_cat,
                "Alt_p": round(p_alt, 4) if np.isfinite(p_alt) else "-",
                "OR (2×2)": round(or_val, 3) if np.isfinite(or_val) else "-",
                "Significant": "Yes" if p_rec < alpha else "No",
            })
        if cat_rows:
            cat_df = pd.DataFrame(cat_rows)
            st.dataframe(cat_df, use_container_width=True)
            export_sheets["Group_Tests_Categorical"] = cat_df
        else:
            st.info("No categorical variables available for testing.")

# ------------------------------------------------------------------------------
# TAB 3: CORRELATION MATRIX & PAIRWISE EXPLORER
# ------------------------------------------------------------------------------
with tab_corr:
    st.subheader("Correlation Analysis")
    corr_vars_default = cont_vars[:12]
    if target_type in ("binary", "continuous") and "_y" in df.columns:
        corr_df_base = df[cont_vars].copy()
        corr_df_base[f"{target_col} (target)"] = df["_y"]
        all_corr_options = [f"{target_col} (target)"] + cont_vars
        corr_vars_default = ([f"{target_col} (target)"] + cont_vars)[:12]
    else:
        corr_df_base = df[cont_vars].copy()
        all_corr_options = cont_vars

    if len(all_corr_options) < 2:
        st.info("Need at least 2 numeric variables for correlation analysis.")
    else:
        # Suggest Spearman if majority of variables are non-normal
        n_norm = sum(1 for c in cont_vars if norm_lookup.get(c, {}).get("is_normal", False))
        suggested = "spearman" if n_norm < len(cont_vars) / 2 else "pearson"
        c1, c2 = st.columns([1, 2])
        with c1:
            method = st.selectbox(
                f"Correlation method (Auto-suggested: {suggested.title()})",
                ["spearman", "pearson", "kendall"],
                index=["spearman", "pearson", "kendall"].index(suggested),
            )
        with c2:
            chosen_corr_vars = st.multiselect("Variables to include", all_corr_options, default=corr_vars_default)

        if len(chosen_corr_vars) >= 2:
            num_sub = corr_df_base[chosen_corr_vars].apply(pd.to_numeric, errors="coerce")
            r_mat, p_mat = calc_corr_with_pvals(num_sub, method=method)

            fig_heat = px.imshow(
                r_mat, text_auto=".2f", color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1, aspect="auto",
                title=f"{method.title()} Correlation Matrix",
            )
            st.plotly_chart(fig_heat, use_container_width=True)

            with st.expander("View correlation coefficients & p-values tables"):
                st.write("**Correlation (r / ρ / τ)**")
                st.dataframe(r_mat.round(3), use_container_width=True)
                st.write("**p-values**")
                st.dataframe(p_mat.round(4), use_container_width=True)
            export_sheets[f"Corr_{method}"] = r_mat.reset_index()

            st.markdown("#### Pairwise Scatter Explorer")
            sc1, sc2 = st.columns(2)
            x_var = sc1.selectbox("X variable", chosen_corr_vars, index=0)
            y_var = sc2.selectbox("Y variable", chosen_corr_vars, index=min(1, len(chosen_corr_vars) - 1))
            sc_df = num_sub[[x_var, y_var]].dropna()
            if len(sc_df) >= 3:
                fig_sc = px.scatter(
                    sc_df, x=x_var, y=y_var, trendline="ols",
                    title=f"{y_var} vs. {x_var}  (r = {r_mat.loc[x_var, y_var]:.3f}, p = {p_mat.loc[x_var, y_var]:.4f})",
                )
                st.plotly_chart(fig_sc, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 4: ADAPTIVE MODELING & SELECTION
# ------------------------------------------------------------------------------
with tab_model:
    st.subheader("Predictive Modeling & Model Selection")

    if target_type == "binary":
        st.caption(f"Detected **binary outcome** (`{target_col}` = `{positive_label}`) → Logistic Regression suite.")
        n_events = int(df["_y"].sum())

        # Univariate Logistic Regression
        uni_rows = []
        for col in cont_vars:
            sub = df[["_y", col]].copy()
            sub[col] = pd.to_numeric(sub[col], errors="coerce")
            sub = sub.dropna()
            if len(sub) < 10 or sub["_y"].nunique() < 2:
                continue
            try:
                m = smf.logit(f"_y ~ Q('{col}')", data=sub).fit(disp=False)
                term = f"Q('{col}')"
                b, se, p_val = m.params[term], m.bse[term], m.pvalues[term]
                ci_l, ci_u = m.conf_int().loc[term]
                auc_u = roc_auc_score(sub["_y"], sub[col])
                direction = "Higher = Risk" if auc_u >= 0.5 else "Lower = Risk"
                uni_rows.append({
                    "Predictor": col,
                    "n": len(sub),
                    "B": round(b, 4),
                    "OR": round(np.exp(b), 4),
                    "95% CI": f"{np.exp(ci_l):.3f}–{np.exp(ci_u):.3f}",
                    "p_value": round(float(p_val), 5),
                    "AUC": round(max(auc_u, 1 - auc_u), 3),
                    "Direction": direction,
                })
            except Exception:
                continue
        if uni_rows:
            uni_df = pd.DataFrame(uni_rows).sort_values("p_value").reset_index(drop=True)
            st.markdown("##### Univariate Logistic Regression")
            st.dataframe(uni_df, use_container_width=True)
            export_sheets["Univariate_Logit"] = uni_df

        # Multivariable model builder
        st.markdown("##### Multivariable Logistic Regression Builder")
        c1, c2, c3 = st.columns([2, 1, 1])
        top_defaults = uni_df["Predictor"].head(2).tolist() if uni_rows else cont_vars[:2]
        sel_preds = c1.multiselect("Select predictors", cont_vars, default=top_defaults)
        n_boot = c2.number_input("Bootstrap runs (validation)", 0, 500, 100, 50)
        epv = round(n_events / max(len(sel_preds), 1), 1)
        c3.metric("Events / Variable (EPV)", epv)

        if sel_preds:
            sub_m = df[["_y"] + sel_preds].apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
            formula = "_y ~ " + " + ".join([f"Q('{c}')" for c in sel_preds])
            try:
                model = smf.logit(formula, data=sub_m).fit(disp=False, maxiter=100)
                p_hat = model.predict(sub_m).values
                auc_app = roc_auc_score(sub_m["_y"], p_hat)
                brier = brier_score_loss(sub_m["_y"], p_hat)

                corr_auc = auc_app
                if n_boot > 0:
                    opts = []
                    for i in range(int(n_boot)):
                        bdf = resample(sub_m, replace=True, n_samples=len(sub_m), stratify=sub_m["_y"], random_state=42 + i)
                        try:
                            bm = smf.logit(formula, data=bdf).fit(disp=False, maxiter=50)
                            if bm.mle_retvals["converged"]:
                                opts.append(roc_auc_score(bdf["_y"], bm.predict(bdf)) - roc_auc_score(sub_m["_y"], bm.predict(sub_m)))
                        except Exception:
                            continue
                    if opts:
                        corr_auc = auc_app - float(np.mean(opts))

                fpr, tpr, th = roc_curve(sub_m["_y"], p_hat)
                best_idx = np.argmax(tpr - fpr)
                sens, spec, ppv, npv, acc = calc_diag_metrics(sub_m["_y"], p_hat, th[best_idx])

                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("Apparent AUC", f"{auc_app:.3f}")
                k2.metric("Validated AUC", f"{corr_auc:.3f}")
                k3.metric("Brier Score", f"{brier:.3f}")
                k4.metric("Sens / Spec", f"{sens*100:.0f}% / {spec*100:.0f}%")
                k5.metric("AIC", f"{model.aic:.1f}")

                # Coefficients + VIF
                exog = model.model.exog
                c_rows = []
                for idx, term in enumerate(model.params.index):
                    clean_term = term.replace("Q('", "").replace("')", "")
                    b, se, p_val = model.params[term], model.bse[term], model.pvalues[term]
                    ci_l, ci_u = model.conf_int().loc[term]
                    vif = round(variance_inflation_factor(exog, idx), 2) if term != "Intercept" and exog.shape[1] > 2 else "-"
                    c_rows.append({
                        "Term": clean_term, "B": round(b, 4), "SE": round(se, 4),
                        "OR": round(np.exp(b), 4) if term != "Intercept" else "-",
                        "95% CI": f"{np.exp(ci_l):.3f}–{np.exp(ci_u):.3f}" if term != "Intercept" else "-",
                        "p_value": round(float(p_val), 5), "VIF": vif,
                    })
                coef_df = pd.DataFrame(c_rows)
                st.dataframe(coef_df, use_container_width=True)
                export_sheets["Multivariable_Logit_Coefs"] = coef_df

                # Interactive ROC curve
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Model (AUC={auc_app:.3f})"))
                fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash"), name="Chance"))
                fig_roc.update_layout(title="ROC Curve", xaxis_title="1 - Specificity (FPR)", yaxis_title="Sensitivity (TPR)")
                st.plotly_chart(fig_roc, use_container_width=True)
            except Exception as e:
                st.error(f"Could not fit logistic model: {e}")

        # Quick automated subset screening
        if len(cont_vars) >= 2 and st.button("Run Auto Subset Model Search (1–2 predictors)"):
            cand_vars = uni_df["Predictor"].head(8).tolist() if uni_rows else cont_vars[:8]
            corr_abs = df[cand_vars].apply(pd.to_numeric, errors="coerce").corr(method="spearman").abs()
            max_k = 1 if n_events < 16 else 2
            s_rows = []
            for k in range(1, max_k + 1):
                for combo in itertools.combinations(cand_vars, k):
                    if k > 1 and corr_abs.loc[combo[0], combo[1]] >= 0.8:
                        continue
                    sub_s = df[["_y"] + list(combo)].apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
                    if len(sub_s) < 15 or sub_s["_y"].sum() < 5:
                        continue
                    form = "_y ~ " + " + ".join([f"Q('{c}')" for c in combo])
                    try:
                        ms = smf.logit(form, data=sub_s).fit(disp=False, maxiter=60)
                        if not ms.mle_retvals["converged"]:
                            continue
                        ph = ms.predict(sub_s).values
                        Xs = StandardScaler().fit_transform(sub_s[list(combo)].values)
                        yv = sub_s["_y"].values
                        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                        cvp = np.zeros(len(sub_s))
                        for tr, te in skf.split(Xs, yv):
                            cvp[te] = LogisticRegression(C=1e5, max_iter=150).fit(Xs[tr], yv[tr]).predict_proba(Xs[te])[:, 1]
                        s_rows.append({
                            "Predictors": " + ".join(combo),
                            "k": k, "n": len(sub_s),
                            "AIC": round(ms.aic, 2),
                            "Apparent_AUC": round(roc_auc_score(yv, ph), 3),
                            "CV5_AUC": round(roc_auc_score(yv, cvp), 3),
                        })
                    except Exception:
                        continue
            if s_rows:
                sel_df = pd.DataFrame(s_rows).sort_values(["AIC", "CV5_AUC"], ascending=[True, False])
                st.dataframe(sel_df.head(10), use_container_width=True)
                export_sheets["Logit_Model_Selection"] = sel_df

    elif target_type == "continuous":
        st.caption(f"Detected **continuous outcome** (`{target_col}`) → Linear (OLS) Regression suite.")
        uni_ols = []
        for col in cont_vars:
            sub = df[["_y", col]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(sub) < 8:
                continue
            try:
                m = smf.ols(f"_y ~ Q('{col}')", data=sub).fit()
                term = f"Q('{col}')"
                uni_ols.append({
                    "Predictor": col, "n": len(sub),
                    "Beta": round(m.params[term], 4),
                    "R2": round(m.rsquared, 3),
                    "Adj_R2": round(m.rsquared_adj, 3),
                    "p_value": round(float(m.pvalues[term]), 5),
                    "AIC": round(m.aic, 2),
                })
            except Exception:
                continue
        if uni_ols:
            uni_ols_df = pd.DataFrame(uni_ols).sort_values("p_value").reset_index(drop=True)
            st.markdown("##### Univariate Linear Regression")
            st.dataframe(uni_ols_df, use_container_width=True)
            export_sheets["Univariate_OLS"] = uni_ols_df

        st.markdown("##### Multivariable OLS Model Builder")
        top_defaults = uni_ols_df["Predictor"].head(2).tolist() if uni_ols else cont_vars[:2]
        sel_preds = st.multiselect("Select predictors", cont_vars, default=top_defaults)
        if sel_preds:
            sub_m = df[["_y"] + sel_preds].apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
            form = "_y ~ " + " + ".join([f"Q('{c}')" for c in sel_preds])
            try:
                m = smf.ols(form, data=sub_m).fit()
                preds = m.predict(sub_m)
                rmse = float(np.sqrt(mean_squared_error(sub_m["_y"], preds)))
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("R²", f"{m.rsquared:.3f}")
                k2.metric("Adjusted R²", f"{m.rsquared_adj:.3f}")
                k3.metric("RMSE", f"{rmse:.3f}")
                k4.metric("AIC", f"{m.aic:.1f}")

                exog = m.model.exog
                c_rows = []
                for idx, term in enumerate(m.params.index):
                    clean_term = term.replace("Q('", "").replace("')", "")
                    ci_l, ci_u = m.conf_int().loc[term]
                    vif = round(variance_inflation_factor(exog, idx), 2) if term != "Intercept" and exog.shape[1] > 2 else "-"
                    c_rows.append({
                        "Term": clean_term, "Beta": round(m.params[term], 4), "SE": round(m.bse[term], 4),
                        "95% CI": f"{ci_l:.3f}–{ci_u:.3f}", "p_value": round(float(m.pvalues[term]), 5), "VIF": vif,
                    })
                coef_ols = pd.DataFrame(c_rows)
                st.dataframe(coef_ols, use_container_width=True)
                export_sheets["Multivariable_OLS_Coefs"] = coef_ols

                c1, c2 = st.columns(2)
                fig_avp = px.scatter(x=sub_m["_y"], y=preds, labels={"x": "Actual", "y": "Predicted"}, title="Actual vs. Predicted")
                min_v, max_v = min(sub_m["_y"].min(), preds.min()), max(sub_m["_y"].max(), preds.max())
                fig_avp.add_trace(go.Scatter(x=[min_v, max_v], y=[min_v, max_v], mode="lines", line=dict(dash="dash"), name="Ideal"))
                c1.plotly_chart(fig_avp, use_container_width=True)

                fig_res = px.scatter(x=preds, y=m.resid, labels={"x": "Predicted", "y": "Residual"}, title="Residuals vs. Fitted")
                fig_res.add_hline(y=0, line_dash="dash")
                c2.plotly_chart(fig_res, use_container_width=True)
            except Exception as e:
                st.error(f"Could not fit OLS model: {e}")
    else:
        st.info(
            "Predictive regression requires either a **binary** outcome (Logistic Regression) "
            "or a **continuous** outcome (Linear Regression). Pick one in the sidebar to enable modeling."
        )

# ------------------------------------------------------------------------------
# TAB 5: EXPORT EXCEL WORKBOOK
# ------------------------------------------------------------------------------
with tab_export:
    st.subheader("Download Full Excel Report")
    if export_sheets:
        st.write(f"Ready to export **{len(export_sheets)}** sheet(s): " + ", ".join(f"`{k}`" for k in export_sheets.keys()))
        xlsx_data = to_excel_bytes(export_sheets)
        st.download_button(
            label="📥 Download analysis_report.xlsx",
            data=xlsx_data,
            file_name="analysis_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    else:
        st.info("Run analyses in the other tabs first to populate the report.")