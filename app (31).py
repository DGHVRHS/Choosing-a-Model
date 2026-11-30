import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="Statistics Lab: Linear vs. Exponential Models", layout="wide")

# --- PRESET LAB ACTIVITIES ---
LINEAR_PRESETS = {
    "Lab A: Forearm Length (cm) vs. Hand Span (cm)": {
        "x_name": "Forearm Length (cm)",
        "y_name": "Hand Span (cm)",
        "instructions": "Measure 8–12 classmates using a ruler: measure forearm length from elbow tip to wrist crease ($x$) and maximum stretched hand span from thumb tip to pinky tip ($y$).",
        "sample_x": [22.0, 23.5, 24.0, 25.2, 26.0, 26.8, 27.5, 28.4, 29.0, 30.2],
        "sample_y": [17.5, 18.4, 19.0, 19.8, 20.5, 21.1, 21.6, 22.3, 22.9, 23.8],
        "blank_rows": 10
    },
    "Lab B: Height (in) vs. Arm Span (in)": {
        "x_name": "Height (in)",
        "y_name": "Arm Span (in)",
        "instructions": "Measure 8–12 classmates' standing height ($x$) and fingertip-to-fingertip arm span ($y$) in inches.",
        "sample_x": [60.0, 62.5, 64.0, 65.5, 67.0, 68.0, 69.5, 71.0, 72.5, 74.0],
        "sample_y": [59.5, 62.0, 64.2, 65.0, 67.3, 68.5, 69.0, 71.4, 73.0, 74.8],
        "blank_rows": 10
    },
    "Custom Linear Investigation": {
        "x_name": "Explanatory Variable (x)",
        "y_name": "Response Variable (y)",
        "instructions": "Enter your own two quantitative variables below and record at least 6 ordered pairs.",
        "sample_x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "sample_y": [12.0, 15.5, 18.2, 21.8, 25.0, 28.4, 31.1, 34.9],
        "blank_rows": 10
    }
}

EXPONENTIAL_PRESETS = {
    "Lab A: Ball Drop Bounce Number vs. Rebound Height (cm)": {
        "x_name": "Bounce Number",
        "y_name": "Rebound Height (cm)",
        "instructions": "Drop a bouncy ball or tennis ball from a starting height (Bounce 0 = 100 cm) next to a meter stick and record the peak rebound height ($y$) after each bounce ($x = 0, 1, 2, ...$). Note: $y$-values must be positive ($y > 0$).",
        "sample_x": [0, 1, 2, 3, 4, 5, 6, 7],
        "sample_y": [100.0, 64.0, 41.0, 26.5, 17.0, 11.0, 7.0, 4.5],
        "blank_rows": 8
    },
    "Lab B: Cup Shake Dice Decay (Rolls vs. Remaining Dice)": {
        "x_name": "Roll Number",
        "y_name": "Dice Remaining",
        "instructions": "Start at Roll 0 with 50 dice. Shake and roll all dice; remove any die showing a '6' and record how many dice remain ($y$) after each roll ($x$). Stop before reaching 0.",
        "sample_x": [0, 1, 2, 3, 4, 5, 6, 7, 8],
        "sample_y": [50, 42, 35, 29, 24, 20, 17, 14, 11],
        "blank_rows": 9
    },
    "Custom Exponential Investigation": {
        "x_name": "Explanatory Variable (x)",
        "y_name": "Response Variable (y > 0)",
        "instructions": "Enter your own two quantitative variables expected to show exponential growth or decay. All $y$-values must be strictly positive ($y > 0$).",
        "sample_x": [0, 1, 2, 3, 4, 5, 6],
        "sample_y": [10.0, 14.2, 19.8, 28.1, 39.5, 55.8, 78.4],
        "blank_rows": 8
    }
}

# --- SESSION STATE INITIALIZATION ---
if "lin_df" not in st.session_state:
    p = LINEAR_PRESETS["Lab A: Forearm Length (cm) vs. Hand Span (cm)"]
    st.session_state.lin_df = pd.DataFrame({"x": [None] * p["blank_rows"], "y": [None] * p["blank_rows"]})
if "exp_df" not in st.session_state:
    p = EXPONENTIAL_PRESETS["Lab A: Ball Drop Bounce Number vs. Rebound Height (cm)"]
    st.session_state.exp_df = pd.DataFrame({"x": [None] * p["blank_rows"], "y": [None] * p["blank_rows"]})


def render_scatter_with_fit(x, y, x_smooth, y_smooth, x_label, y_label, title, line_color="#ef4444"):
    pts_df = pd.DataFrame({"x": x, "y": y})
    line_df = pd.DataFrame({"x": x_smooth, "y": y_smooth})
    spec = {
        "title": title,
        "height": 380,
        "layer": [
            {
                "data": {"values": pts_df.to_dict(orient="records")},
                "mark": {"type": "circle", "size": 95, "color": "#2563eb", "opacity": 0.9},
                "encoding": {
                    "x": {"field": "x", "type": "quantitative", "title": x_label, "scale": {"zero": False}},
                    "y": {"field": "y", "type": "quantitative", "title": y_label, "scale": {"zero": False}},
                    "tooltip": [
                        {"field": "x", "type": "quantitative", "title": x_label},
                        {"field": "y", "type": "quantitative", "title": y_label}
                    ]
                }
            },
            {
                "data": {"values": line_df.to_dict(orient="records")},
                "mark": {"type": "line", "color": line_color, "strokeWidth": 3},
                "encoding": {
                    "x": {"field": "x", "type": "quantitative"},
                    "y": {"field": "y", "type": "quantitative"}
                }
            }
        ]
    }
    st.vega_lite_chart(spec, use_container_width=True)


def render_residual_plot(x, residuals, x_label, title):
    res_df = pd.DataFrame({"x": x, "res": residuals, "zero": [0.0] * len(x)})
    spec = {
        "title": title,
        "height": 250,
        "layer": [
            {
                "data": {"values": res_df.to_dict(orient="records")},
                "mark": {"type": "rule", "color": "#6b7280", "strokeDash": [5, 5], "strokeWidth": 2},
                "encoding": {"y": {"field": "zero", "type": "quantitative"}}
            },
            {
                "data": {"values": res_df.to_dict(orient="records")},
                "mark": {"type": "circle", "size": 85, "color": "#7c3aed"},
                "encoding": {
                    "x": {"field": "x", "type": "quantitative", "title": x_label, "scale": {"zero": False}},
                    "y": {"field": "res", "type": "quantitative", "title": "Residual (y - ŷ)"},
                    "tooltip": [
                        {"field": "x", "type": "quantitative", "title": x_label},
                        {"field": "res", "type": "quantitative", "title": "Residual", "format": ".3f"}
                    ]
                }
            }
        ]
    }
    st.vega_lite_chart(spec, use_container_width=True)


# --- HEADER ---
st.title("📊 Bivariate Statistics Lab: Linear vs. Exponential Modeling")
st.markdown(
    "Collect two sets of **two-variable quantitative data** below. For each dataset, enter your measurements into the "
    "data table to generate a **Scatterplot**, compute the **Correlation Coefficient ($r$)**, and fit a **Linear** or "
    "**Exponential** regression model."
)

with st.sidebar:
    st.header("🧑‍🎓 Student / Group Info")
    student_names = st.text_input("Student Name(s):", placeholder="Enter your name(s)")
    class_period = st.text_input("Class Period:", placeholder="e.g., Period 3")

    st.divider()
    st.subheader("📘 Quick Statistical Reference")
    st.markdown(
        "- **Linear Model:** $\\hat{y} = a + bx$\n"
        "  - $b$ = slope (predicted change in $y$ per 1-unit increase in $x$)\n"
        "  - $a$ = $y$-intercept (predicted $y$ when $x = 0$)\n"
        "- **Exponential Model:** $\\hat{y} = a \\cdot b^x$\n"
        "  - $a$ = initial value when $x = 0$\n"
        "  - $b$ = growth/decay factor per 1-unit increase in $x$\n"
        "  - Linearized via $\\ln(\\hat{y}) = \\ln(a) + x\\ln(b)$\n"
        "- **Correlation ($r$):** Measures strength and direction of a linear relationship ($-1 \\le r \\le 1$)."
    )

tab_linear, tab_exp, tab_summary = st.tabs([
    "1️⃣ Dataset 1: Linear Data Collection",
    "2️⃣ Dataset 2: Exponential Data Collection",
    "3️⃣ Lab Summary & Comparison"
])

# ==============================================================================
# TAB 1: LINEAR DATA COLLECTION & ANALYSIS
# ==============================================================================
with tab_linear:
    st.header("Part 1: Linear Relationship Investigation")

    sel_col1, btn_col1, btn_col2 = st.columns([2.2, 1, 0.8])
    with sel_col1:
        lin_choice = st.selectbox("Choose Linear Data Collection Activity:", list(LINEAR_PRESETS.keys()))
    preset_lin = LINEAR_PRESETS[lin_choice]

    with btn_col1:
        st.write("")
        st.write("")
        if st.button("📥 Load Sample Class Data", key="load_lin", use_container_width=True):
            st.session_state.lin_df = pd.DataFrame({
                "x": preset_lin["sample_x"],
                "y": preset_lin["sample_y"]
            })
            st.rerun()
    with btn_col2:
        st.write("")
        st.write("")
        if st.button("🗑️ Clear Table", key="clear_lin", use_container_width=True):
            st.session_state.lin_df = pd.DataFrame({
                "x": [None] * preset_lin["blank_rows"],
                "y": [None] * preset_lin["blank_rows"]
            })
            st.rerun()

    st.info(f"**Data Collection Instructions:** {preset_lin['instructions']}")

    name_c1, name_c2 = st.columns(2)
    with name_c1:
        lin_x_label = st.text_input("Explanatory Variable (x) & Units:", value=preset_lin["x_name"], key="lin_xlabel")
    with name_c2:
        lin_y_label = st.text_input("Response Variable (y) & Units:", value=preset_lin["y_name"], key="lin_ylabel")

    left_lin, right_lin = st.columns([1, 1.8])

    with left_lin:
        st.subheader("Step 1: Enter Collected Data")
        st.caption("Type your $(x, y)$ pairs below (click `+` at the bottom of the table to add rows):")
        edited_lin = st.data_editor(
            st.session_state.lin_df,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "x": st.column_config.NumberColumn(f"x: {lin_x_label}", format="%.2f"),
                "y": st.column_config.NumberColumn(f"y: {lin_y_label}", format="%.2f"),
            },
            key="editor_lin"
        )
        st.session_state.lin_df = edited_lin

    clean_lin = edited_lin.dropna(subset=["x", "y"]).copy()
    clean_lin["x"] = pd.to_numeric(clean_lin["x"], errors="coerce")
    clean_lin["y"] = pd.to_numeric(clean_lin["y"], errors="coerce")
    clean_lin = clean_lin.dropna(subset=["x", "y"])

    with right_lin:
        st.subheader("Step 2: Scatterplot, Correlation & Linear Model")
        if len(clean_lin) < 3:
            st.warning("⚠️ Enter at least **3 valid $(x, y)$ data points** in the table (or click **Load Sample Class Data**) to compute the linear regression.")
        elif clean_lin["x"].nunique() < 2:
            st.warning("⚠️ Your $x$-values cannot all be identical. Enter at least two different $x$-values.")
        else:
            x_arr = clean_lin["x"].to_numpy(dtype=float)
            y_arr = clean_lin["y"].to_numpy(dtype=float)

            slope, intercept = np.polyfit(x_arr, y_arr, 1)
            r_val = float(np.corrcoef(x_arr, y_arr)[0, 1])
            r2_val = r_val ** 2
            y_pred = intercept + slope * x_arr
            residuals = y_arr - y_pred

            sign_str = "+" if slope >= 0 else "-"
            eq_str = f"ŷ = {intercept:.4f} {sign_str} {abs(slope):.4f}x"

            m1, m2, m3 = st.columns(3)
            m1.metric("Correlation (r)", f"{r_val:.4f}")
            m2.metric("R² (Coef. of Det.)", f"{r2_val:.4f}")
            m3.metric("Sample Size (n)", f"{len(x_arr)} pairs")

            st.success(f"**Least-Squares Regression Line:** `{eq_str}`")

            x_line = np.linspace(x_arr.min(), x_arr.max(), 100)
            y_line = intercept + slope * x_line
            render_scatter_with_fit(
                x_arr, y_arr, x_line, y_line,
                lin_x_label, lin_y_label,
                f"Scatterplot & Linear Fit: {lin_y_label} vs. {lin_x_label}",
                line_color="#ef4444"
            )

            with st.expander("🔍 Residual Plot & Prediction Calculator", expanded=True):
                render_residual_plot(x_arr, residuals, lin_x_label, "Linear Model Residual Plot")
                pred_c1, pred_c2 = st.columns([1, 1.5])
                with pred_c1:
                    test_x = st.number_input(
                        f"Test an x-value ({lin_x_label}):",
                        value=float(np.round(np.mean(x_arr), 2)),
                        key="pred_lin_x"
                    )
                with pred_c2:
                    pred_y = intercept + slope * test_x
                    st.info(f"**Predicted {lin_y_label}:** **`{pred_y:.3f}`**")

            st.text_area(
                "✍️ Student Interpretation (Describe direction, form, strength using r, and slope in context):",
                placeholder="Example: There is a strong, positive, linear relationship between...",
                key="notes_lin"
            )

# ==============================================================================
# TAB 2: EXPONENTIAL DATA COLLECTION & ANALYSIS
# ==============================================================================
with tab_exp:
    st.header("Part 2: Exponential Relationship Investigation")

    esel_col1, ebtn_col1, ebtn_col2 = st.columns([2.2, 1, 0.8])
    with esel_col1:
        exp_choice = st.selectbox("Choose Exponential Data Collection Activity:", list(EXPONENTIAL_PRESETS.keys()))
    preset_exp = EXPONENTIAL_PRESETS[exp_choice]

    with ebtn_col1:
        st.write("")
        st.write("")
        if st.button("📥 Load Sample Class Data", key="load_exp", use_container_width=True):
            st.session_state.exp_df = pd.DataFrame({
                "x": preset_exp["sample_x"],
                "y": preset_exp["sample_y"]
            })
            st.rerun()
    with ebtn_col2:
        st.write("")
        st.write("")
        if st.button("🗑️ Clear Table", key="clear_exp", use_container_width=True):
            st.session_state.exp_df = pd.DataFrame({
                "x": [None] * preset_exp["blank_rows"],
                "y": [None] * preset_exp["blank_rows"]
            })
            st.rerun()

    st.info(f"**Data Collection Instructions:** {preset_exp['instructions']}")

    ename_c1, ename_c2 = st.columns(2)
    with ename_c1:
        exp_x_label = st.text_input("Explanatory Variable (x) & Units:", value=preset_exp["x_name"], key="exp_xlabel")
    with ename_c2:
        exp_y_label = st.text_input("Response Variable (y) & Units:", value=preset_exp["y_name"], key="exp_ylabel")

    left_exp, right_exp = st.columns([1, 1.8])

    with left_exp:
        st.subheader("Step 1: Enter Collected Data")
        st.caption("Enter $(x, y)$ pairs below (all $y$-values must be greater than $0$):")
        edited_exp = st.data_editor(
            st.session_state.exp_df,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "x": st.column_config.NumberColumn(f"x: {exp_x_label}", format="%.2f"),
                "y": st.column_config.NumberColumn(f"y: {exp_y_label}", format="%.2f"),
            },
            key="editor_exp"
        )
        st.session_state.exp_df = edited_exp

    clean_exp = edited_exp.dropna(subset=["x", "y"]).copy()
    clean_exp["x"] = pd.to_numeric(clean_exp["x"], errors="coerce")
    clean_exp["y"] = pd.to_numeric(clean_exp["y"], errors="coerce")
    clean_exp = clean_exp.dropna(subset=["x", "y"])

    with right_exp:
        st.subheader("Step 2: Scatterplot, Correlation & Exponential Model")
        if len(clean_exp) < 3:
            st.warning("⚠️ Enter at least **3 valid $(x, y)$ data points** in the table (or click **Load Sample Class Data**) to compute the exponential model.")
        elif (clean_exp["y"] <= 0).any():
            st.error("❌ Exponential models require strictly positive response values ($y > 0$) because $\\ln(y)$ is undefined for $y \\le 0$. Remove or fix any zero/negative $y$-values.")
        elif clean_exp["x"].nunique() < 2:
            st.warning("⚠️ Your $x$-values cannot all be identical. Enter at least two different $x$-values.")
        else:
            x_arr = clean_exp["x"].to_numpy(dtype=float)
            y_arr = clean_exp["y"].to_numpy(dtype=float)
            ln_y = np.log(y_arr)

            ln_b, ln_a = np.polyfit(x_arr, ln_y, 1)
            a_exp = float(np.exp(ln_a))
            b_exp = float(np.exp(ln_b))

            r_linearized = float(np.corrcoef(x_arr, ln_y)[0, 1])
            r_raw = float(np.corrcoef(x_arr, y_arr)[0, 1])

            y_pred_exp = a_exp * (b_exp ** x_arr)
            residuals_exp = y_arr - y_pred_exp
            eq_exp_str = f"ŷ = {a_exp:.4f} · ({b_exp:.4f})ˣ"

            em1, em2, em3 = st.columns(3)
            em1.metric("Linearized Correlation r (x vs. ln y)", f"{r_linearized:.4f}")
            em2.metric("Raw Linear Correlation r (x vs. y)", f"{r_raw:.4f}")
            em3.metric("Growth / Decay Factor (b)", f"{b_exp:.4f}")

            st.success(f"**Exponential Regression Model:** `{eq_exp_str}`   |   **Transformed Linear Form:** `ln(ŷ) = {ln_a:.4f} + ({ln_b:.4f})x`")

            x_curve = np.linspace(x_arr.min(), x_arr.max(), 120)
            y_curve = a_exp * (b_exp ** x_curve)
            render_scatter_with_fit(
                x_arr, y_arr, x_curve, y_curve,
                exp_x_label, exp_y_label,
                f"Scatterplot & Exponential Curve: {exp_y_label} vs. {exp_x_label}",
                line_color="#10b981"
            )

            with st.expander("🔍 Residual Plot, Linearized Log View & Prediction Calculator", expanded=True):
                r_col1, r_col2 = st.columns(2)
                with r_col1:
                    render_residual_plot(x_arr, residuals_exp, exp_x_label, "Exponential Model Residual Plot")
                with r_col2:
                    ln_line = ln_a + ln_b * x_curve
                    render_scatter_with_fit(
                        x_arr, ln_y, x_curve, ln_line,
                        exp_x_label, f"ln({exp_y_label})",
                        "Linearized View: x vs. ln(y)",
                        line_color="#f59e0b"
                    )

                epred_c1, epred_c2 = st.columns([1, 1.5])
                with epred_c1:
                    test_ex = st.number_input(
                        f"Test an x-value ({exp_x_label}):",
                        value=float(np.round(np.max(x_arr) + 1, 2)),
                        key="pred_exp_x"
                    )
                with epred_c2:
                    pred_ey = a_exp * (b_exp ** test_ex)
                    st.info(f"**Predicted {exp_y_label}:** **`{pred_ey:.3f}`**")

            st.text_area(
                "✍️ Student Interpretation (Explain why an exponential curve fits better than a line and interpret a and b):",
                placeholder="Example: An exponential model fits better because the rate of change is multiplicative rather than constant...",
                key="notes_exp"
            )

# ==============================================================================
# TAB 3: LESSON SUMMARY & EXPORT
# ==============================================================================
with tab_summary:
    st.header("Part 3: Compare Your Two Models")
    st.markdown(
        "Use this summary report to compare your **Linear Dataset** and **Exponential Dataset** before submitting your work."
    )

    sum_c1, sum_c2 = st.columns(2)
    with sum_c1:
        with st.container(border=True):
            st.subheader("1️⃣ Linear Dataset Summary")
            if len(clean_lin) >= 3 and clean_lin["x"].nunique() >= 2:
                x_a = clean_lin["x"].to_numpy(dtype=float)
                y_a = clean_lin["y"].to_numpy(dtype=float)
                sl, ic = np.polyfit(x_a, y_a, 1)
                rv = float(np.corrcoef(x_a, y_a)[0, 1])
                st.write(f"- **Variables:** {lin_x_label} ($x$) vs. {lin_y_label} ($y$)")
                st.write(f"- **Sample Size:** $n = {len(x_a)}$")
                st.write(f"- **Correlation ($r$):** `{rv:.4f}` ($R^2 = {rv**2:.4f}$)")
                st.write(f"- **Linear Equation:** $\\hat{{y}} = {ic:.4f} + ({sl:.4f})x$")
                if st.session_state.get("notes_lin"):
                    st.info(f"**Your Reflection:** {st.session_state['notes_lin']}")
            else:
                st.warning("Complete Dataset 1 on the first tab to populate this summary.")

    with sum_c2:
        with st.container(border=True):
            st.subheader("2️⃣ Exponential Dataset Summary")
            if len(clean_exp) >= 3 and (clean_exp["y"] > 0).all() and clean_exp["x"].nunique() >= 2:
                x_b = clean_exp["x"].to_numpy(dtype=float)
                y_b = clean_exp["y"].to_numpy(dtype=float)
                lb, la = np.polyfit(x_b, np.log(y_b), 1)
                ae, be = float(np.exp(la)), float(np.exp(lb))
                r_lin_log = float(np.corrcoef(x_b, np.log(y_b))[0, 1])
                r_raw_exp = float(np.corrcoef(x_b, y_b)[0, 1])
                st.write(f"- **Variables:** {exp_x_label} ($x$) vs. {exp_y_label} ($y$)")
                st.write(f"- **Sample Size:** $n = {len(x_b)}$")
                st.write(f"- **Linearized Correlation $r$ ($x$ vs. $\\ln y$):** `{r_lin_log:.4f}` (vs. Raw $r = {r_raw_exp:.4f}$)")
                st.write(f"- **Exponential Equation:** $\\hat{{y}} = {ae:.4f} \\cdot ({be:.4f})^x$")
                if st.session_state.get("notes_exp"):
                    st.info(f"**Your Reflection:** {st.session_state['notes_exp']}")
            else:
                st.warning("Complete Dataset 2 on the second tab to populate this summary.")
