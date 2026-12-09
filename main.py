from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from scipy.stats import binomtest

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

DATA_FILE = Path(__file__).resolve().parent / "credit_risk_dataset.csv"
RANDOM_STATE = 42
GRADE_ORDER = ["A", "B", "C", "D", "E", "F", "G"]


def load_dataset(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Could not find {csv_path}. Place credit_risk_dataset.csv in the same folder as this script."
        )
    df = pd.read_csv(csv_path)
    required_cols = {
        "person_age",
        "person_income",
        "person_home_ownership",
        "person_emp_length",
        "loan_intent",
        "loan_grade",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_default_on_file",
        "cb_person_cred_hist_length",
        "loan_status",
    }
    # Handle common typo in credit file age column name if present
    if "cb_preson_cred_hist_length" in df.columns and "cb_person_cred_hist_length" not in df.columns:
        df = df.rename(columns={"cb_preson_cred_hist_length": "cb_person_cred_hist_length"})
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")
    return df


def predict_symbolic_with_audit(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """
    System A: Four-rule symbolic underwriting engine evaluated in priority order.
    Returns (predictions, audit_reasons) where 1 = Default (Reject), 0 = Repaid (Approve).
    """
    preds = np.zeros(len(df), dtype=int)
    reasons = ["Default Fallback (No knockout triggered)"] * len(df)

    r1_mask = df["loan_percent_income"] > 0.35
    r2_mask = df["loan_grade"].isin(["E", "F", "G"])
    r3_mask = (df["person_home_ownership"] == "RENT") & (df["loan_percent_income"] > 0.25)
    r4_mask = (df["cb_person_default_on_file"] == "Y") & (df["loan_percent_income"] > 0.20)

    # Apply in reverse priority so higher-priority rules overwrite lower-priority ones
    for mask, label in [
        (r4_mask, "R4: default_on_file = Y & loan_percent_income > 0.20"),
        (r3_mask, "R3: home = RENT & loan_percent_income > 0.25"),
        (r2_mask, "R2: loan_grade in {E, F, G}"),
        (r1_mask, "R1: loan_percent_income > 0.35"),
    ]:
        preds[mask] = 1
        for idx in np.flatnonzero(mask.to_numpy()):
            reasons[idx] = label

    return preds, reasons


def build_gbdt_pipeline(feature_df: pd.DataFrame) -> Pipeline:
    """
    System B: Leak-free preprocessing + HistGradientBoostingClassifier.
    """
    numeric_cols = [
        c for c in feature_df.columns
        if c not in {"person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"}
    ]
    onehot_cols = ["person_home_ownership", "loan_intent", "cb_person_default_on_file"]
    grade_col = ["loan_grade"]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    grade_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ordinal", OrdinalEncoder(categories=[GRADE_ORDER], handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    onehot_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("grade", grade_pipe, grade_col),
            ("cat", onehot_pipe, onehot_cols),
        ],
        remainder="drop",
    )

    clf = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=31,
        random_state=RANDOM_STATE,
    )

    return Pipeline([
        ("prep", preprocessor),
        ("model", clf),
    ])


def exact_mcnemar_pvalue(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    a_correct = pred_a == y_true
    b_correct = pred_b == y_true
    b_only = int(np.sum(a_correct & ~b_correct))
    c_only = int(np.sum(~a_correct & b_correct))
    n = b_only + c_only
    if n == 0:
        return 1.0
    return float(binomtest(k=min(b_only, c_only), n=n, p=0.5, alternative="two-sided").pvalue)


def print_rule_audit(y_true: np.ndarray, preds: np.ndarray, reasons: list[str]) -> None:
    print("\n--- System A Rule-by-Rule Audit Trace ---")
    ordered_labels = [
        "R1: loan_percent_income > 0.35",
        "R2: loan_grade in {E, F, G}",
        "R3: home = RENT & loan_percent_income > 0.25",
        "R4: default_on_file = Y & loan_percent_income > 0.20",
        "Default Fallback (No knockout triggered)",
    ]
    reasons_arr = np.array(reasons)
    for label in ordered_labels:
        mask = reasons_arr == label
        n = int(np.sum(mask))
        correct = int(np.sum(preds[mask] == y_true[mask])) if n > 0 else 0
        prec = (correct / n * 100.0) if n > 0 else 0.0
        action = "Approve (0)" if "Fallback" in label else "Reject (1)"
        print(f"{label:48s} | {action:11s} | n={n:4d} | correct={correct:4d} | prec={prec:5.1f}%")


def print_threshold_sweep(y_true: np.ndarray, probs: np.ndarray) -> None:
    print("\n--- System B Probability Threshold Tuning ---")
    for t in [0.70, 0.50, 0.30, 0.20]:
        y_pred_t = (probs >= t).astype(int)
        prec = precision_score(y_true, y_pred_t, pos_label=1, zero_division=0)
        rec = recall_score(y_true, y_pred_t, pos_label=1, zero_division=0)
        f1 = f1_score(y_true, y_pred_t, pos_label=1, zero_division=0)
        acc = accuracy_score(y_true, y_pred_t)
        print(f"Threshold t={t:.2f} -> Acc={acc:.3f} | Default Prec={prec:.3f} | Default Rec={rec:.3f} | Default F1={f1:.3f}")



# Figure styling (matches the figures used in the paper)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ORANGE = "#bb5608"
TEAL = "#126c65"
BLUE = "#2a608b"
NAVY = "#1e2e46"
GREY = "#e5e9ec"
RULE_FEATURES = {"loan_percent_income", "loan_grade", "person_home_ownership", "cb_person_default_on_file"}
FIG_W, FIG_H = 13.44, 7.56   # 1344 x 756 px at dpi=100 (same aspect ratio as the paper figures)
SAVE_DPI = 200



# Figure 1: Layered experimental architecture

def _rbox(ax, x0, y0, x1, y1, fc, ec, lw=1.6, r=12, z=1):
    p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(p)
    return p


def _rich_line(ax, fig, x, y, parts, size=10.6):
    """Draw one line made of several (text, bold, colour) pieces, left to right."""
    renderer = fig.canvas.get_renderer()
    for txt, bold, colour in parts:
        t = ax.text(x, y, txt, ha="left", va="center", fontsize=size,
                    fontweight="bold" if bold else "normal", color=colour, zorder=6)
        x += t.get_window_extent(renderer).width


def _elbow(ax, pts, r=16, color="#2b4560", lw=1.8, arrow=True):
    """Polyline with rounded corners and an optional arrow head on the final segment."""
    pts = [np.array(p, float) for p in pts]
    verts, codes = [pts[0]], [MPath.MOVETO]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
        d1 = (p1 - p0) / np.linalg.norm(p1 - p0)
        d2 = (p2 - p1) / np.linalg.norm(p2 - p1)
        a = p1 - d1 * min(r, np.linalg.norm(p1 - p0) / 2)
        b = p1 + d2 * min(r, np.linalg.norm(p2 - p1) / 2)
        verts += [a, p1, b]
        codes += [MPath.LINETO, MPath.CURVE3, MPath.CURVE3]
    verts.append(pts[-1])
    codes.append(MPath.LINETO)
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor="none", edgecolor=color, linewidth=lw, zorder=3))
    if arrow:
        d = (pts[-1] - pts[-2]) / np.linalg.norm(pts[-1] - pts[-2])
        n = np.array([-d[1], d[0]])
        tip = pts[-1]
        tri = [tip, tip - d * 13 + n * 6.5, tip - d * 13 - n * 6.5]
        ax.add_patch(plt.Polygon(tri, closed=True, facecolor=color, edgecolor=color, zorder=4))


def save_figure1(out_dir: Path, n_total: int, n_train: int, n_test: int, default_rate: float, n_features: int) -> None:
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1344)
    ax.set_ylim(756, 0)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    band_fc, band_ec = "#f0f4f7", "#9fb0c0"
    txt_dark = "#1a1a1a"

    def band(y0, y1, label, strip_fc, strip_tc):
        _rbox(ax, 37, y0, 1307, y1, band_fc, band_ec, lw=1.6, r=14, z=0)
        _rbox(ax, 37, y0, 93, y1, strip_fc, band_ec, lw=1.6, r=14, z=1)
        ax.add_patch(Rectangle((70, y0 + 1), 23, y1 - y0 - 2, facecolor=strip_fc, edgecolor="none", zorder=1.1))
        ax.plot([93, 93], [y0, y1], color=band_ec, lw=1.2, zorder=1.2)
        ax.text(65, (y0 + y1) / 2, label, rotation=90, ha="center", va="center", fontsize=13,
                fontweight="bold", color=strip_tc, zorder=5)

    def card(x0, y0, x1, y1, head_y1, head_fc, ec, title, title_color, title_size, head_ec=None):
        _rbox(ax, x0, y0, x1, y1, "white", ec, lw=1.6, r=12, z=2)
        _rbox(ax, x0, y0, x1, head_y1, head_fc, head_ec or ec, lw=1.6, r=12, z=2.1)
        ax.add_patch(Rectangle((x0 + 1, head_y1 - 12), x1 - x0 - 2, 12, facecolor=head_fc, edgecolor="none", zorder=2.2))
        ax.plot([x0 + 1, x1 - 1], [head_y1, head_y1], color=head_ec or ec, lw=1.0, zorder=2.3)
        ax.text((x0 + x1) / 2, (y0 + head_y1) / 2, title, ha="center", va="center", fontsize=title_size,
                fontweight="bold", color=title_color, zorder=6)

    # ---- Data layer ----
    band(37, 200, "DATA LAYER", "#d9e6ed", "#2b3f55")
    card(122, 66, 490, 170, 112, "#d9e6ed", "#6f8fb0", "Kaggle Credit Risk Corpus", txt_dark, 14)
    ax.text(140, 128, f"{n_total:,} loan records | {n_features} borrower/loan predictors |", fontsize=10.6,
            ha="left", va="center", color=txt_dark, zorder=6)
    ax.text(140, 149, f"{default_rate * 100:.1f}% baseline default rate", fontsize=10.6,
            ha="left", va="center", color=txt_dark, zorder=6)
    card(548, 66, 916, 170, 112, "#d9e6ed", "#6f8fb0", "Stratified 70/30 Partition (seed=42)", txt_dark, 14)
    _rich_line(ax, fig, 566, 128, [("Training Set: ", True, txt_dark), (f"{n_train:,} rows (70%)", False, txt_dark)])
    _rich_line(ax, fig, 566, 149, [("Held-out Test Set: ", True, txt_dark), (f"{n_test:,} rows (30%)", False, txt_dark)])
    _elbow(ax, [(490, 118), (548, 118)], r=1)

    # Split connectors
    _elbow(ax, [(732, 170), (732, 222), (400, 222), (400, 258)], r=22)
    _elbow(ax, [(732, 170), (732, 222), (995, 222), (995, 258)], r=22)
    ax.text(1062, 223, "Train / Test Split", fontsize=10.6, ha="center", va="center", color=txt_dark,
            bbox=dict(facecolor="white", edgecolor="none", pad=2), zorder=6)

    # Model layer
    band(243, 518, "MODEL LAYER", "#d8e0e6", "#2b3f55")
    # System A
    card(122, 260, 678, 500, 300, "#bb693c", "#bb693c", "SYSTEM A: SYMBOLIC RULE ENGINE", "white", 12.5)
    ax.text(140, 325, "4 Ordered IF-THEN Knockouts + Approve Fallback", fontsize=12.2, fontweight="bold",
            ha="left", va="center", color=txt_dark, zorder=6)
    rules = [
        ("Rule 1:", " loan_percent_income > 0.35 → REJECT"),
        ("Rule 2:", " loan_grade in {E, F, G} → REJECT"),
        ("Rule 3:", " home = RENT & loan_percent_income > 0.25 → REJECT"),
        ("Rule 4:", " default_on_file = Y & loan_percent_income > 0.20 → REJECT"),
        ("Fallback:", " Default approval → REPAID (0)"),
    ]
    for i, (lab, rest) in enumerate(rules):
        y = 351 + i * 22.2
        ax.text(146, y, "•", fontsize=11, color="#bb693c", ha="left", va="center", zorder=6)
        _rich_line(ax, fig, 158, y, [(lab, True, "#bb693c"), (rest, False, txt_dark)])
    _rbox(ax, 138, 461, 534, 488, "#efddd1", "#efddd1", lw=0, r=8, z=3)
    ax.text(150, 475, "Deterministic Policy  ▪  0 Training Rows  ▪  Raw Features", fontsize=10.4,
            ha="left", va="center", color="#444444", zorder=6)

    # System B
    card(708, 260, 1284, 500, 300, "#2c7f77", "#2c7f77", "SYSTEM B: GRADIENT BOOSTED TREES", "white", 12.5)
    ax.text(727, 325, "HistGradientBoostingClassifier Pipeline", fontsize=12.2, fontweight="bold",
            ha="left", va="center", color=txt_dark, zorder=6)
    b_lines = [
        ("Data Prep:", " Median imputation (missing emp_length, int_rate)"),
        ("Encoding:", " Monotonic ordinal grade (A–G) + One-hot categorical encoding"),
        ("Classifier:", " HistGradientBoosting (max_iter=150, lr=0.08, max_leaf_nodes=31)"),
        ("Output:", " Continuous probability scores P(Default) with tuned threshold t"),
    ]
    for i, (lab, rest) in enumerate(b_lines):
        y = 351 + i * 22.2
        ax.text(731, y, "•", fontsize=11, color="#2c7f77", ha="left", va="center", zorder=6)
        _rich_line(ax, fig, 743, y, [(lab, True, txt_dark), (rest, False, txt_dark)], size=10.3)
    _rbox(ax, 724, 461, 1121, 488, "#d4e4e4", "#d4e4e4", lw=0, r=8, z=3)
    ax.text(736, 475, "Statistical Learning  ▪  Pipeline-Fit  ▪  Probability Scoring", fontsize=10.4,
            ha="left", va="center", color="#444444", zorder=6)

    # Evaluation connectors
    _elbow(ax, [(400, 500), (400, 541), (676, 541), (676, 578)], r=22)
    _elbow(ax, [(995, 500), (995, 541), (714, 541), (714, 578)], r=22)
    ax.text(352, 538, "Evaluation", fontsize=10.6, ha="center", va="center", color=txt_dark,
            bbox=dict(facecolor="white", edgecolor="none", pad=2), zorder=6)
    ax.text(1056, 538, "Comparison Audit", fontsize=10.6, ha="center", va="center", color=txt_dark,
            bbox=dict(facecolor="white", edgecolor="none", pad=2), zorder=6)

    # Audit layer
    band(562, 720, "AUDIT LAYER", "#214562", "white")
    _rbox(ax, 122, 578, 1284, 706, "white", "#214562", lw=1.6, r=12, z=2)
    _rbox(ax, 122, 578, 1284, 620, "#214562", "#214562", lw=1.6, r=12, z=2.1)
    ax.add_patch(Rectangle((123, 606), 1160, 14, facecolor="#214562", edgecolor="none", zorder=2.2))
    ax.text(703, 599, "Paired Hold-Out & Repeated 10×5-Fold Cross-Validation Audit", ha="center", va="center",
            fontsize=13.2, fontweight="bold", color="white", zorder=6)
    cols = [
        (141, "Classification Metrics", ["Accuracy, Macro-F1, Class F1-scores,", "McNemar test, Confusion matrix"]),
        (432, "Discrimination & Calibration", ["ROC-AUC, PR-AUC,", "Operating frontier across thresholds"]),
        (716, "Interpretability & Diagnostics", ["Rule trace citation vs.", "Permutation feature importance / SHAP"]),
        (1020, "Validation Rigor", ["Repeated 10×5-fold stratified CV,", "McNemar exact p < 0.001"]),
    ]
    for x, title, lines in cols:
        ax.text(x, 641, title, fontsize=11.6, fontweight="bold", ha="left", va="center", color=txt_dark, zorder=6)
        for j, ln in enumerate(lines):
            ax.text(x, 664 + j * 18, ln, fontsize=10.2, ha="left", va="center", color=txt_dark, zorder=6)
    for x in (414, 698, 1003):
        ax.plot([x, x], [633, 692], color="#9aa5b0", lw=1.0, zorder=5)

    fig.savefig(out_dir / "figure1_architecture.png", dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)



# Figure 2: Prediction breakdown & class capture

def save_figure2(out_dir: Path, y_test: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> None:
    tn_a, fp_a, fn_a, tp_a = confusion_matrix(y_test, pred_a).ravel()
    tn_b, fp_b, fn_b, tp_b = confusion_matrix(y_test, pred_b).ravel()
    n_repaid = int(np.sum(y_test == 0))
    n_default = int(np.sum(y_test == 1))

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=100)
    W, H = FIG_W * 100, FIG_H * 100
    ax1 = fig.add_axes([95 / W, 1 - 685 / H, 553 / W, 610 / H])
    ax2 = fig.add_axes([898 / W, 1 - 685 / H, 420 / W, 610 / H])

    # (a) counts
    categories = ["True Neg.\n(Repaid)", "True Pos.\n(Default)", "False Neg.\n(Missed)", "False Pos.\n(Rejected)"]
    a_vals = [tn_a, tp_a, fn_a, fp_a]
    b_vals = [tn_b, tp_b, fn_b, fp_b]
    x = np.arange(len(categories))
    width = 0.41
    bars_a = ax1.bar(x - width / 2, a_vals, width, label="System A: Symbolic Rules", color=ORANGE, zorder=3)
    bars_b = ax1.bar(x + width / 2, b_vals, width, label="System B: Gradient Boosting", color=TEAL, zorder=3)
    for bars in (bars_a, bars_b):
        for r in bars:
            ax1.text(r.get_x() + r.get_width() / 2, r.get_height() + 80, f"{int(r.get_height()):,}",
                     ha="center", va="bottom", fontsize=10)
    top = max(a_vals + b_vals) * 1.08
    ax1.set_ylim(0, top)
    ax1.set_xlim(-0.585, 3.67)
    ax1.set_title(f"(a) Test Prediction Breakdown (n = {len(y_test):,})", fontsize=14, fontweight="bold", pad=34)
    ax1.set_ylabel("Number of Applicants", fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=10.5)
    ax1.tick_params(axis="y", labelsize=10.5)
    ax1.legend(loc="upper right", fontsize=11, framealpha=1, edgecolor="#cccccc")
    ax1.grid(axis="y", color="#dddddd", linewidth=0.8, alpha=0.8, zorder=0)
    ax1.set_axisbelow(True)

    # (b) class capture vs error
    rows = [
        (f"Actual Repaid (n = {n_repaid:,})\nSystem A: Symbolic Rules", tn_a / n_repaid * 100, BLUE, "Error", ""),
        (f"Actual Repaid (n = {n_repaid:,})\nSystem B: Gradient Boosting", tn_b / n_repaid * 100, NAVY, "Error", ""),
        (f"Actual Defaults (n = {n_default:,})\nSystem A: Symbolic Rules", tp_a / n_default * 100, ORANGE, "Missed", "Default Recall"),
        (f"Actual Defaults (n = {n_default:,})\nSystem B: Gradient Boosting", tp_b / n_default * 100, TEAL, "Missed", "Default Recall"),
    ]
    ypos = np.arange(len(rows))
    for i, (lab, val, col, rem_lab, hit_lab) in enumerate(rows):
        ax2.barh(i, val, height=0.81, color=col, zorder=3)
        ax2.barh(i, 100 - val, left=val, height=0.81, color=GREY, zorder=3)
        hit_txt = f"{val:.1f}%" + (f"\n{hit_lab}" if hit_lab else "")
        ax2.text(val / 2, i, hit_txt, ha="center", va="center", color="white", fontsize=11, zorder=5, linespacing=1.25)
        rem = 100 - val
        if rem >= 3:
            rem_txt = f"{rem:.1f}%\n{rem_lab}"
            ax2.text(val + rem / 2, i, rem_txt, ha="center", va="center", color="#111111", fontsize=11,
                     zorder=5, linespacing=1.25, bbox=dict(facecolor=GREY, edgecolor="none", pad=1.5) if rem < 15 else None)
        else:
            ax2.text(val + rem / 2, i, f"{rem:.1f}%", ha="center", va="center", color="#111111", fontsize=11,
                     zorder=5, bbox=dict(facecolor=GREY, edgecolor="none", pad=2.5))
    ax2.set_yticks(ypos)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=10.5, linespacing=1.3)
    ax2.set_ylim(len(rows) - 0.5, -0.5)
    ax2.set_xlim(0, 105)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.tick_params(axis="x", labelsize=10.5)
    ax2.set_xlabel("Share of Actual Class (%)", fontsize=12)
    ax2.set_title("(b) Class-Level Capture vs. Error Rate", fontsize=14, fontweight="bold", pad=34)
    ax2.grid(axis="x", color="#dddddd", linewidth=0.8, alpha=0.8, zorder=0)
    ax2.set_axisbelow(True)

    fig.savefig(out_dir / "figure2_prediction_breakdown.png", dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)



# Figure 3: Precision-recall operating curve & permutation importance

def save_figure3(out_dir: Path, y_test: np.ndarray, pred_a: np.ndarray, probs_b: np.ndarray,
                 perm_result, feature_names: list[str]) -> None:
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=100)
    W, H = FIG_W * 100, FIG_H * 100
    ax1 = fig.add_axes([93 / W, 1 - 680 / H, 552 / W, 590 / H])
    ax2 = fig.add_axes([903 / W, 1 - 680 / H, 419 / W, 590 / H])

    # (a) precision-recall operating curve
    precs, recs, _ = precision_recall_curve(y_test, probs_b)
    keep = recs > 0.30
    recs, precs = recs[keep][::-1], precs[keep][::-1]

    pr_auc = average_precision_score(y_test, probs_b)
    rec_a = recall_score(y_test, pred_a, pos_label=1, zero_division=0)
    prec_a = precision_score(y_test, pred_a, pos_label=1, zero_division=0)

    y_lo = min(0.60, np.floor((prec_a - 0.10) / 0.05) * 0.05)
    x_lo = min(0.45, np.floor((rec_a - 0.04) / 0.05) * 0.05)
    ax1.fill_between(recs, precs, y_lo - 1, color="#e6f1f0", zorder=1)
    ax1.plot(recs, precs, color=TEAL, linewidth=2.4, zorder=3)
    ax1.plot([], [], color=TEAL, linewidth=2.4, marker="o", markersize=6,
             label=f"System B (GBDT PR-AUC = {pr_auc:.3f})")
    for t_mark in [0.70, 0.50, 0.30, 0.20]:
        p_m = (probs_b >= t_mark).astype(int)
        r_m = recall_score(y_test, p_m, pos_label=1, zero_division=0)
        pr_m = precision_score(y_test, p_m, pos_label=1, zero_division=0)
        ax1.scatter([r_m], [pr_m], color=TEAL, s=45, zorder=4)
        ax1.annotate(f"t = {t_mark:.2f}", (r_m, pr_m), textcoords="offset points", xytext=(8, 7), fontsize=10.5)
    ax1.scatter([rec_a], [prec_a], marker="D", s=170, color=ORANGE, zorder=5,
                label=f"System A (4 Rules: R = {rec_a:.2f}, P = {prec_a:.2f})")
    ax1.set_xlim(x_lo, 0.90)
    ax1.set_ylim(y_lo, 1.05)
    ax1.set_xlabel("Default Recall (Sensitivity)", fontsize=12)
    ax1.set_ylabel("Default Precision", fontsize=12)
    ax1.set_title("Default Precision-Recall Operating Curve", fontsize=14, fontweight="bold", pad=30)
    ax1.tick_params(labelsize=10.5)
    ax1.xaxis.set_major_locator(MultipleLocator(0.10))
    ax1.yaxis.set_major_locator(MultipleLocator(0.10))
    ax1.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax1.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax1.grid(True, linestyle="--", color="#cfd8d6", linewidth=0.8, alpha=0.9, zorder=0)
    ax1.legend(loc="lower left", fontsize=10.5, framealpha=0.95, edgecolor="#cccccc")

    # (b) permutation importance lollipop (top 8 features)
    importances = perm_result.importances_mean
    order = np.argsort(importances)[::-1][:8]
    feats = [feature_names[i] for i in order]
    vals = importances[order]
    cols = [ORANGE if f in RULE_FEATURES else NAVY for f in feats]
    ypos = np.arange(len(feats))
    for yv, v, c in zip(ypos, vals, cols):
        ax2.hlines(yv, 0, v, color=c, linewidth=2.6, zorder=3)
        ax2.plot(v, yv, "o", color=c, markersize=9, zorder=4)
        ax2.text(v + 0.003, yv, f"{v:.3f}", va="center", ha="left", fontsize=10.5)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels(feats, fontsize=10.5)
    ax2.set_ylim(len(feats) - 0.5, -0.52)
    x_hi = max(0.09, np.ceil(vals.max() / 0.02) * 0.02 + 0.01)
    ax2.set_xlim(0, x_hi)
    ax2.xaxis.set_major_locator(MultipleLocator(0.02))
    ax2.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax2.tick_params(axis="x", labelsize=10.5)
    ax2.set_xlabel("Accuracy Drop on Shuffle (20 Repeats)", fontsize=12)
    ax2.set_title("Feature Importance Lollipop Profile", fontsize=14, fontweight="bold", pad=30)
    ax2.grid(axis="x", linestyle="--", color="#cfd8d6", linewidth=0.8, alpha=0.9, zorder=0)
    ax2.legend(handles=[
        Line2D([], [], marker="o", linestyle="", color=ORANGE, markersize=10, label="Used in System A rules"),
        Line2D([], [], marker="o", linestyle="", color=NAVY, markersize=10, label="Captured only by GBDT"),
    ], loc="lower right", fontsize=10.5, framealpha=0.95, edgecolor="#cccccc")

    fig.text(20 / W, 1 - 40 / H, "(a)", fontsize=18, fontweight="bold", ha="left", va="center")
    fig.text(681 / W, 1 - 40 / H, "(b)", fontsize=18, fontweight="bold", ha="left", va="center")

    fig.savefig(out_dir / "figure3_threshold_and_importance.png", dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)


def save_plots(out_dir: Path, df: pd.DataFrame, X_train, X_test, y_test, pred_a, pred_b, probs_b, perm_result) -> None:
    n_features = df.shape[1] - 1
    save_figure1(out_dir, len(df), len(X_train), len(X_test), float(df["loan_status"].mean()), n_features)
    save_figure2(out_dir, y_test, pred_a, pred_b)
    save_figure3(out_dir, y_test, pred_a, probs_b, perm_result, list(X_test.columns))


def main() -> None:
    df = load_dataset(DATA_FILE)
    X = df.drop(columns=["loan_status"])
    y = df["loan_status"].astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )

    # System A on hold-out test set
    pred_a, audit_reasons = predict_symbolic_with_audit(X_test)
    acc_a = accuracy_score(y_test, pred_a)
    f1_macro_a = f1_score(y_test, pred_a, average="macro")
    roc_a = roc_auc_score(y_test, pred_a)
    pr_a = average_precision_score(y_test, pred_a)

    # System B on hold-out test set
    gbdt_pipe = build_gbdt_pipeline(X_train)
    gbdt_pipe.fit(X_train, y_train)
    probs_b = gbdt_pipe.predict_proba(X_test)[:, 1]
    pred_b = (probs_b >= 0.50).astype(int)

    acc_b = accuracy_score(y_test, pred_b)
    f1_macro_b = f1_score(y_test, pred_b, average="macro")
    roc_b = roc_auc_score(y_test, probs_b)
    pr_b = average_precision_score(y_test, probs_b)

    # Zero-rule baseline (predict all 0 = Repaid)
    pred_zero = np.zeros_like(y_test)
    acc_zero = accuracy_score(y_test, pred_zero)
    f1_macro_zero = f1_score(y_test, pred_zero, average="macro")

    p_val = exact_mcnemar_pvalue(y_test, pred_a, pred_b)

    print(f"Dataset rows: {len(df)} | Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"Zero-Rule Baseline -> Acc={acc_zero:.3f}, Macro-F1={f1_macro_zero:.3f}")
    print(f"System A (Rules)   -> Acc={acc_a:.3f} ({int(np.sum(pred_a == y_test))}/{len(y_test)}), Macro-F1={f1_macro_a:.3f}, ROC-AUC={roc_a:.3f}, PR-AUC={pr_a:.3f}")
    print(f"System B (GBDT)    -> Acc={acc_b:.3f} ({int(np.sum(pred_b == y_test))}/{len(y_test)}), Macro-F1={f1_macro_b:.3f}, ROC-AUC={roc_b:.3f}, PR-AUC={pr_b:.3f}")
    print(f"Exact McNemar p-value (System A vs System B): {p_val:.4e}")

    print("\n--- Classification Report: System A ---")
    print(classification_report(y_test, pred_a, target_names=["Repaid (0)", "Default (1)"], digits=2))

    print("--- Classification Report: System B (threshold=0.50) ---")
    print(classification_report(y_test, pred_b, target_names=["Repaid (0)", "Default (1)"], digits=2))

    print_rule_audit(y_test, pred_a, audit_reasons)
    print_threshold_sweep(y_test, probs_b)

    # Repeated 10x5-fold stratified cross-validation
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)
    cv_acc_a, cv_f1_a = [], []
    cv_acc_b, cv_f1_b = [], []

    for train_idx, val_idx in rskf.split(X, y):
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]

        p_rule, _ = predict_symbolic_with_audit(X_va)
        cv_acc_a.append(accuracy_score(y_va, p_rule))
        cv_f1_a.append(f1_score(y_va, p_rule, average="macro"))

        pipe_cv = build_gbdt_pipeline(X_tr)
        pipe_cv.fit(X_tr, y_tr)
        p_gbdt = pipe_cv.predict(X_va)
        cv_acc_b.append(accuracy_score(y_va, p_gbdt))
        cv_f1_b.append(f1_score(y_va, p_gbdt, average="macro"))

    print("\n--- Repeated 10x5-Fold Stratified CV ---")
    print(f"System A -> Acc: {np.mean(cv_acc_a):.3f} +/- {np.std(cv_acc_a):.3f} | Macro-F1: {np.mean(cv_f1_a):.3f} +/- {np.std(cv_f1_a):.3f}")
    print(f"System B -> Acc: {np.mean(cv_acc_b):.3f} +/- {np.std(cv_acc_b):.3f} | Macro-F1: {np.mean(cv_f1_b):.3f} +/- {np.std(cv_f1_b):.3f}")

    # Permutation importance on test set
    perm_result = permutation_importance(
        gbdt_pipe, X_test, y_test, n_repeats=20, random_state=RANDOM_STATE, scoring="accuracy"
    )
    out_dir = Path(__file__).resolve().parent
    save_plots(out_dir, df, X_train, X_test, y_test, pred_a, pred_b, probs_b, perm_result)
    print(f"\nSaved charts to: {out_dir}")


if __name__ == "__main__":
    main()