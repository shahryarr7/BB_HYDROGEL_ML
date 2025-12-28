"""ML-Guided Synthesis of Bottlebrush PEG Hydrogels — Mechanical Properties (script)"""

# ---- Intro markdown omitted ----


# === 1) Core setup ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Modeling
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.multioutput import MultiOutputRegressor

# Use LightGBM as tabular workhorse
try:
    from lightgbm import LGBMRegressor
except Exception as e:
    raise ImportError("LightGBM not found. Install with: pip install lightgbm") from e

# SHAP for interpretability
try:
    import shap
except Exception as e:
    print("Warning: SHAP not found. Install with: pip install shap")
    shap = None

# Bayesian optimization for candidate proposals
try:
    from skopt import gp_minimize
    from skopt.space import Real, Integer, Categorical
    from skopt.utils import use_named_args
except Exception as e:
    print("Warning: scikit-optimize not found. Install with: pip install scikit-optimize")
    gp_minimize = None

# Reproducibility
import random
np.random.seed(42)
random.seed(42)

print("Environment ready.")


# ---- Data & Schema ----


# === 2) Load & clean data ===
# >>>>> EDIT THESE <<<<<
DATA_PATH = "hydrogel_data.csv"      # path to your dataset
TARGETS   = ["G_prime", "lambda_break", "tan_delta"]  # replace with your targets
FEATURES_KEEP = None  # e.g., ["M_sidechain","n_sc","crosslinker_pct","UV_dose","solids_pct","temperature"]

# Load
if DATA_PATH.endswith(".parquet"):
    df = pd.read_parquet(DATA_PATH)
else:
    df = pd.read_csv(DATA_PATH)

# Drop rows with missing targets
df = df.dropna(subset=TARGETS).copy()

# If selecting specific features
if FEATURES_KEEP is not None:
    X = df[FEATURES_KEEP].copy()
else:
    X = df.drop(columns=[c for c in TARGETS if c in df.columns], errors="ignore").copy()

# Basic cleaning: drop obviously non-numeric cols (or convert as needed)
for col in X.columns:
    if not np.issubdtype(X[col].dtype, np.number):
        # try convert
        try:
            X[col] = pd.to_numeric(X[col], errors="coerce")
        except Exception:
            pass
X = X.select_dtypes(include=[np.number]).copy()

# Targets (log-transform skewed outputs; add epsilon to avoid log(0))
epsilon = 1e-6
y = pd.DataFrame({t: np.log10(df[t].astype(float) + epsilon) for t in TARGETS})

print("Data shape:", X.shape, "Targets shape:", y.shape)
display(df.head(3))


# ---- Features ----


# === 3) Feature engineering ===
X_fe = X.copy()

# Add features if present
if set(["M_sidechain","n_sc"]).issubset(X_fe.columns):
    X_fe["overlap_param"] = X_fe["M_sidechain"]**0.6 / (X_fe["n_sc"].replace(0, np.nan))
    X_fe["overlap_param"] = X_fe["overlap_param"].fillna(X_fe["overlap_param"].median())

if set(["crosslinker_pct","solids_pct"]).issubset(X_fe.columns):
    X_fe["network_density"] = X_fe["crosslinker_pct"] / (X_fe["solids_pct"].replace(0, np.nan))
    X_fe["network_density"] = X_fe["network_density"].fillna(X_fe["network_density"].median())

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_fe, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print("Train:", X_train_s.shape, "Test:", X_test_s.shape)


# ---- Train ----


# === 4) Train & evaluate ===
params = dict(
    n_estimators=600,
    learning_rate=0.03,
    max_depth=6,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_lambda=0.2,
    random_state=42
)

base = LGBMRegressor(**params)
model = MultiOutputRegressor(base)
model.fit(X_train_s, y_train)

# Evaluate
y_pred = model.predict(X_test_s)
for i, t in enumerate(TARGETS):
    mae = mean_absolute_error(y_test[t], y_pred[:, i])
    r2  = r2_score(y_test[t], y_pred[:, i])
    print(f"{t:15s}  MAE(log10): {mae:.3f}   R2: {r2:.3f}")


# ---- SHAP ----


# === 5) SHAP analysis (first target as example) ===
if shap is None:
    print("SHAP is not installed. Skipping interpretability.")
else:
    # Use the first estimator (for the first target)
    est0 = model.estimators_[0]
    explainer = shap.Explainer(est0, X_train_s)
    shap_values = explainer(X_test_s)

    # Summary plot of feature importance (for the first target)
    shap.summary_plot(shap_values, features=X_test, feature_names=X_test.columns.tolist(), show=False)
    plt.tight_layout()
    plt.show()


# ---- Bayesian Optimization ----


# === 6) Candidate proposal via Bayesian optimization ===
if gp_minimize is None:
    print("scikit-optimize not installed. Skipping BO.")
else:
    # >>>>> EDIT TARGETS & SPACE <<<<<
    TARGET_Gp      = 1500.0   # Pa
    TARGET_lambda  = 8.0
    TARGET_tand    = 0.2

    # Define search space (edit bounds and variable names to match your columns)
    space  = []
    used_cols = []

    if "UV_dose" in X.columns:
        space.append(Real(200, 2000, name='UV_dose'))
        used_cols.append("UV_dose")
    if "crosslinker_pct" in X.columns:
        space.append(Real(2, 20, name='crosslinker_pct'))
        used_cols.append("crosslinker_pct")
    if "solids_pct" in X.columns:
        space.append(Real(5, 25, name='solids_pct'))
        used_cols.append("solids_pct")
    if "M_sidechain" in X.columns:
        space.append(Real(1e3, 1e5, name='M_sidechain'))
        used_cols.append("M_sidechain")
    if "n_sc" in X.columns:
        space.append(Integer(10, 80, name='n_sc'))
        used_cols.append("n_sc")

    if not space:
        raise ValueError("No BO variables found in your feature set. Add bounds above.")

    # Weighting for objective (tune as needed)
    w_Gp, w_lmbd, w_tand = 1.0, 0.3, 0.2

    @use_named_args(space)
    def objective(**params):
        # Build a one-row frame with the chosen variables; add engineered features
        x = pd.DataFrame([params])
        # Add engineered features if required
        if set(["M_sidechain","n_sc"]).issubset(x.columns):
            x["overlap_param"] = x["M_sidechain"]**0.6 / (x["n_sc"].replace(0, np.nan))
            x["overlap_param"] = x["overlap_param"].fillna(0.0)
        if set(["crosslinker_pct","solids_pct"]).issubset(x.columns):
            x["network_density"] = x["crosslinker_pct"] / (x["solids_pct"].replace(0, np.nan))
            x["network_density"] = x["network_density"].fillna(0.0)

        # Align columns to X_train features
        x_full = pd.DataFrame(columns=X_train.columns)
        for c in X_train.columns:
            x_full[c] = x[c] if c in x.columns else 0.0

        xs = scaler.transform(x_full)
        yhat_log = model.predict(xs)
        yhat = 10**yhat_log  # invert log10

        # yhat order matches TARGETS
        # Penalize deviations from targets (quadratic), plus soft penalty on tan delta
        Gp_hat, lmbd_hat, tand_hat = yhat[0,0], yhat[0,1], yhat[0,2]

        loss = (
            w_Gp   * (Gp_hat - TARGET_Gp)**2 +
            w_lmbd * max(0.0, TARGET_lambda - lmbd_hat)**2 +
            w_tand * max(0.0, tand_hat - TARGET_tand)**2
        )
        return loss

    res = gp_minimize(objective, space, n_calls=40, random_state=42)
    best_params = dict(zip([d.name for d in space], res.x))
    print("Suggested next synthesis (BO):")
    for k,v in best_params.items():
        print(f"  {k}: {v}")


# ---- Visualization ----


# === 7) Visualization ===
fig, ax = plt.subplots()
y_pred = model.predict(X_test_s)
ax.scatter(10**y_test[TARGETS[0]], 10**y_pred[:,0], label=TARGETS[0])
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel("Measured (Pa)")
ax.set_ylabel("Predicted (Pa)")
ax.legend()
plt.show()


# ---- Next steps (see notebook) ----
