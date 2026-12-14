"""Streamlit app: Heart Disease Prediction - centralized stacking ensemble, federated MLP (FedAvg) and SHAP.

Re-implements the notebook MAIN-HeartDisease_Stacking_Federated.ipynb on the UCI Heart Disease data in ./data.
"""
import copy
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, hinge_loss, log_loss,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

SEED = 42
ROUNDS, LOCAL_EPOCHS, BATCH, LR = 17, 3, 16, 1e-3
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SITES = {"Cleveland": "processed.cleveland.data", "Hungarian": "processed.hungarian.data",
         "Switzerland": "processed.switzerland.data", "VA Long Beach": "processed.va.data"}
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang",
        "oldpeak", "slope", "ca", "thal", "num"]
FEATURES = COLS[:-1]

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="wide")


# ----------------------------------------------------------------------------- data
@st.cache_data
def load_clients():
    clients = {}
    for name, f in SITES.items():
        d = pd.read_csv(os.path.join(DATA_DIR, f), header=None, names=COLS, na_values="?")
        d = d.apply(pd.to_numeric, errors="coerce")
        d["num"] = (d["num"] > 0).astype(int)  # 0 = no illness, 1 = illness
        clients[name] = d
    return clients


def paper_table(y_true, y_pred):
    """Same layout as the paper's Tables I / III."""
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred)
    pw, rw, fw, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted")
    t = pd.DataFrame({"Class 0: No Illness": [p[0], r[0], f[0]],
                      "Class 1: Illness": [p[1], r[1], f[1]],
                      "Overall": [pw, rw, fw]}, index=["Precision", "Recall", "F1-Score"]).round(2)
    t.index.name = "Metric"
    return t


def conf_matrix_fig(y_true, y_pred, title):
    fig, ax = plt.subplots(figsize=(4.2, 3.5))
    labels = ["No Disease (0)", "Disease (1)"]
    sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
    ax.set_title(title); ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- phase 1
@st.cache_resource(show_spinner=False)
def train_centralized():
    clients = load_clients()
    data = pd.concat(clients.values(), ignore_index=True)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X = pd.DataFrame(scaler.fit_transform(imputer.fit_transform(data[FEATURES])), columns=FEATURES)
    y = data["num"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    base = [("rf", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)),
            ("et", ExtraTreesClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)),
            ("gb", GradientBoostingClassifier(random_state=SEED)),
            ("lr", LogisticRegression(max_iter=1000))]
    stack = StackingClassifier(estimators=base, final_estimator=RidgeClassifier(), stack_method="predict_proba",
                               cv=StratifiedKFold(10, shuffle=True, random_state=SEED))
    stack.fit(X_train, y_train)
    return {"stack": stack, "imputer": imputer, "scaler": scaler, "data": data,
            "X_train": X_train, "X_test": X_test, "y_test": y_test.values,
            "y_pred": stack.predict(X_test), "score": stack.decision_function(X_test)}


# ----------------------------------------------------------------------------- phase 2
class MLP(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 2))

    def forward(self, x):
        return self.net(x)


def train_local(model, X, y):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    model.train()
    for _ in range(LOCAL_EPOCHS):
        for xb, yb in DataLoader(TensorDataset(X, y), batch_size=BATCH, shuffle=True):
            opt.zero_grad(); F.cross_entropy(model(xb), yb).backward(); opt.step()
    return model.state_dict()


@st.cache_resource(show_spinner=False)
def train_federated():
    clients = load_clients()
    local = {}
    for name, d in clients.items():  # every client preprocesses its own data
        Xc = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(d[FEATURES])
        Xc = StandardScaler().fit_transform(Xc)
        Xtr, Xte, ytr, yte = train_test_split(Xc, d["num"].values, test_size=0.2,
                                              stratify=d["num"].values, random_state=SEED)
        local[name] = (torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr),
                       torch.tensor(Xte, dtype=torch.float32), torch.tensor(yte))
    X_test = torch.cat([v[2] for v in local.values()])
    y_test = torch.cat([v[3] for v in local.values()]).numpy()
    n_k = {k: len(v[0]) for k, v in local.items()}
    N = sum(n_k.values())

    def evaluate(model):
        model.eval()
        with torch.no_grad():
            return F.softmax(model(X_test), dim=1)[:, 1].numpy()

    torch.manual_seed(SEED); np.random.seed(SEED)
    global_model = MLP(len(FEATURES))
    history = []
    for r in range(ROUNDS):
        states = [train_local(copy.deepcopy(global_model), Xtr, ytr) for Xtr, ytr, _, _ in local.values()]
        global_model.load_state_dict({key: sum(s[key] * (n_k[name] / N) for s, name in zip(states, local))
                                      for key in states[0]})  # FedAvg: w = sum(n_k / N * w_k)
        history.append(accuracy_score(y_test, (evaluate(global_model) >= 0.5).astype(int)))
    proba = evaluate(global_model)
    return {"n_k": n_k, "y_test": y_test, "proba": proba, "pred": (proba >= 0.5).astype(int), "history": history}


# ----------------------------------------------------------------------------- explainability
@st.cache_resource(show_spinner=False)
def compute_shap(n_samples=60):
    c = train_centralized()
    stack = c["stack"]
    f = lambda a: stack.decision_function(pd.DataFrame(a, columns=FEATURES))
    explainer = shap.KernelExplainer(f, shap.kmeans(c["X_train"], 10))
    X_sub = c["X_test"].iloc[:n_samples]
    values = explainer.shap_values(X_sub, nsamples=200, silent=True)
    return X_sub, values


def losses(score, y):
    t = 2 * np.asarray(y) - 1
    return {"Ridge Loss": np.mean((score - t) ** 2),
            "Binary Cross-Entropy Loss": log_loss(y, 1 / (1 + np.exp(-score))),
            "Hinge Loss": hinge_loss(y, score)}


# ----------------------------------------------------------------------------- UI
st.title("❤️ Heart Disease Prediction")
st.caption("Centralized stacking ensemble · Federated learning (FedAvg MLP) · SHAP explainability — "
           "UCI Heart Disease data (920 records, 4 institutions, 13 features)")

tabs = st.tabs(["Overview", "Centralized stacking", "Federated learning", "Loss comparison",
                "SHAP", "Try a prediction"])

with tabs[0]:
    clients = load_clients()
    data = pd.concat(clients.values(), ignore_index=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Records", len(data))
    c2.metric("Disease (class 1)", int(data["num"].sum()))
    c3.metric("No disease (class 0)", int((data["num"] == 0).sum()))
    st.markdown(
        """
**Phase 1: centralized.** Missing values (`?`) → median imputation → `StandardScaler` → 80:20 stratified split →
base learners (Random Forest, Extra Trees, Gradient Boosting, Logistic Regression) → Ridge Classifier meta-learner
trained on 10-fold out-of-fold predictions.

**Phase 2: federated.** 4 clients (Cleveland, Hungarian, Switzerland, VA Long Beach), each with its own preprocessing and
80:20 split. Local MLP `13 → 64 → 32 → 2`, 3 local epochs per round, 17 rounds, aggregated with FedAvg and evaluated on
the composite test set.

The models are trained the first time you open a tab (this can take a minute) and are then cached.
        """
    )
    st.subheader("Records per institution")
    per_site = pd.DataFrame({name: {"Records": len(d), "Disease": int(d["num"].sum()),
                                    "No disease": int((d["num"] == 0).sum())} for name, d in clients.items()}).T
    st.dataframe(per_site, width="stretch")
    st.subheader("Sample of the data")
    st.dataframe(data.head(20), width="stretch")

with tabs[1]:
    with st.spinner("Training the stacking ensemble (10-fold out-of-fold)…"):
        c = train_centralized()
    st.subheader("Table I: performance metrics, centralized stacking ensemble")
    col1, col2 = st.columns([3, 2])
    with col1:
        st.dataframe(paper_table(c["y_test"], c["y_pred"]), width="stretch")
        st.metric("Accuracy", f"{accuracy_score(c['y_test'], c['y_pred']):.4f}")
        st.caption(f"Train: {c['X_train'].shape} · Test: {c['X_test'].shape}")
    with col2:
        st.pyplot(conf_matrix_fig(c["y_test"], c["y_pred"], "Centralized stacking ensemble"))

with tabs[2]:
    with st.spinner("Running federated training (17 rounds × 4 clients)…"):
        fed = train_federated()
    st.subheader("Table III: performance metrics, federated global model")
    col1, col2 = st.columns([3, 2])
    with col1:
        st.dataframe(paper_table(fed["y_test"], fed["pred"]), width="stretch")
        m1, m2 = st.columns(2)
        m1.metric("Accuracy", f"{accuracy_score(fed['y_test'], fed['pred']):.4f}")
        m2.metric("ROC-AUC", f"{roc_auc_score(fed['y_test'], fed['proba']):.4f}")
        st.caption(f"Client train sizes: {fed['n_k']} · composite test set: {len(fed['y_test'])}")
    with col2:
        st.pyplot(conf_matrix_fig(fed["y_test"], fed["pred"], "Federated global model"))
    col3, col4 = st.columns(2)
    with col3:
        fpr, tpr, _ = roc_curve(fed["y_test"], fed["proba"])
        fig, ax = plt.subplots(figsize=(4.8, 3.6))
        ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(fed['y_test'], fed['proba']):.3f}")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_title("ROC curve: federated model"); ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate"); ax.legend(); fig.tight_layout()
        st.pyplot(fig)
    with col4:
        fig, ax = plt.subplots(figsize=(4.8, 3.6))
        ax.plot(range(1, ROUNDS + 1), fed["history"], marker="o")
        ax.set_title("Global-model accuracy per communication round")
        ax.set_xlabel("Round"); ax.set_ylabel("Composite test accuracy"); fig.tight_layout()
        st.pyplot(fig)

with tabs[3]:
    with st.spinner("Preparing both models…"):
        c = train_centralized(); fed = train_federated()
    st.subheader("Table II: computed loss function values")
    fed_loss = losses(2 * fed["proba"] - 1, fed["y_test"])
    fed_loss["Binary Cross-Entropy Loss"] = log_loss(fed["y_test"], fed["proba"])
    st.dataframe(pd.DataFrame({"Centralised Value": losses(c["score"], c["y_test"]),
                               "Federated Value": fed_loss}).round(4), width="stretch")

with tabs[4]:
    st.subheader("SHAP: centralized stacking model")
    st.caption("KernelExplainer on the first 60 test samples (200 samples per explanation) to keep the app responsive.")
    with st.spinner("Computing SHAP values (can take a minute)…"):
        X_sub, values = compute_shap()
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Local contributions**")
        shap.summary_plot(values, X_sub, show=False)
        st.pyplot(plt.gcf(), clear_figure=True)
    with col2:
        st.markdown("**Mean |SHAP| per feature**")
        shap.summary_plot(values, X_sub, plot_type="bar", show=False)
        st.pyplot(plt.gcf(), clear_figure=True)

with tabs[5]:
    st.subheader("Try a prediction")
    st.warning("Educational demo only. This is not medical advice or a diagnostic tool.")
    with st.spinner("Preparing the model…"):
        c = train_centralized()
    with st.form("predict"):
        a, b, d = st.columns(3)
        age = a.number_input("Age", 20, 90, 54)
        sex = b.selectbox("Sex", [1, 0], format_func=lambda v: "Male" if v == 1 else "Female")
        cp = d.selectbox("Chest pain type (cp)", [1, 2, 3, 4],
                         format_func=lambda v: {1: "1 · typical angina", 2: "2 · atypical angina",
                                                3: "3 · non-anginal pain", 4: "4 · asymptomatic"}[v], index=3)
        trestbps = a.number_input("Resting blood pressure (trestbps)", 80, 220, 130)
        chol = b.number_input("Serum cholesterol (chol, mg/dl)", 100, 600, 240)
        fbs = d.selectbox("Fasting blood sugar > 120 mg/dl (fbs)", [0, 1], format_func=lambda v: "Yes" if v else "No")
        restecg = a.selectbox("Resting ECG (restecg)", [0, 1, 2],
                              format_func=lambda v: {0: "0 · normal", 1: "1 · ST-T abnormality",
                                                     2: "2 · LV hypertrophy"}[v])
        thalach = b.number_input("Max heart rate (thalach)", 60, 220, 150)
        exang = d.selectbox("Exercise-induced angina (exang)", [0, 1], format_func=lambda v: "Yes" if v else "No")
        oldpeak = a.number_input("ST depression (oldpeak)", 0.0, 7.0, 1.0, step=0.1)
        slope = b.selectbox("Slope of peak exercise ST (slope)", [1, 2, 3],
                            format_func=lambda v: {1: "1 · upsloping", 2: "2 · flat", 3: "3 · downsloping"}[v], index=1)
        ca = d.selectbox("Major vessels colored by fluoroscopy (ca)", [0, 1, 2, 3])
        thal = a.selectbox("Thalassemia (thal)", [3, 6, 7],
                           format_func=lambda v: {3: "3 · normal", 6: "6 · fixed defect", 7: "7 · reversible defect"}[v])
        submitted = st.form_submit_button("Predict")
    if submitted:
        row = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]],
                           columns=FEATURES)
        x = pd.DataFrame(c["scaler"].transform(c["imputer"].transform(row)), columns=FEATURES)
        score = float(c["stack"].decision_function(x)[0])
        label = int(c["stack"].predict(x)[0])
        if label == 1:
            st.error(f"Model output: **heart disease likely** (class 1) · meta-learner score {score:+.3f}")
        else:
            st.success(f"Model output: **heart disease unlikely** (class 0) · meta-learner score {score:+.3f}")
        probs = {name: float(est.predict_proba(x)[0, 1]) for name, est in c["stack"].named_estimators_.items()}
        st.markdown("**Base-learner probability of disease**")
        st.bar_chart(pd.Series(probs, name="P(disease)"))
