"""Streamlit-приложение: кредитный скоринг Home Credit."""

import os
import sys
import math
from datetime import date

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st
from src.config import MODELS_DIR, TRAIN_FILE, TARGET_COL


NO_WORK_VALUE = 365243

REAL_FEATURES = [
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
    "CREDIT_GOODS_DIFF",
    "DAYS_BIRTH", "DAYS_EMPLOYED",
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
]


@st.cache_resource
def load_models():
    pipe = joblib.load(os.path.join(MODELS_DIR, "preprocessing_pipeline.joblib"))
    model = joblib.load(os.path.join(MODELS_DIR, "lightgbm_model.joblib"))
    columns = joblib.load(os.path.join(MODELS_DIR, "model_columns.joblib"))
    importance = joblib.load(os.path.join(MODELS_DIR, "feature_importance_shap.joblib"))
    return pipe, model, columns, importance


@st.cache_resource
def load_explainer(_model):
    return shap.TreeExplainer(_model)


@st.cache_data
def load_defaults():
    d = joblib.load(os.path.join(MODELS_DIR, "defaults.joblib"))
    return d["num"], d["cat"]


pipe, model, columns, importance = load_models()
explainer = load_explainer(model)
num_medians, cat_modes = load_defaults()

st.title("Кредитный скоринг Home Credit")
st.write("Заполните данные клиента - модель оценит вероятность дефолта и объяснит вклад каждого ответа.")

with st.form("client_form"):
    st.subheader("Кредит")
    amt_income = st.number_input("Доход (AMT_INCOME_TOTAL)", min_value=0.0, value=150000.0)
    amt_credit = st.number_input("Сумма кредита (AMT_CREDIT)", min_value=0.0, value=500000.0)
    amt_annuity = st.number_input("Регулярный платёж (AMT_ANNUITY)", min_value=0.0, value=25000.0)
    amt_goods = st.number_input("Стоимость товара (AMT_GOODS_PRICE)", min_value=0.0, value=450000.0)

    st.subheader("Клиент")
    birth_date = st.date_input(
        "Дата рождения",
        value=date(1985, 1, 1),
        min_value=date(1920, 1, 1),
        max_value=date.today(),
    )
    employment_date = st.date_input(
        "Дата последнего трудоустройства",
        value=date(2020, 1, 1),
        min_value=date(1920, 1, 1),
        max_value=date.today(),
    )
    no_work = st.checkbox("Не работает", value=False)

    st.subheader("Внешние рейтинги")
    st.caption("Если кредитной истории нет - отметьте «нет данных».")
    ext1_missing = st.checkbox("EXT_SOURCE_1 - нет данных", value=False)
    ext1 = st.slider("EXT_SOURCE_1", 0.0, 1.0, 0.5, disabled=ext1_missing)
    ext2_missing = st.checkbox("EXT_SOURCE_2 - нет данных", value=False)
    ext2 = st.slider("EXT_SOURCE_2", 0.0, 1.0, 0.5, disabled=ext2_missing)
    ext3_missing = st.checkbox("EXT_SOURCE_3 - нет данных", value=False)
    ext3 = st.slider("EXT_SOURCE_3", 0.0, 1.0, 0.5, disabled=ext3_missing)

    submitted = st.form_submit_button("Оценить")

if submitted:
    full = num_medians.to_dict()
    full.update(cat_modes.to_dict())

    client_full = pd.DataFrame(index=[0], columns=columns)
    for k, v in full.items():
        if k in client_full.columns:
            client_full.at[0, k] = v

    client_full.at[0, "AMT_INCOME_TOTAL"] = amt_income
    client_full.at[0, "AMT_CREDIT"] = amt_credit
    client_full.at[0, "AMT_ANNUITY"] = amt_annuity
    client_full.at[0, "AMT_GOODS_PRICE"] = amt_goods

    client_full.at[0, "DAYS_BIRTH"] = -(date.today() - birth_date).days
    if no_work:
        client_full.at[0, "DAYS_EMPLOYED"] = NO_WORK_VALUE
    else:
        client_full.at[0, "DAYS_EMPLOYED"] = -(date.today() - employment_date).days

    client_full.at[0, "EXT_SOURCE_1"] = float("nan") if ext1_missing else ext1
    client_full.at[0, "EXT_SOURCE_2"] = float("nan") if ext2_missing else ext2
    client_full.at[0, "EXT_SOURCE_3"] = float("nan") if ext3_missing else ext3

    for col in client_full.columns:
        try:
            client_full[col] = pd.to_numeric(client_full[col])
        except (ValueError, TypeError):
            pass

    try:
        X_full = pipe.transform(client_full)
        proba = model.predict_proba(X_full)[0, 1]
        shap_values = explainer(X_full, check_additivity=False)
        st.session_state["proba"] = float(proba)
        st.session_state["shap_values"] = shap_values
        st.session_state["X_columns"] = X_full.columns.tolist()
        st.session_state["client_full"] = client_full
    except Exception as e:
        st.error(f"Ошибка: {e}")

if "proba" in st.session_state:
    proba = st.session_state["proba"]
    threshold_pct = st.slider("Порог отклонения заявки (%)", 0, 100, 15, 1)
    threshold = threshold_pct / 100

    st.metric("Вероятность дефолта", f"{proba:.2%}")
    diff_pp = (proba - threshold) * 100
    if proba > threshold:
        st.write(
            f"Вероятность **{proba:.2%}** выше порога **{threshold:.2%}** "
            f"на **{diff_pp:.2f} п.п.**  Заявку нужно отклонить."
        )
    else:
        st.write(
            f"Вероятность **{proba:.2%}** ниже порога **{threshold:.2%}** "
            f"на **{abs(diff_pp):.2f} п.п.**  Заявку можно одобрить."
        )

    shap_values = st.session_state["shap_values"]
    x_columns = st.session_state["X_columns"]
    client_full = st.session_state["client_full"]

    real_cols = [c for c in REAL_FEATURES if c in x_columns]
    idx = [x_columns.index(c) for c in real_cols]

    sv = shap_values[0]
    values_logit = sv.values[idx]
    base_logit = float(sv.base_values)

    LABELS = {
        "AMT_INCOME_TOTAL": "Доход",
        "AMT_CREDIT": "Сумма кредита",
        "AMT_ANNUITY": "Регулярный платёж",
        "CREDIT_GOODS_DIFF": "Разница кредит - товар",
        "DAYS_BIRTH": "Возраст",
        "DAYS_EMPLOYED": "Стаж",
        "EXT_SOURCE_1": "Внешний рейтинг 1",
        "EXT_SOURCE_2": "Внешний рейтинг 2",
        "EXT_SOURCE_3": "Внешний рейтинг 3",
    }

    def sigmoid(z):
        return 1.0 / (1.0 + math.exp(-z))

    def human_value(col, raw):
        if col == "DAYS_BIRTH":
            return f"{int(-raw / 365.25)} лет"
        if col == "DAYS_EMPLOYED":
            if raw >= 300000:
                return "не работает"
            return f"{int(-raw / 365.25)} лет"
        if col == "CREDIT_GOODS_DIFF":
            return f"{raw:+,.0f} ₽"
        if col in ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"):
            return f"{raw:,.0f} ₽"
        if col.startswith("EXT_SOURCE"):
            return f"{raw:.2f}"
        return f"{raw:.2f}"

    base_p = sigmoid(base_logit)
    contrib_pp = []
    for v in values_logit:
        p_with = sigmoid(base_logit + v)
        contrib_pp.append((p_with - base_p) * 100)
    contrib_pp = [float(c) for c in contrib_pp]

    raw_values = {}
    for col in real_cols:
        if col == "CREDIT_GOODS_DIFF":
            raw_values[col] = client_full.at[0, "AMT_CREDIT"] - client_full.at[0, "AMT_GOODS_PRICE"]
        else:
            raw_values[col] = client_full.at[0, col]

    order = sorted(range(len(real_cols)), key=lambda i: contrib_pp[i])
    labels_sorted = [f"{LABELS.get(real_cols[i], real_cols[i])}: {human_value(real_cols[i], raw_values[real_cols[i]])}" for i in order]
    contrib_sorted = [contrib_pp[i] for i in order]
    colors = ["#d62728" if c > 0 else "#1f77b4" for c in contrib_sorted]

    max_abs = max(abs(c) for c in contrib_sorted) if contrib_sorted else 1.0
    pad = max_abs * 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(labels_sorted)), contrib_sorted, color=colors)
    ax.set_yticks(range(len(labels_sorted)))
    ax.set_yticklabels(labels_sorted)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlim(
        min(min(contrib_sorted), 0) - pad,
        max(max(contrib_sorted), 0) + pad,
    )
    ax.set_xlabel("Вклад в вероятность дефолта, п.п.")
    ax.set_title(f"Вероятность дефолта: {proba:.2%}  (базовая: {base_p:.2%})")
    for i, c in enumerate(contrib_sorted):
        offset = pad * 0.05 if c >= 0 else -pad * 0.05
        ha = "left" if c >= 0 else "right"
        ax.text(c + offset, i, f"{c:+.2f}", va="center", ha=ha, fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    up = [(real_cols[i], contrib_pp[i]) for i in range(len(real_cols)) if contrib_pp[i] > 0]
    down = [(real_cols[i], contrib_pp[i]) for i in range(len(real_cols)) if contrib_pp[i] < 0]
    up.sort(key=lambda x: -x[1])
    down.sort(key=lambda x: x[1])

    if up:
        st.write("**Повышают риск:** " + "; ".join(
            f"{LABELS.get(c, c)} ({v:+.2f} п.п.)" for c, v in up[:3]
        ) + ".")
    if down:
        st.write("**Снижают риск:** " + "; ".join(
            f"{LABELS.get(c, c)} ({v:+.2f} п.п.)" for c, v in down[:3]
        ) + ".")

    st.caption(
        "Вклад показан только по 9 признакам, которые заполнил оператор. "
        "Базовая вероятность - средний риск модели по обучающей выборке при типичных (медианных) данных."
    )