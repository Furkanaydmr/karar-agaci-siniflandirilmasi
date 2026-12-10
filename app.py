from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import numpy as np
import streamlit as st

from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from decision_tree_project import (
    DATA_PATH,
    VISUALS_DIR,
    RANDOM_STATE,
    build_preprocessor,
    generate_eda_visuals,
    load_and_prepare_raw_data,
    prepare_features,
    run_modeling_and_evaluation,
)


st.set_page_config(
    page_title="Karar Ağacı ile Banka Pazarlama Tahmini",
    page_icon="📊",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_project_data():
    df, data_info = load_and_prepare_raw_data(DATA_PATH)
    return df, data_info


@st.cache_data(show_spinner=False)
def load_or_create_summary():
    summary_path = VISUALS_DIR / "metrics_summary.json"
    if summary_path.exists():
        try:
            return json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    df, data_info = load_project_data()
    generate_eda_visuals(df, VISUALS_DIR)
    modeling = run_modeling_and_evaluation(df, VISUALS_DIR)
    full_summary = {"data": data_info, "modeling": modeling}
    summary_path.write_text(
        json.dumps(full_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return full_summary


@st.cache_resource(show_spinner=False)
def train_prediction_model():
    df, _ = load_project_data()
    X, y = prepare_features(df)
    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pipe = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        (
            "classifier",
            DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        ),
    ])
    param_grid = {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [3, 4, 5, 6, 7, 8],
        "classifier__min_samples_split": [10, 25, 50],
        "classifier__min_samples_leaf": [10, 25, 50],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1", n_jobs=-1)
    search.fit(X_train, y_train)
    return search.best_estimator_, X


st.title("Karar Ağacı ile Banka Pazarlama Tahmini")
st.caption("UCI Bank Marketing veri seti • Decision Tree Classification")

with st.spinner("Veri ve model sonucu hazırlanıyor..."):
    df, data_info = load_project_data()
    summary = load_or_create_summary()

page = st.sidebar.radio(
    "Sayfa",
    ["Genel Bakış", "EDA", "Model Sonuçları", "Canlı Tahmin"],
)

if page == "Genel Bakış":
    st.subheader("Proje Özeti")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Toplam Müşteri", f"{data_info['clean_rows']:,}")
    col2.metric("Ham Satır", f"{data_info['raw_rows']:,}")
    col3.metric("Kaldırılan Tekrar", f"{data_info['duplicates_removed']:,}")
    col4.metric("Pozitif Oran", f"%{data_info['target_yes_rate'] * 100:.2f}")

    st.markdown("### Proje Amacı")
    st.write(
        "Bu proje, banka müşteri özelliklerinden müşterinin vadeli mevduat "
        "aboneliği satın alıp almayacağını Karar Ağacı algoritmasıyla tahmin eder."
    )

    st.markdown("### Veri Seti Bilgileri")
    data_columns = {
        "Kaynak": "UCI Machine Learning Repository - Bank Marketing",
        "Dosya": "bank-additional-full.csv",
        "Temiz Satır": f"{data_info['clean_rows']:,}",
        "Hedef Değişken": "y — 0: Hayır, 1: Evet",
    }
    st.table(pd.DataFrame(data_columns.items(), columns=["Özellik", "Değer"]))

    st.markdown("### Uygulanan Yöntemler")
    st.markdown(
        "- Eksik `'unknown'` değerlerinin `NaN` olarak işlenmesi\n"
        "- Tekrar eden satırların temizlenmesi\n"
        "- `duration` değişkeninin hedef sızıntısını önlemek için çıkarılması\n"
        "- Sayısal Scaling, kategorik Encoding ve Imputation için Pipeline\n"
        "- Stratified Train/Test ayrımı ve 5 katlı çapraz doğrulama\n"
        "- Baseline, Tuned ve Balanced + Tuned model karşılaştırması"
    )

elif page == "EDA":
    st.subheader("Keşifçi Veri Analizi")

    eda_images = [
        ("01_target_and_missing.png", "Hedef Dağılımı ve Eksik Veriler"),
        ("02_correlation_heatmap.png", "Korelasyon Isı Haritası"),
        ("03_numeric_distributions.png", "Sayısal Değişken Dağılımları"),
        ("04_categorical_conversion_rates.png", "Kategorik Değişken Dönüşüm Oranları"),
    ]

    for filename, title in eda_images:
        image_path = VISUALS_DIR / filename
        if image_path.exists():
            st.markdown(f"### {title}")
            st.image(str(image_path), use_container_width=True)

elif page == "Model Sonuçları":
    st.subheader("Model Karşılaştırması")

    model_rows = summary["modeling"]["models"]
    comparison = pd.DataFrame(model_rows)
    display_columns = [
        "model",
        "train_accuracy",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_roc_auc",
        "test_pr_auc",
        "tree_depth",
        "n_leaves",
    ]
    comparison = comparison[[c for c in display_columns if c in comparison.columns]]

    comparison.columns = [
        "Model",
        "Eğitim Accuracy",
        "Test Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC",
        "PR-AUC",
        "Derinlik",
        "Yaprak",
    ]
    metric_columns = [c for c in comparison.columns if c not in {"Model", "Derinlik", "Yaprak"}]
    st.dataframe(comparison.style.format({c: "{:.4f}" for c in metric_columns}), use_container_width=True)

    split = summary["modeling"]["split"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Eğitim Satırı", f"{split['train_rows']:,}")
    m2.metric("Test Satırı", f"{split['test_rows']:,}")
    m3.metric("Kodlanmış Özellik", f"{split['feature_count_encoded']:,}")

    cm = summary["modeling"]["confusion_matrix_balanced"]
    st.markdown("### Balanced + Tuned Confusion Matrix")
    cm_table = pd.DataFrame(
        [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
        index=["Gerçek Hayır", "Gerçek Evet"],
        columns=["Tahmin Hayır", "Tahmin Evet"],
    )
    st.table(cm_table)

    st.markdown("### Model Grafikleri")
    model_images = [
        ("05_depth_overfitting_curve.png", "Derinlik / Overfitting Analizi"),
        ("06_confusion_matrix_and_roc.png", "Confusion Matrix ve ROC"),
        ("07_feature_importance.png", "Özellik Önemi"),
        ("08_decision_tree_structure.png", "Karar Ağacı Yapısı"),
    ]
    for filename, title in model_images:
        image_path = VISUALS_DIR / filename
        if image_path.exists():
            st.markdown(f"#### {title}")
            st.image(str(image_path), use_container_width=True)

else:
    st.subheader("Müşteri Bilgilerine Göre Tahmin")

    with st.spinner("Tahmin modeli hazırlanıyor..."):
        model, X_template = train_prediction_model()

    st.caption("Bilgileri doldurun; model müşterinin kampanyaya katılma olasılığını tahmin eder.")

    with st.form("prediction_form"):
        user_values = {}

        numeric_columns = X_template.select_dtypes(include=[np.number]).columns.tolist()
        categorical_columns = [c for c in X_template.columns if c not in numeric_columns]

        st.markdown("#### Sayısal Bilgiler")
        numeric_cols = st.columns(3)
        for index, column in enumerate(numeric_columns):
            values = X_template[column].dropna()
            minimum = float(values.min())
            maximum = float(values.max())
            default = float(values.median())
            with numeric_cols[index % 3]:
                user_values[column] = st.number_input(
                    column,
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                )

        st.markdown("#### Kategorik Bilgiler")
        categorical_cols = st.columns(3)
        for index, column in enumerate(categorical_columns):
            options = sorted([str(value) for value in X_template[column].dropna().unique()])
            default = str(X_template[column].mode(dropna=True).iloc[0])
            with categorical_cols[index % 3]:
                user_values[column] = st.selectbox(column, options, index=options.index(default) if default in options else 0)

        submitted = st.form_submit_button("Tahmini Hesapla", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([user_values])
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0, 1])

        st.markdown("### Tahmin Sonucu")
        if prediction == 1:
            st.success(f"Model tahmini: Vadeli mevduata ABONE OLMA olasılığı %{probability * 100:.2f}")
        else:
            st.warning(f"Model tahmini: Vadeli mevduata ABONE OLMAMA olasılığı %{(1 - probability) * 100:.2f}")

        st.progress(min(max(probability, 0.0), 1.0), text=f"Abone olma olasılığı: %{probability * 100:.2f}")
