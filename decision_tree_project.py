"""
Banka Pazarlama Kampanyasi Basari Tahmini — Karar Agaci Siniflandirma
=====================================================================
Veri Seti : UCI Machine Learning Repository - Bank Marketing (bank-additional-full.csv)
Algoritma : Decision Tree Classification (scikit-learn)

Bu script; veri yukleme, kesifci veri analizi (EDA), veri sizintisini (Data Leakage)
onleyen Pipeline tabanli on isleme, temel (Baseline) vs budanmis (Tuned) vs sinif
dengeli (Balanced Tuned) karar agaci egitimi, kapsamli degerlendirme metrikleri ve
gorsellestirme ciktilarini uretir.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree


# ---------------------------------------------------------------------------
# Sabitler ve Gorsel Ayarlar
# ---------------------------------------------------------------------------
DATA_PATH = Path("data/bank-additional-full.csv")
VISUALS_DIR = Path("visuals")
RANDOM_STATE = 42

EDUCATION_ORDER = [
    "illiterate",
    "basic.4y",
    "basic.6y",
    "basic.9y",
    "high.school",
    "professional.course",
    "university.degree",
]

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
})


# ---------------------------------------------------------------------------
# 1. Veri Yukleme ve Ilk Temizlik
# ---------------------------------------------------------------------------
def load_and_prepare_raw_data(data_path: Path = DATA_PATH) -> tuple[pd.DataFrame, dict]:
    """Ham CSV dosyasini 'unknown' degerlerini NaN yaparak okur ve temel ozet cikarir."""
    df_raw = pd.read_csv(data_path, sep=";", na_values="unknown")
    raw_shape = df_raw.shape
    duplicate_count = int(df_raw.duplicated().sum())

    # Tam tekrar eden satirlari temizle (veri sizintisini ve yanliligi onlemek icin)
    df = df_raw.drop_duplicates().reset_index(drop=True)

    # Hedef degiskeni ikili sayisal formata cevir: no -> 0, yes -> 1
    df["target"] = (df["y"] == "yes").astype(int)

    # Eksik veri ozeti (pdays donusumu oncesi)
    missing_counts = df.drop(columns=["y", "target"]).isna().sum()
    missing_summary = (
        missing_counts[missing_counts > 0]
        .sort_values(ascending=False)
        .to_dict()
    )

    info_summary = {
        "raw_rows": int(raw_shape[0]),
        "raw_cols": int(raw_shape[1]),
        "duplicates_removed": duplicate_count,
        "clean_rows": int(df.shape[0]),
        "target_no": int((df["target"] == 0).sum()),
        "target_yes": int((df["target"] == 1).sum()),
        "target_yes_rate": float(df["target"].mean()),
        "missing_before_pdays": {k: int(v) for k, v in missing_summary.items()},
    }

    print("=" * 70)
    print("1. VERI SETI OZETI")
    print("=" * 70)
    print(f"Ham boyut               : {raw_shape[0]:,} satir x {raw_shape[1]} sutun")
    print(f"Temizlenen tekrar satir : {duplicate_count}")
    print(f"Temiz boyut             : {df.shape[0]:,} satir x {df.shape[1]} sutun")
    print("\nVeri tipleri:")
    print(df.dtypes)
    print("\nEksik veri sayilari ('unknown' -> NaN):")
    for col, cnt in missing_summary.items():
        print(f"  - {col:<12}: {cnt:>5,} (%{cnt / len(df) * 100:.2f})")
    print(
        f"\nHedef dagilimi: 0 (Hayir) = {info_summary['target_no']:,} "
        f"(%{(1 - info_summary['target_yes_rate']) * 100:.2f}) | "
        f"1 (Evet) = {info_summary['target_yes']:,} "
        f"(%{info_summary['target_yes_rate'] * 100:.2f})"
    )

    return df, info_summary


# ---------------------------------------------------------------------------
# 2. Kesifci Veri Analizi (EDA) Gorselleri
# ---------------------------------------------------------------------------
def generate_eda_visuals(df: pd.DataFrame, visuals_dir: Path = VISUALS_DIR) -> None:
    """Kriter 2 kapsaminda 4 kapsamli EDA grafigi olusturur."""
    visuals_dir.mkdir(parents=True, exist_ok=True)

    # --- Grafik 1: Hedef Degisken Dagilimi ve Eksik Veri Oranlari ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    target_counts = df["target"].value_counts().sort_index()
    bars = axes[0].bar(
        ["Hayir (0)", "Evet (1)"],
        target_counts.values,
        color=["#4C72B0", "#DD8452"],
        edgecolor="black",
        linewidth=0.7,
    )
    for bar, count in zip(bars, target_counts.values):
        pct = count / len(df) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 500,
            f"{count:,}\n(%{pct:.1f})",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    axes[0].set_title("Hedef Degisken (Vadeli Mevduat Aboneligi) Dagilimi")
    axes[0].set_ylabel("Musteri Sayisi")
    axes[0].set_ylim(0, target_counts.max() * 1.18)

    missing_pct = (
        df.drop(columns=["y", "target"]).isna().mean().mul(100)
    )
    missing_pct = missing_pct[missing_pct > 0].sort_values(ascending=True)
    bars_m = axes[1].barh(
        missing_pct.index,
        missing_pct.values,
        color="#C44E52",
        edgecolor="black",
        linewidth=0.6,
    )
    for bar, pct in zip(bars_m, missing_pct.values):
        axes[1].text(
            bar.get_width() + 0.4,
            bar.get_y() + bar.get_height() / 2,
            f"%{pct:.2f}",
            va="center",
            fontsize=10,
            fontweight="bold",
        )
    axes[1].set_title("Eksik Veri ('unknown' -> NaN) Oranlari")
    axes[1].set_xlabel("Eksik Veri Yuzdesi (%)")
    axes[1].set_xlim(0, missing_pct.max() * 1.25)

    plt.tight_layout()
    plt.savefig(visuals_dir / "01_target_and_missing.png")
    plt.close()

    # --- Grafik 2: Sayisal Degiskenler Korelasyon Isi Haritasi ---
    num_df = df.drop(columns=["duration"]).select_dtypes(include=[np.number])
    corr = num_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
    )
    plt.title("Sayisal Degiskenler Korelasyon Isi Haritasi (duration haric)")
    plt.tight_layout()
    plt.savefig(visuals_dir / "02_correlation_heatmap.png")
    plt.close()

    # --- Grafik 3: Temel Sayisal Degiskenlerin Hedefe Gore Dagilimi ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    sns.histplot(
        data=df,
        x="age",
        hue="target",
        bins=30,
        stat="density",
        common_norm=False,
        kde=True,
        palette={0: "#4C72B0", 1: "#DD8452"},
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Yas Dagilimi (Hedef Sinifa Gore)")
    axes[0, 0].set_xlabel("Yas")
    axes[0, 0].legend(title="Abonelik", labels=["Evet (1)", "Hayir (0)"])

    sns.histplot(
        data=df,
        x="euribor3m",
        hue="target",
        bins=25,
        stat="density",
        common_norm=False,
        palette={0: "#4C72B0", 1: "#DD8452"},
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Euribor 3 Aylik Faiz Orani Dagilimi")
    axes[0, 1].set_xlabel("Euribor 3M Orani")
    axes[0, 1].legend(title="Abonelik", labels=["Evet (1)", "Hayir (0)"])

    sns.boxplot(
        data=df[df["campaign"] <= 15],
        x="target",
        y="campaign",
        hue="target",
        palette={0: "#4C72B0", 1: "#DD8452"},
        legend=False,
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Kampanya Arama Sayisi (<=15) vs Abonelik")
    axes[1, 0].set_xticks([0, 1])
    axes[1, 0].set_xticklabels(["Hayir (0)", "Evet (1)"])
    axes[1, 0].set_xlabel("Abonelik Durumu")
    axes[1, 0].set_ylabel("Arama Sayisi (campaign)")

    sns.boxplot(
        data=df,
        x="target",
        y="nr.employed",
        hue="target",
        palette={0: "#4C72B0", 1: "#DD8452"},
        legend=False,
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Istihdam Gostergesi (nr.employed) vs Abonelik")
    axes[1, 1].set_xticks([0, 1])
    axes[1, 1].set_xticklabels(["Hayir (0)", "Evet (1)"])
    axes[1, 1].set_xlabel("Abonelik Durumu")
    axes[1, 1].set_ylabel("Calisan Sayisi Endeksi (nr.employed)")

    plt.tight_layout()
    plt.savefig(visuals_dir / "03_numeric_distributions.png")
    plt.close()

    # --- Grafik 4: Kategorik Degiskenlere Gore Abonelik (Donusum) Oranlari ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    cat_panels = [
        ("job", "Meslege Gore Abonelik Orani (%)", "#2A9D8F"),
        ("poutcome", "Onceki Kampanya Sonucuna Gore Abonelik Orani (%)", "#E76F51"),
        ("contact", "Iletisim Kanalina Gore Abonelik Orani (%)", "#457B9D"),
        ("month", "Aya Gore Abonelik Orani (%)", "#E9C46A"),
    ]

    for ax, (col, title, color) in zip(axes.flat, cat_panels):
        rates = (
            df.groupby(col, dropna=False)["target"]
            .mean()
            .mul(100)
            .sort_values(ascending=True)
        )
        labels = [str(idx) if pd.notna(idx) else "Eksik (NaN)" for idx in rates.index]
        bars = ax.barh(labels, rates.values, color=color, edgecolor="black", linewidth=0.5)
        for bar, val in zip(bars, rates.values):
            ax.text(
                bar.get_width() + 0.6,
                bar.get_y() + bar.get_height() / 2,
                f"%{val:.1f}",
                va="center",
                fontsize=9,
            )
        ax.set_title(title)
        ax.set_xlabel("Abonelik Orani (%)")
        ax.set_xlim(0, rates.max() * 1.22)

    plt.tight_layout()
    plt.savefig(visuals_dir / "04_categorical_conversion_rates.png")
    plt.close()


# ---------------------------------------------------------------------------
# 3. Ozellik Hazirlama, Pipeline ve Modelleme
# ---------------------------------------------------------------------------
def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Hedef sizintisini (Target Leakage) onlemek icin 'duration' sutununu cikarir.
    Ayrica pdays == 999 ozel kodunu anlamli ozellik + gercek sayisal NaN'a donusturur.
    """
    work_df = df.copy()

    # Target Leakage onleme: 'duration' arama tamamlanmadan bilinemez (UCI resmi uyarisi)
    work_df = work_df.drop(columns=["duration", "y"])

    # Ozellik muhendisligi: pdays == 999 'daha once aranmadi' anlamina gelir
    work_df["previously_contacted"] = (work_df["pdays"] != 999).astype(int)
    work_df["pdays"] = work_df["pdays"].replace(999, np.nan)

    X = work_df.drop(columns=["target"])
    y = work_df["target"]
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """
    Data Leakage'i onlemek icin tum on isleme adimlarini (Imputer, OrdinalEncoder,
    OneHotEncoder, StandardScaler) ColumnTransformer icinde toplar.
    """
    ordinal_cols = ["education"]
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    nominal_cols = [
        c for c in X.columns if c not in numeric_cols and c not in ordinal_cols
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    ordinal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OrdinalEncoder(
                categories=[EDUCATION_ORDER],
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
        ),
    ])

    nominal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("ord", ordinal_pipeline, ordinal_cols),
        ("nom", nominal_pipeline, nominal_cols),
    ])


def evaluate_model(
    name: str,
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """Egitim ve test metriklerini hesaplar."""
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    y_test_proba = model.predict_proba(X_test)[:, 1]

    return {
        "model": name,
        "train_accuracy": float(accuracy_score(y_train, y_train_pred)),
        "test_accuracy": float(accuracy_score(y_test, y_test_pred)),
        "train_f1": float(f1_score(y_train, y_train_pred)),
        "test_precision": float(precision_score(y_test, y_test_pred, zero_division=0)),
        "test_recall": float(recall_score(y_test, y_test_pred, zero_division=0)),
        "test_f1": float(f1_score(y_test, y_test_pred, zero_division=0)),
        "test_f1_weighted": float(
            f1_score(y_test, y_test_pred, average="weighted", zero_division=0)
        ),
        "test_roc_auc": float(roc_auc_score(y_test, y_test_proba)),
        "test_pr_auc": float(average_precision_score(y_test, y_test_proba)),
        "tree_depth": int(model.named_steps["classifier"].get_depth()),
        "n_leaves": int(model.named_steps["classifier"].get_n_leaves()),
        "y_pred": y_test_pred,
        "y_proba": y_test_proba,
    }


def run_modeling_and_evaluation(
    df: pd.DataFrame, visuals_dir: Path = VISUALS_DIR
) -> dict:
    """Train-test split, 3 model karsilastirmasi, derinlik analizi ve grafikleri uretir."""
    visuals_dir.mkdir(parents=True, exist_ok=True)
    X, y = prepare_features(df)

    # Stratified Train-Test Split (On islemeden ONCE -> Data Leakage onlenir)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # --- Model 1: Varsayilan (Baseline) Karar Agaci ---
    baseline_pipe = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("classifier", DecisionTreeClassifier(random_state=RANDOM_STATE)),
    ])
    baseline_pipe.fit(X_train, y_train)
    res_baseline = evaluate_model(
        "1. Baseline (Varsayilan)", baseline_pipe, X_train, y_train, X_test, y_test
    )

    # --- Model 2: Budanmis (Tuned, Standart Agirlik) Karar Agaci ---
    tuned_pipe = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("classifier", DecisionTreeClassifier(random_state=RANDOM_STATE)),
    ])
    param_grid_std = {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [3, 4, 5, 6, 8, 10],
        "classifier__min_samples_split": [10, 25, 50],
        "classifier__min_samples_leaf": [5, 15, 30],
    }
    grid_std = GridSearchCV(
        tuned_pipe,
        param_grid_std,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    grid_std.fit(X_train, y_train)
    best_std = grid_std.best_estimator_
    res_tuned = evaluate_model(
        "2. Tuned (Budanmis)", best_std, X_train, y_train, X_test, y_test
    )

    # --- Model 3: Sinif Dengeli + Budanmis (Balanced Tuned) Karar Agaci ---
    balanced_pipe = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        (
            "classifier",
            DecisionTreeClassifier(
                class_weight="balanced", random_state=RANDOM_STATE
            ),
        ),
    ])
    param_grid_bal = {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [3, 4, 5, 6, 7, 8],
        "classifier__min_samples_split": [10, 25, 50],
        "classifier__min_samples_leaf": [10, 25, 50],
    }
    grid_bal = GridSearchCV(
        balanced_pipe,
        param_grid_bal,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    grid_bal.fit(X_train, y_train)
    best_bal = grid_bal.best_estimator_
    res_balanced = evaluate_model(
        "3. Balanced + Tuned (Secilen)", best_bal, X_train, y_train, X_test, y_test
    )

    # --- Scaling Etkisi Kontrolu (Akademik Kanit) ---
    # Karar agaclarinin olcekten bagimsiz oldugunu dogrulamak icin olceksiz kiyaslama
    best_params_clean = {
        k.replace("classifier__", ""): v for k, v in grid_bal.best_params_.items()
    }
    ordinal_cols = ["education"]
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    nominal_cols = [
        c for c in X_train.columns if c not in numeric_cols and c not in ordinal_cols
    ]
    unscaled_prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric_cols),
        (
            "ord",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OrdinalEncoder(
                        categories=[EDUCATION_ORDER],
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
            ]),
            ordinal_cols,
        ),
        (
            "nom",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            nominal_cols,
        ),
    ])
    unscaled_pipe = Pipeline([
        ("preprocessor", unscaled_prep),
        (
            "classifier",
            DecisionTreeClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                **best_params_clean,
            ),
        ),
    ])
    unscaled_pipe.fit(X_train, y_train)
    unscaled_f1 = float(f1_score(y_test, unscaled_pipe.predict(X_test)))

    # --- Grafik 5: Agac Derinligine Gore Overfitting (Dogrulama) Egrisi ---
    depths = list(range(1, 21))
    train_f1s, test_f1s, train_aucs, test_aucs = [], [], [], []

    # Hizli ve sizintisiz derinlik taramasi (yalnizca X_train uzerinde fit)
    prep_curve = build_preprocessor(X_train)
    X_tr_enc = prep_curve.fit_transform(X_train)
    X_te_enc = prep_curve.transform(X_test)

    for d in depths:
        clf = DecisionTreeClassifier(
            max_depth=d,
            class_weight="balanced",
            min_samples_leaf=best_params_clean["min_samples_leaf"],
            random_state=RANDOM_STATE,
        )
        clf.fit(X_tr_enc, y_train)
        train_f1s.append(f1_score(y_train, clf.predict(X_tr_enc)))
        test_f1s.append(f1_score(y_test, clf.predict(X_te_enc)))
        train_aucs.append(roc_auc_score(y_train, clf.predict_proba(X_tr_enc)[:, 1]))
        test_aucs.append(roc_auc_score(y_test, clf.predict_proba(X_te_enc)[:, 1]))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(depths, train_f1s, marker="o", label="Egitim F1", color="#4C72B0")
    axes[0].plot(depths, test_f1s, marker="s", label="Test F1", color="#DD8452")
    axes[0].axvline(
        best_params_clean["max_depth"],
        color="#C44E52",
        linestyle="--",
        label=f"Secilen max_depth={best_params_clean['max_depth']}",
    )
    axes[0].set_title("Agac Derinligine Gore F1 Skoru (Overfitting Analizi)")
    axes[0].set_xlabel("max_depth")
    axes[0].set_ylabel("F1-Score (Pozitif Sinif)")
    axes[0].legend()

    axes[1].plot(depths, train_aucs, marker="o", label="Egitim ROC-AUC", color="#4C72B0")
    axes[1].plot(depths, test_aucs, marker="s", label="Test ROC-AUC", color="#2A9D8F")
    axes[1].axvline(
        best_params_clean["max_depth"],
        color="#C44E52",
        linestyle="--",
        label=f"Secilen max_depth={best_params_clean['max_depth']}",
    )
    axes[1].set_title("Agac Derinligine Gore ROC-AUC Skoru")
    axes[1].set_xlabel("max_depth")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(visuals_dir / "05_depth_overfitting_curve.png")
    plt.close()

    # --- Grafik 6: Confusion Matrix ve Karsilastirmali ROC Egrisi ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    cm = confusion_matrix(y_test, res_balanced["y_pred"])
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Hayir (0)", "Evet (1)"]
    )
    disp.plot(cmap="Blues", values_format=",d", ax=axes[0], colorbar=False)
    axes[0].set_title("Confusion Matrix — Secilen Model (Balanced + Tuned)")
    axes[0].set_xlabel("Tahmin Edilen Sinif")
    axes[0].set_ylabel("Gercek Sinif")
    axes[0].grid(False)

    for res, color in [
        (res_baseline, "#999999"),
        (res_tuned, "#4C72B0"),
        (res_balanced, "#E76F51"),
    ]:
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        axes[1].plot(
            fpr,
            tpr,
            lw=2.2,
            color=color,
            label=f"{res['model']} (AUC = {res['test_roc_auc']:.3f})",
        )
    axes[1].plot([0, 1], [0, 1], "k--", lw=1.2, label="Rastgele Tahmin (AUC = 0.500)")
    axes[1].set_title("ROC Egrisi Karsilastirmasi (Test Seti)")
    axes[1].set_xlabel("False Positive Rate (Yanlis Pozitif Orani)")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    plt.savefig(visuals_dir / "06_confusion_matrix_and_roc.png")
    plt.close()

    # --- Grafik 7: En Onemli 15 Ozellik (Feature Importance) ---
    feature_names = best_bal.named_steps["preprocessor"].get_feature_names_out()
    clean_names = [
        fn.replace("num__", "").replace("ord__", "").replace("nom__", "")
        for fn in feature_names
    ]
    importances = best_bal.named_steps["classifier"].feature_importances_
    imp_df = (
        pd.DataFrame({"feature": clean_names, "importance": importances})
        .query("importance > 0")
        .sort_values("importance", ascending=False)
        .head(15)
    )

    plt.figure(figsize=(10, 6.5))
    imp_plot = imp_df.sort_values("importance", ascending=True)
    bars = plt.barh(
        imp_plot["feature"],
        imp_plot["importance"],
        color="#2A9D8F",
        edgecolor="black",
        linewidth=0.5,
    )
    for bar, val in zip(bars, imp_plot["importance"]):
        plt.text(
            bar.get_width() + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=9,
        )
    plt.title("Karar Agaci Ozellik Onemi (Feature Importance — Ilk 15)")
    plt.xlabel("Onem Skoru (Gini / Entropy Kazanci)")
    plt.xlim(0, imp_plot["importance"].max() * 1.18)
    plt.tight_layout()
    plt.savefig(visuals_dir / "07_feature_importance.png")
    plt.close()

    # --- Grafik 8: Karar Agaci Yapisi (Ilk 3 Seviye) ---
    plt.figure(figsize=(22, 11))
    plot_tree(
        best_bal.named_steps["classifier"],
        max_depth=3,
        feature_names=clean_names,
        class_names=["Hayir (0)", "Evet (1)"],
        filled=True,
        rounded=True,
        proportion=True,
        fontsize=9,
    )
    plt.title(
        f"Optimize Edilmis Karar Agaci Yapisi (Ilk 3 Seviye | Toplam Derinlik = {res_balanced['tree_depth']})",
        fontsize=15,
        pad=14,
    )
    plt.tight_layout()
    plt.savefig(visuals_dir / "08_decision_tree_structure.png")
    plt.close()

    # --- Sonuclari Yazdir ---
    comparison_df = pd.DataFrame([
        {
            "Model": r["model"],
            "Train Acc": r["train_accuracy"],
            "Test Acc": r["test_accuracy"],
            "Train F1": r["train_f1"],
            "Test Precision": r["test_precision"],
            "Test Recall": r["test_recall"],
            "Test F1": r["test_f1"],
            "ROC-AUC": r["test_roc_auc"],
            "Derinlik": r["tree_depth"],
            "Yaprak": r["n_leaves"],
        }
        for r in [res_baseline, res_tuned, res_balanced]
    ])

    print("\n" + "=" * 70)
    print("2. MODEL KARSILASTIRMA TABLOSU")
    print("=" * 70)
    print(comparison_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\nEn iyi Tuned parametreleri    :", grid_std.best_params_)
    print("En iyi Balanced parametreleri :", grid_bal.best_params_)
    print(f"5-Katli CV En Iyi F1 (Balanced): {grid_bal.best_score_:.4f}")
    print(
        f"Olcekleme Etkisi Kontrolu     : Olcekli Test F1 = {res_balanced['test_f1']:.4f} "
        f"| Olceksiz Test F1 = {unscaled_f1:.4f}"
    )

    print("\n" + "=" * 70)
    print("3. SECILEN MODEL SINIFLANDIRMA RAPORU (TEST SETI)")
    print("=" * 70)
    print(
        classification_report(
            y_test,
            res_balanced["y_pred"],
            target_names=["Hayir (0)", "Evet (1)"],
            digits=4,
        )
    )
    print("Confusion Matrix (TN, FP / FN, TP):")
    print(cm)

    def _strip_arrays(d: dict) -> dict:
        return {k: v for k, v in d.items() if k not in {"y_pred", "y_proba"}}

    summary = {
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "feature_count_raw": int(X_train.shape[1]),
            "feature_count_encoded": int(len(clean_names)),
        },
        "best_params_tuned": grid_std.best_params_,
        "best_cv_roc_auc_tuned": float(grid_std.best_score_),
        "best_params_balanced": grid_bal.best_params_,
        "best_cv_f1_balanced": float(grid_bal.best_score_),
        "unscaled_test_f1_check": unscaled_f1,
        "models": [
            _strip_arrays(res_baseline),
            _strip_arrays(res_tuned),
            _strip_arrays(res_balanced),
        ],
        "confusion_matrix_balanced": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
        "top_features": imp_df.head(10).to_dict(orient="records"),
    }
    return summary


def main() -> None:
    df, data_info = load_and_prepare_raw_data(DATA_PATH)
    generate_eda_visuals(df, VISUALS_DIR)
    model_summary = run_modeling_and_evaluation(df, VISUALS_DIR)

    full_summary = {"data": data_info, "modeling": model_summary}
    summary_path = VISUALS_DIR / "metrics_summary.json"
    summary_path.write_text(
        json.dumps(full_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nTum gorseller ve ozet kaydedildi: {VISUALS_DIR.resolve()}")


if __name__ == "__main__":
    main()
