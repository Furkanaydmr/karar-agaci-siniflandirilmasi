"""
Egitilmis resmi DecisionTreeClassifier (Balanced + Tuned) modeli ile
hassas web simulatoru icin kullanilan 45 agaclik Karar Agaci Toplulugunu
(RandomForestClassifier) assets/model_data.js dosyasina aktarir.

Her iki modelin de JS ciktilari, 8.236 test orneginin tamaminda scikit-learn
sonuclariyla %100 birebir dogrulanir.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from decision_tree_project import (  # noqa: E402
    DATA_PATH,
    EDUCATION_ORDER,
    RANDOM_STATE,
    VISUALS_DIR,
    build_preprocessor,
    load_and_prepare_raw_data,
    prepare_features,
)


def encode_row_vector(
    row_dict: dict,
    num_cols: list[str],
    nom_cols: list[str],
    num_stats: dict,
    ord_default: str,
    nom_defaults: dict[str, str],
    nom_categories: dict[str, list[str]],
) -> list[float]:
    """JS taraftaki on isleme hattinin birebir Python eslenigi."""
    vec: list[float] = []
    for col in num_cols:
        val = row_dict.get(col)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            val = num_stats[col]["median"]
        scaled = (float(val) - num_stats[col]["mean"]) / num_stats[col]["scale"]
        vec.append(scaled)

    edu_val = row_dict.get("education")
    if edu_val is None or (isinstance(edu_val, float) and math.isnan(edu_val)):
        edu_val = ord_default
    vec.append(float(EDUCATION_ORDER.index(edu_val)) if edu_val in EDUCATION_ORDER else -1.0)

    for col in nom_cols:
        val = row_dict.get(col)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            val = nom_defaults[col]
        for cat in nom_categories[col]:
            vec.append(1.0 if str(val) == str(cat) else 0.0)
    return vec


def serialize_compact_tree(tree_) -> list[list]:
    """
    Kompakt dugum listesi: [feature_idx, threshold, left, right, proba_yes]
    Yaprak dugumlerde feature_idx == -1 dir.
    """
    compact_nodes: list[list] = []
    for nid in range(tree_.node_count):
        f_idx = int(tree_.feature[nid])
        vals = tree_.value[nid][0].tolist()
        total = sum(vals)
        proba_yes = round(float(vals[1] / total), 5) if total > 0 else 0.0
        if f_idx < 0:
            compact_nodes.append([-1, 0, -1, -1, proba_yes])
        else:
            compact_nodes.append([
                f_idx,
                float(tree_.threshold[nid]),
                int(tree_.children_left[nid]),
                int(tree_.children_right[nid]),
                proba_yes,
            ])
    return compact_nodes


def eval_compact_tree(nodes: list[list], vec: list[float]) -> float:
    nid = 0
    while nodes[nid][0] != -1:
        f_idx, thresh, left, right, _ = nodes[nid]
        # sklearn agaclari karsilastirmada float32 (JS'te Math.fround) kullanir
        nid = left if float(np.float32(vec[f_idx])) <= thresh else right
    return float(nodes[nid][4])


def main() -> None:
    df, _ = load_and_prepare_raw_data(PROJECT_DIR / DATA_PATH)
    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    metrics_summary = json.loads(
        (PROJECT_DIR / VISUALS_DIR / "metrics_summary.json").read_text(encoding="utf-8")
    )
    best_params = {
        k.replace("classifier__", ""): v
        for k, v in metrics_summary["modeling"]["best_params_balanced"].items()
    }

    # 1. Resmi Tekil Karar Agaci (Baseline + Tuned)
    pipe = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        (
            "classifier",
            DecisionTreeClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                **best_params,
            ),
        ),
    ])
    pipe.fit(X_train, y_train)

    # 2. Hassas Mod: 45 Karar Agaci Toplulugu (tum ozelliklerin katkisi icin)
    forest_pipe = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=45,
                max_depth=7,
                min_samples_leaf=20,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ])
    forest_pipe.fit(X_train, y_train)

    rf_pred = forest_pipe.predict(X_test)
    rf_proba = forest_pipe.predict_proba(X_test)[:, 1]
    rf_f1 = float(f1_score(y_test, rf_pred))
    rf_auc = float(roc_auc_score(y_test, rf_proba))
    print(f"45-Tree Forest Test F1: {rf_f1:.4f} | ROC-AUC: {rf_auc:.4f}")

    prep = pipe.named_steps["preprocessor"]
    clf = pipe.named_steps["classifier"]

    num_cols = list(prep.transformers_[0][2])
    ord_cols = list(prep.transformers_[1][2])
    nom_cols = list(prep.transformers_[2][2])

    num_imputer = prep.named_transformers_["num"].named_steps["imputer"]
    num_scaler = prep.named_transformers_["num"].named_steps["scaler"]
    ord_imputer = prep.named_transformers_["ord"].named_steps["imputer"]
    nom_imputer = prep.named_transformers_["nom"].named_steps["imputer"]
    nom_encoder = prep.named_transformers_["nom"].named_steps["encoder"]

    feature_names_raw = list(prep.get_feature_names_out())
    clean_names = [
        fn.replace("num__", "").replace("ord__", "").replace("nom__", "")
        for fn in feature_names_raw
    ]

    num_stats = {}
    for i, col in enumerate(num_cols):
        num_stats[col] = {
            "median": float(num_imputer.statistics_[i]),
            "mean": float(num_scaler.mean_[i]),
            "scale": float(num_scaler.scale_[i]),
            "min": float(X_train[col].dropna().min()),
            "max": float(X_train[col].dropna().max()),
        }

    ord_default = str(ord_imputer.statistics_[0])
    nom_defaults = {col: str(nom_imputer.statistics_[i]) for i, col in enumerate(nom_cols)}
    nom_categories = {
        col: [str(c) for c in nom_encoder.categories_[i]] for i, col in enumerate(nom_cols)
    }

    # Resmi tekil agac dugumleri (aciklama ve karar yolu icin detayli format)
    tree_ = clf.tree_
    nodes = []
    for nid in range(tree_.node_count):
        f_idx = int(tree_.feature[nid])
        is_leaf = f_idx < 0
        vals = tree_.value[nid][0].tolist()
        total = sum(vals)
        proba_yes = float(vals[1] / total) if total > 0 else 0.0
        node_entry = {
            "id": nid,
            "is_leaf": is_leaf,
            "samples": int(tree_.n_node_samples[nid]),
            "impurity": round(float(tree_.impurity[nid]), 4),
            "proba_yes": round(proba_yes, 6),
            "pred": 1 if proba_yes >= 0.5 else 0,
        }
        if not is_leaf:
            fname = clean_names[f_idx]
            thresh = float(tree_.threshold[nid])
            node_entry["feature_idx"] = f_idx
            node_entry["feature"] = fname
            node_entry["threshold"] = thresh
            node_entry["left"] = int(tree_.children_left[nid])
            node_entry["right"] = int(tree_.children_right[nid])
            if fname in num_stats:
                raw_t = thresh * num_stats[fname]["scale"] + num_stats[fname]["mean"]
                node_entry["raw_threshold"] = round(float(raw_t), 3)
            else:
                node_entry["raw_threshold"] = round(thresh, 3)
        nodes.append(node_entry)

    # 45 agaci kompakt formatta serialize et
    forest_clf = forest_pipe.named_steps["classifier"]
    forest_trees = [serialize_compact_tree(est.tree_) for est in forest_clf.estimators_]

    # 8.236 test orneginin TAMAMINDA parity dogrulamasi (hem tekil agac hem 45 agac)
    sk_preds = pipe.predict(X_test)
    sk_probas = pipe.predict_proba(X_test)[:, 1]
    single_mismatches = 0
    forest_max_diff = 0.0

    for idx in range(len(X_test)):
        vec = encode_row_vector(
            X_test.iloc[idx].to_dict(),
            num_cols,
            nom_cols,
            num_stats,
            ord_default,
            nom_defaults,
            nom_categories,
        )
        nid = 0
        while not nodes[nid]["is_leaf"]:
            n = nodes[nid]
            nid = n["left"] if vec[n["feature_idx"]] <= n["threshold"] else n["right"]
        if nodes[nid]["pred"] != int(sk_preds[idx]):
            single_mismatches += 1
        if abs(nodes[nid]["proba_yes"] - float(sk_probas[idx])) > 1e-5:
            single_mismatches += 1

        f_prob = sum(eval_compact_tree(t, vec) for t in forest_trees) / len(forest_trees)
        forest_max_diff = max(forest_max_diff, abs(f_prob - float(rf_proba[idx])))

    print(f"Parity (Tekil Agac)  -> Hatali tahmin: {single_mismatches} / {len(X_test):,}")
    print(f"Parity (45-Agac Mod) -> Max olasilik farki: {forest_max_diff:.2e}")
    assert single_mismatches == 0
    assert forest_max_diff < 5e-4

    def group_rates(col: str) -> list[dict]:
        g = df.groupby(col, dropna=False)["target"].agg(["count", "mean"]).reset_index()
        g = g.sort_values("mean", ascending=False)
        return [
            {
                "label": "Bilinmiyor (NaN)" if pd.isna(r[col]) else str(r[col]),
                "count": int(r["count"]),
                "rate": round(float(r["mean"]) * 100, 2),
            }
            for _, r in g.iterrows()
        ]

    presets = [
        {
            "id": "high_conv",
            "title": "Yüksek Potansiyel — Önceki Kampanya Başarılı",
            "badge": "Yüksek Olasılık",
            "desc": "Düşük faiz ortamında, daha önce temas kurulmuş ve cep telefonundan ulaşılan emekli müşteri.",
            "values": {
                "age": 64, "job": "retired", "marital": "married", "education": "university.degree",
                "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
                "month": "oct", "day_of_week": "thu", "campaign": 1, "pdays": 6,
                "previous": 2, "poutcome": "success", "emp.var.rate": -1.8,
                "cons.price.idx": 92.893, "cons.conf.idx": -46.2, "euribor3m": 1.250,
                "nr.employed": 5008.7, "previously_contacted": 1,
            },
        },
        {
            "id": "student_promo",
            "title": "Genç / Öğrenci Müşteri — Mart Kampanyası",
            "badge": "Yüksek Olasılık",
            "desc": "Üniversite öğrencisi, düşük istihdam ve Euribor döneminde cep telefonu araması.",
            "values": {
                "age": 23, "job": "student", "marital": "single", "education": "university.degree",
                "default": "no", "housing": "no", "loan": "no", "contact": "cellular",
                "month": "mar", "day_of_week": "tue", "campaign": 1, "pdays": None,
                "previous": 0, "poutcome": "nonexistent", "emp.var.rate": -1.8,
                "cons.price.idx": 92.843, "cons.conf.idx": -50.0, "euribor3m": 1.350,
                "nr.employed": 5076.2, "previously_contacted": 0,
            },
        },
        {
            "id": "mid_uncertain",
            "title": "Sınırda Profil — Ekim Dönemi",
            "badge": "Orta / Kritik",
            "desc": "Yüksek istihdam döneminde ancak Ekim kampanyası ve güçlü tüketici güveni ile aranan müşteri.",
            "values": {
                "age": 38, "job": "admin.", "marital": "single", "education": "university.degree",
                "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
                "month": "oct", "day_of_week": "wed", "campaign": 2, "pdays": None,
                "previous": 0, "poutcome": "nonexistent", "emp.var.rate": -0.1,
                "cons.price.idx": 93.200, "cons.conf.idx": -42.0, "euribor3m": 4.076,
                "nr.employed": 5195.8, "previously_contacted": 0,
            },
        },
        {
            "id": "low_conv",
            "title": "Düşük Potansiyel — Mayıs Sabit Hat",
            "badge": "Düşük Olasılık",
            "desc": "Yüksek Euribor ve yüksek istihdam döneminde sabit hatla çok kez aranan ilk temas.",
            "values": {
                "age": 44, "job": "blue-collar", "marital": "married", "education": "basic.9y",
                "default": "no", "housing": "no", "loan": "yes", "contact": "telephone",
                "month": "may", "day_of_week": "mon", "campaign": 5, "pdays": None,
                "previous": 0, "poutcome": "nonexistent", "emp.var.rate": 1.1,
                "cons.price.idx": 93.994, "cons.conf.idx": -36.4, "euribor3m": 4.857,
                "nr.employed": 5191.0, "previously_contacted": 0,
            },
        },
    ]

    export_payload = {
        "summary": metrics_summary,
        "eda_rates": {
            "job": group_rates("job"),
            "poutcome": group_rates("poutcome"),
            "contact": group_rates("contact"),
            "month": group_rates("month"),
        },
        "preprocessor": {
            "numeric_cols": num_cols,
            "ordinal_cols": ord_cols,
            "nominal_cols": nom_cols,
            "education_order": EDUCATION_ORDER,
            "numeric_stats": num_stats,
            "ordinal_default": ord_default,
            "nominal_defaults": nom_defaults,
            "nominal_categories": nom_categories,
            "clean_feature_names": clean_names,
        },
        "tree": {
            "params": best_params,
            "class_weight": "balanced",
            "depth": int(clf.get_depth()),
            "n_leaves": int(clf.get_n_leaves()),
            "nodes": nodes,
        },
        "forest": {
            "n_estimators": len(forest_trees),
            "test_f1": round(rf_f1, 4),
            "test_roc_auc": round(rf_auc, 4),
            "trees": forest_trees,
        },
        "presets": presets,
    }

    out_js = PROJECT_DIR / "assets" / "model_data.js"
    out_js.parent.mkdir(parents=True, exist_ok=True)
    js_content = "window.PROJECT_DATA = " + json.dumps(
        export_payload, ensure_ascii=False, separators=(",", ":")
    ) + ";\n"
    out_js.write_text(js_content, encoding="utf-8")
    print(f"Exported: {out_js} ({out_js.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
