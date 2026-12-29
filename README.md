# Banka Pazarlama Kampanyası Başarı Tahmini — Karar Ağacı Sınıflandırma (Decision Tree Classification)

> 🌐 **Canlı Web Sitesi & Karar Ağacı Simülatörü:** [https://Furkanaydmr.github.io/karar-agaci-siniflandirilmasi/](https://Furkanaydmr.github.io/karar-agaci-siniflandirilmasi/)

Bu proje, **UCI Machine Learning Repository** üzerinde yayınlanan gerçek dünya **Bank Marketing (`bank-additional-full.csv`)** veri setini kullanarak, bir bankanın telefonla doğrudan pazarlama kampanyasında müşterinin **vadeli mevduat hesabına abone olup olmayacağını (`yes` / `no`)** tahmin eden uçtan uca bir **Karar Ağacı Sınıflandırma (`DecisionTreeClassifier`)** uygulamasıdır.

> Bu proje Dicle Üniversitesi Ergani MYO 2026-2027 Güz Dönemi Makine Öğrenmesi dersi kapsamında gerçekleştirilmiştir.

## İçindekiler

- [Proje Amacı](#proje-amacı)
- [Veri Seti Bilgisi](#veri-seti-bilgisi)
- [Uygulanan Veri Bilimi Adımları](#uygulanan-veri-bilimi-adımları)
- [Model Değerlendirme ve Yorum](#model-değerlendirme-ve-yorum)
- [Proje Yapısı](#proje-yapısı)
- [Kurulum ve Çalıştırma](#kurulum-ve-çalıştırma)

---

## Proje Amacı

Bankacılık sektöründe doğrudan pazarlama kampanyaları yüksek çağrı merkezi ve zaman maliyeti doğurmaktadır. Bu çalışmanın amacı; müşteri demografik bilgileri, geçmiş kampanya etkileşimleri ve makroekonomik göstergeler kullanılarak vadeli mevduata abone olma olasılığı yüksek müşterileri önceden belirlemek, **aşırı öğrenmeyi (overfitting)** budama yöntemleriyle gidermek ve **veri sızıntısı (data leakage)** olmadan yorumlanabilir bir karar ağacı sınıflandırma modeli geliştirmektir.

---

## Veri Seti Bilgisi

- **Kaynak:** UCI Machine Learning Repository — [Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) *(Moro, Cortez & Rita, 2014)*
- **Dosya:** `data/bank-additional-full.csv`
- **Ham Boyut:** `41.188` satır × `21` sütun (`12` tam tekrar satır temizlendikten sonra **`41.176` benzersiz kayıt**)
- **Hedef Değişken (`y` → `target`):**
  - `0` (`no`): Vadeli mevduat abonesi **olmadı** — `36.537` kayıt (`%88,73`)
  - `1` (`yes`): Vadeli mevduat abonesi **oldu** — `4.639` kayıt (`%11,27`)
- **Eksik Veriler (`unknown` → `NaN`):** 6 kategorik sütunda (`default`: `%20,88`, `education`: `%4,20`, `housing`: `%2,40`, `loan`: `%2,40`, `job`: `%0,80`, `marital`: `%0,19`) gerçek eksik kayıtlar bulunmaktadır.

### Değişken Grupları

| Grup | Değişkenler |
|---|---|
| **Müşteri Bilgileri** | `age`, `job`, `marital`, `education`, `default`, `housing`, `loan` |
| **Güncel Kampanya** | `contact`, `month`, `day_of_week`, `campaign` *(not: `duration` hedef sızıntısı nedeniyle çıkarılmıştır)* |
| **Önceki Kampanya** | `pdays`, `previous`, `poutcome`, `previously_contacted` *(türetilen özellik)* |
| **Makroekonomik Göstergeler** | `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed` |

---

## Uygulanan Veri Bilimi Adımları

### 1. Ön İşleme ve Veri Sızıntısının (Data Leakage) Önlenmesi
- **Hedef Sızıntısı (Target Leakage) Önleme:** Görüşme bitmeden bilinemeyen `duration` sütunu, UCI veri seti uyarısı doğrultusunda gerçekçi ön-tahmin modeli kurmak için modelleme öncesinde çıkarılmıştır.
- **Özellik Mühendisliği:** `pdays == 999` özel kodu ("daha önce aranmadı") ayrıştırılarak `previously_contacted` (`0/1`) ikili özelliği türetilmiş ve `999` değerleri sayısal `NaN` olarak işaretlenmiştir.
- **Stratified Train-Test Split:** Veri seti ön işleme öncesinde `stratify=y` ile **`%80` eğitim (`32.940`) / `%20` test (`8.236`)** olarak bölünmüştür.
- **Pipeline Tabanlı Ön İşleme (`ColumnTransformer`):**
  - Sayısal sütunlar: `SimpleImputer(strategy="median")` + `StandardScaler`
  - Sıralı kategorik sütun (`education`): `SimpleImputer(strategy="most_frequent")` + `OrdinalEncoder`
  - Sırasız kategorik sütunlar: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`
  - Tüm ön işleme adımları yalnızca `X_train` üzerinde öğrenilmiş (`fit`), `X_test` üzerinde yalnızca dönüştürme (`transform`) uygulanmıştır.
- **Ölçeklendirme Doğrulaması:** Karar ağaçları eşik tabanlı olduğu için teorik olarak ölçekten bağımsızdır; pipeline standardizasyonu adına uygulanan `StandardScaler`'ın karar ağacı test F1 skorunu değiştirmediği (`0.5009` vs `0.5009`) kod içinde ayrıca doğrulanmıştır.

### 2. Keşifçi Veri Analizi (EDA) Öne Çıkan Bulgular

![Hedef Değişken ve Eksik Veri Oranları](visuals/01_target_and_missing.png)

![Korelasyon Isı Haritası](visuals/02_correlation_heatmap.png)

![Kategorik Değişkenlere Göre Abonelik Oranları](visuals/04_categorical_conversion_rates.png)

- Önceki kampanyası başarılı geçen müşterilerde (`poutcome = success`) abonelik oranı **`%65,1`**'dir.
- Öğrenciler (`%31,4`) ve emekliler (`%25,3`), genel ortalamanın (`%11,3`) 2–3 katı dönüşüm sağlamıştır.
- Cep telefonu (`cellular`, `%14,7`) üzerinden yapılan aramalar sabit hatta (`telephone`, `%5,2`) kıyasla yaklaşık **3 kat** daha etkilidir.
- Düşük faiz (`euribor3m`) ve düşük istihdam endeksi (`nr.employed`) dönemlerinde vadeli mevduat talebi belirgin şekilde artmaktadır.

### 3. Model Eğitimi ve Hiperparametre Optimizasyonu (`GridSearchCV` + `StratifiedKFold`)

Aşırı öğrenme ve sınıf dengesizliği etkilerini kıyaslamak amacıyla 3 karar ağacı modeli eğitilmiştir:

| Model | Train Acc | Test Acc | Train F1 | Test Precision | Test Recall | Test F1 (Evet) | Weighted F1 | ROC-AUC | Derinlik | Yaprak Sayısı |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Baseline (Varsayılan)** | 0.9946 | 0.8425 | 0.9755 | 0.3149 | 0.3384 | 0.3262 | 0.8450 | 0.6257 | 34 | 5.132 |
| **2. Tuned (Budanmış)** | 0.9046 | 0.8992 | 0.4114 | 0.6213 | 0.2705 | 0.3769 | 0.8811 | **0.8068** | 8 | 88 |
| **3. Balanced + Tuned (Seçilen)** | 0.8606 | 0.8640 | 0.4850 | 0.4271 | **0.6056** | **0.5009** | 0.8739 | 0.7920 | **5** | **30** |

**Seçilen En İyi Hiperparametreler (`Model 3`):**
- `criterion = "entropy"`
- `max_depth = 5`
- `min_samples_split = 10`
- `min_samples_leaf = 25`
- `class_weight = "balanced"`

![Ağaç Derinliği ve Overfitting Analizi](visuals/05_depth_overfitting_curve.png)

---

## Model Değerlendirme ve Yorum

![Confusion Matrix ve ROC Eğrisi](visuals/06_confusion_matrix_and_roc.png)

![Özellik Önemi (Feature Importance)](visuals/07_feature_importance.png)

![Optimize Edilmiş Karar Ağacı Yapısı](visuals/08_decision_tree_structure.png)

### Temel Çıkarımlar
1. **Overfitting'in Giderilmesi:** Varsayılan karar ağacı `34` derinliğe ve `5.132` yaprağa ulaşarak eğitim verisini ezberlemiş (`Train F1 = 0.9755`, `Test F1 = 0.3262`), budama sonrasında ise `5` derinlik ve `30` yaprak ile eğitim (`0.8606`) ve test (`0.8640`) doğrulukları tamamen dengelenmiştir.
2. **Sınıf Dengesizliği Çözümü:** `class_weight="balanced"` ve `GridSearchCV` ile pozitif sınıf (`Evet`) Recall değeri `%27,05`'ten **`%60,56`**'ya, F1-Skoru ise `0.3262`'den **`0.5009`**'a yükseltilmiştir.
3. **İş Değeri (Confusion Matrix — `8.236` test müşterisi):**
   - `TN = 6.554`, `FP = 754`, `FN = 366`, `TP = 562`
   - Banka tüm test kitlesini aramak yerine yalnızca modelin `"Evet"` öngördüğü **`1.316` müşteriyi (`%16,0`)** arayarak **tüm potansiyel abonelerin `%60,6`'sına (`562 / 928`)** ulaşabilmektedir (**%84 daha az arama maliyeti**).
4. **En Belirleyici Özellikler:** Karar ağacında en yüksek bilgi kazancına sahip ilk 5 değişken **`nr.employed` (`%68,4`)**, **`cons.conf.idx` (`%13,0`)**, **`previously_contacted` (`%5,1`)**, **`cons.price.idx` (`%4,1`)** ve **`euribor3m` (`%4,0`)** olmuştur.

---

## Proje Yapısı

```text
Karar-Ağacı-Projesi/
├── data/
│   └── bank-additional-full.csv          # UCI Bank Marketing ham veri seti
├── visuals/
│   ├── 01_target_and_missing.png         # Hedef dağılımı ve eksik veri oranları
│   ├── 02_correlation_heatmap.png        # Sayısal değişkenler korelasyon ısı haritası
│   ├── 03_numeric_distributions.png      # Sayısal özellik dağılımları (hedefe göre)
│   ├── 04_categorical_conversion_rates.png # Kategorik dönüşüm oranları
│   ├── 05_depth_overfitting_curve.png    # Ağaç derinliği vs overfitting eğrisi
│   ├── 06_confusion_matrix_and_roc.png   # Confusion Matrix ve ROC eğrisi
│   ├── 07_feature_importance.png         # En önemli 15 özellik
│   ├── 08_decision_tree_structure.png    # Optimize edilmiş karar ağacı (ilk 3 seviye)
│   └── metrics_summary.json              # Hesaplanan tüm metriklerin JSON özeti
├── assets/
│   ├── app.js                            # Canlı karar ağacı simülatörü ve etkileşimli UI
│   ├── model_data.js                     # Eğitilmiş karar ağacının birebir JSON/JS aktarımı
│   └── styles.css                        # Açık/Koyu temalı modern arayüz stilleri
├── index.html                            # GitHub Pages uyumlu proje web sitesi
├── .nojekyll                             # GitHub Pages statik dosya sunum ayarı
├── .gitattributes                        # GitHub dil çubuğunu Python odaklı ayarlar
├── decision_tree_project.ipynb           # Tüm çıktıları ve grafikleri gömülü Jupyter Notebook
├── decision_tree_project.py              # Tek komutla çalıştırılabilir Python scripti
├── export_web_model.py                   # Eğitilmiş modelleri web simülatörüne aktarır
├── requirements.txt                      # Gerekli Python kütüphaneleri
├── .gitignore
└── README.md
```

---

## Kurulum ve Çalıştırma

### 1. Gerekli Kütüphanelerin Kurulumu

```bash
pip install -r requirements.txt
```

### 2. Python Scripti ile Çalıştırma

Tüm EDA görsellerini, model eğitimlerini, metrik özetini ve karar ağacı grafiklerini yeniden üretmek için:

```bash
python decision_tree_project.py
```

### 3. Jupyter Notebook ile İnceleme

```bash
jupyter notebook decision_tree_project.ipynb
```

### 4. Web Sitesi ve Canlı Karar Ağacı Simülatörü

Web arayüzünde iki canlı tahmin modu bulunur:
- **Hassas Mod (45 Karar Ağacı):** Değiştirilen yaş, meslek, eğitim, kredi ve arama sayısı dahil tüm özelliklere hassas yüzdelik tepki verir (`ROC-AUC: 0.8083`).
- **Resmi Tekil Ağaç (`max_depth=5`):** Projenin ana `DecisionTreeClassifier` modelinin kesin yaprak kurallarını ve karar yolunu gösterir (`ROC-AUC: 0.7920`).

```bash
python export_web_model.py   # İsteğe bağlı: web model verisini yeniden üretir
python -m http.server 8000
# Ardından tarayıcıda http://localhost:8000 adresini açın
```

### 5. Streamlit Web Uygulamasını Çalıştırma

```bash
streamlit run app.py
```

Uygulama; Genel Bakış, EDA, model sonuçları, Confusion Matrix, ROC grafikleri ve canlı tahmin sekmelerini içerir.

### 6. Streamlit Cloud'a Yayınlama

1. GitHub repository'sini Streamlit Cloud'a bağla.
2. `main` branch'ini seç.
3. **Main file path** alanına `app.py` yaz.
4. Deploy butonuna bas.

Not: Streamlit Cloud'da oturum açma veya gizli API anahtarı gerektiren ek ayar yoktur.
