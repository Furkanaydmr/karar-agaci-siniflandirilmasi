# Karar Ağacı ile Kalp Hastalığı Sınıflandırması

## Proje Amacı

Bu proje, hasta özelliklerinden kalp hastalığı riskinin bulunup bulunmadığını Karar Ağacı Sınıflandırma algoritmasıyla tahmin etmeyi amaçlar. Hedef değişken ikili hale getirilmiştir:

- `0`: Kalp hastalığı yok
- `1`: Kalp hastalığı var

## Veri Seti

- Kaynak: UCI Machine Learning Repository - Heart Disease
- URL: https://archive.ics.uci.edu/dataset/45/heart+disease
- Kullanılan dosya: `processed.cleveland.data`
- Toplam kayıt: 303
- Kullanılan özellik sayısı: 13
- Eksik değer gösterimi: `?`

Veri setindeki 13 özellik yaş, cinsiyet, göğüs ağrısı tipi, dinlenme kan basıncı, kolesterol, açlık kan şekeri, elektrokardiyografi sonucu, maksimum kalp atış hızı, egzersize bağlı göğüs ağrısı, ST depresyonu, eğim, ana damar sayısı ve talsiyem türünü içerir.

## Uygulanan İşlemler

1. Başlıkların veri dosyasına eklenmesi
2. `?` değerlerinin eksik veri olarak tanımlanması
3. Sayısal sütunlarda eksik değerlerin medyan ile doldurulması
4. Kategorik sütunlarda eksik değerlerin en sık görülen değer ile doldurulması
5. Kategorik değişkenlerde One-Hot Encoding
6. Sayısal değişkenlerde Standard Scaling
7. Verinin stratify kullanılarak %80 eğitim ve %20 test olarak ayrılması
8. 5 katlı çapraz doğrulama ve GridSearchCV ile hiperparametre seçimi
9. Accuracy, Precision, Recall, F1-Score ve Confusion Matrix ile değerlendirme
10. En iyi karar ağacının görselleştirilmesi

## Kurulum

```powershell
pip install -r requirements.txt
```

## Çalıştırma

```powershell
python decision_tree_project.py
```

Jupyter Notebook çalıştırmak için:

```powershell
jupyter notebook
```

## Çıktılar

Program çalıştırıldığında grafikler `outputs` klasörüne kaydedilir:

- `hedef_dagilim.png`: Hedef değişken dağılımı
- `yas_histogram.png`: Yaş dağılımı
- `korelasyon.png`: Sayısal değişken korelasyon ısı haritası
- `confusion_matrix.png`: Confusion Matrix
- `karar_agaci.png`: En iyi karar ağacı

## Ön İşleme ve Veri Sızıntısı

Train-Test Split işlemi ön işleme ve model optimizasyonundan önce yapılmıştır. Ölçeklendirme, eksik veri doldurma ve kategorik kodlama eğitim verisine ait Pipeline içinde öğrenilir. Böylece test verisinin model eğitimini veya preprocessing aşamalarını etkilemesi önlenir.

## Not

Bu proje gerçek klinik bir teşhis sistemi değildir. Eğitim amaçlı bir sınıflandırma uygulamasıdır.
