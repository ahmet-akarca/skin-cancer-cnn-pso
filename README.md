# CNN ve PSO ile Cilt Kanseri Sınıflandırma (HAM10000)

Bu proje, **HAM10000** dermoskopik görüntü veri seti (`hmnist_28_28_RGB.csv.zip` ve `HAM10000_metadata.csv`) üzerinde 7 farklı cilt lezyonu sınıfını sınıflandırmak için **Temel (Baseline) CNN** modeli ile **Parçacık Sürü Optimizasyonu (PSO) ile optimize edilmiş CNN (PSO-CNN)** modelini karşılaştırmaktadır.

## Genel Bakış

Cilt kanseri dünya genelinde en yaygın görülen kanser türlerinden biridir ve dermoskopik görüntüler üzerinden erken otomatik tarama, klinik karar süreçlerine destek sağlayabilir. Bu repoda HAM10000 veri setindeki 7 tanı kategorisi sınıflandırılmaktadır:

| Etiket | Kod | Açıklama |
| :---: | :--- | :--- |
| 0 | `akiec` | Aktinik keratoz ve intraepitelyal karsinom |
| 1 | `bcc` | Bazal hücreli karsinom |
| 2 | `bkl` | İyi huylu keratoz benzeri lezyonlar |
| 3 | `df` | Dermatofibrom |
| 4 | `nv` | Melanositik nevüs |
| 5 | `vasc` | Vasküler lezyonlar |
| 6 | `mel` | Melanom |

## Öne Çıkan Adımlar

- **Keşifsel Veri Analizi (EDA):** Sınıf dağılımı, hasta cinsiyeti, yaş histogramı ve lezyon bölgesi kırılımları.
- **Veri Sızıntısı Olmayan (Leakage-Free) Ön İşleme:** Stratified `train / validation / test` bölmesi, `RandomOverSampler` ve Z-score normalizasyonundan (`train_mean`, `train_std` yalnızca `X_train` üzerinden hesaplanır) *önce* uygulanır.
- **Baseline CNN:** `ModelCheckpoint` (`val_accuracy`) ve `EarlyStopping` ile eğitilen 4 katmanlı `Conv2D + BatchNormalization + MaxPooling + Dropout` mimarisi.
- **PSO Hiperparametre Optimizasyonu (`PySwarms`):** Test setine (`X_test`) dokunmadan doğrulama seti (`X_val, y_val`) üzerinde en iyi `(learning_rate, batch_size)` değerlerini arar.
- **Değerlendirme:** Eğitim/doğrulama grafikleri, Confusion Matrix, Accuracy, Macro F1-score ve sınıf bazlı Precision/Recall/F1 (`classification_report`).

## Sonuçlar

Ayrılmış stratified test seti (`n = 2.003` örnek) üzerinde elde edilen sonuçlar:

| Model | Hiperparametreler | Test Accuracy | Macro F1 |
| :--- | :--- | :---: | :---: |
| **Baseline CNN** | `lr=0.001`, `batch_size=128` | 0.7209 | 0.5136 |
| **PSO-CNN** | `lr=0.000744`, `batch_size=123` (PSO en iyi) | **0.7299** | **0.5761** |

PSO ile hiperparametre optimizasyonu **Macro F1 skorunu +6.25 puan** artırmış; özellikle `df` (F1: `0.19 → 0.48`), `bkl` (F1: `0.43 → 0.52`) ve `mel` (Recall: `0.42 → 0.55`) sınıflarında belirgin iyileşme sağlamıştır.

## Proje Yapısı

```text
.
├── CNN_PSO_Skin_Cancer_Classification.ipynb   # Ana temizlenmiş ve çalıştırılmış notebook
├── HAM10000_metadata.csv                      # Lezyon ve hasta metadata dosyası
├── hmnist_28_28_RGB.csv.zip                   # 28x28x3 RGB piksel veri seti
├── bakalimnolcak/                             # Tahmin (inference) testi için örnek görseller
├── requirements.txt                           # Python bağımlılıkları
├── .gitignore
└── README.md
```

## Kurulum ve Çalıştırma

1. **Repoyu klonlayın ve sanal ortam oluşturun:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```

2. **Bağımlılıkları yükleyin:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Notebook'u çalıştırın:**
   `CNN_PSO_Skin_Cancer_Classification.ipynb` dosyasını Jupyter, VS Code veya Google Colab üzerinde açıp tüm hücreleri sırayla çalıştırın.

> **Not:** Büyük veri seti arşivini GitHub'a göndermek istemezseniz `.gitignore` içine `*.csv.zip` satırını ekleyip veri setini [Kaggle — Skin Cancer MNIST: HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) adresinden indirebilirsiniz.
