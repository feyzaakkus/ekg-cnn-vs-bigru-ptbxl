# EKG ile Kalp Hastalığı Sınıflandırması: 1D-CNN ve BiGRU (PTB-XL)

Derin Öğrenme dersi dönem projesi. 10 saniyelik, 12 derivasyonlu EKG kaydını 5 sınıfa (NORM, MI, STTC, CD, HYP) ayırır. İki mimariyi (1D-CNN ve çift yönlü GRU) aynı veri ve aynı ayrımla karşılaştırır: doğruluk, macro-F1, AUC, gürültü/taban kayması/kısaltma dayanıklılığı, hata örtüşmesi ve ısı haritası.

Ekip: Feyza Akkuş, İrem Duman

## Özet

- İki model test kümesinde aynı doğruluğa ulaştı (%78,1). BiGRU bunu yaklaşık 27 kat az parametre ve yaklaşık 3 kat hızlı eğitimle yapıyor.
- Kayıt kısaltma ve taban çizgisi kaymasında 1D-CNN belirgin daha dayanıklı; Gauss gürültüsünde iki model arasında fark yok.
- Sınıf bazında CD'de BiGRU, HYP'de 1D-CNN önde (HYP az örnekli, fark kesin değil).

## Veri

PTB-XL v1.0.3, 100 Hz sürümü (21.799 kayıt). Yalnızca tek üst sınıfa ait kayıtlar kullanıldı: **16.244 kayıt** (411 etiketsiz ve 5.144 çok etiketli kayıt dışarıda bırakıldı).

| Sınıf | Anlamı | Kayıt sayısı |
|---|---|---|
| NORM | Normal EKG | 9.069 |
| MI | Miyokard enfarktüsü (kalp krizi izi) | 2.532 |
| STTC | ST/T değişimi | 2.400 |
| CD | İleti bozukluğu | 1.708 |
| HYP | Hipertrofi | 535 |

Ayrım, veri setinin resmî `strat_fold` sütunuyla yapıldı: fold 1-8 eğitim, 9 doğrulama, 10 test (test kümesi: 1.650 kayıt). Aynı hasta farklı kümelere düşmez.

## Yöntem

**Ön işleme:** 4. dereceden Butterworth bant geçiren filtre (0,5-40 Hz, sıfır faz), derivasyon başına z-skor (ortalama ve standart sapma yalnızca eğitim kümesinden).

**1D-CNN:** 4 blok, her blokta iki Conv-BatchNorm-ReLU ve MaxPool. Kanal sayısı 64→128→256→512, ilk blokta çekirdek 15, diğerlerinde 7 (ikinci Conv'larda 5). Global ortalama ve maksimum havuzlama, dropout 0,5, tam bağlı katman. 2.965.509 parametre.

**BiGRU:** Girdi ortalama havuzla 1000'den 500 adıma indirilir. Tek katmanlı çift yönlü GRU (hidden 128); ileri son durum, geri son durum ve ortalama birleştirilir, dropout 0,3, tam bağlı katman. 111.621 parametre.

**Eğitim (iki model için aynı):** sınıf ağırlıklı çapraz entropi (ters frekansın karekökü), AdamW (weight decay 1e-4), OneCycle öğrenme oranı, batch 128, gradyan kırpma (1,0), karma duyarlık. Veri artırma: genlik ölçekleme, hafif gürültü (σ=0,03) ve zamanda kaydırma (±0,5 sn). Her epoch'ta doğrulama macro-F1 izlenir ve en iyi epoch'un ağırlıkları saklanır (erken durdurma yoktur, 40 epoch tamamlanır).

**Hiperparametre taraması:** her model için 8 ayar, her biri 15 epoch ve tek tohumla (seed 0). Seçim yalnızca doğrulama macro-F1'e göre yapıldı, test kümesi hiçbir seçimde kullanılmadı.

| | Taranan değerler | Seçilen |
|---|---|---|
| 1D-CNN | genişlik {32, 64}, dropout {0,2, 0,5}, lr {1e-3, 3e-3} | genişlik 64, dropout 0,5, lr 3e-3 |
| BiGRU | hidden {64, 128}, katman {1, 2}, lr {1e-3, 3e-3} | hidden 128, 1 katman, lr 3e-3 |

Final: seçilen ayarla 3 tohum (0, 1, 2) × 40 epoch.

## Sonuçlar (test kümesi, 3 tohumun ortalaması ± standart sapma)

| Model | Doğruluk | Macro-F1 | Macro-AUC | Parametre | sn/epoch |
|---|---|---|---|---|---|
| 1D-CNN | 0,781 ± 0,009 | 0,688 ± 0,012 | 0,929 ± 0,002 | 2.965.509 | 4,8 |
| BiGRU | 0,781 ± 0,009 | 0,678 ± 0,016 | 0,928 ± 0,004 | 111.621 | 1,5 |

Macro-F1 farkı standart sapma içinde kalıyor, iki model başa baş.

**Sınıf bazlı F1** (doğrulamada en iyi çıkan tek koşu için):

| Sınıf | 1D-CNN | BiGRU |
|---|---|---|
| NORM | 0,851 | 0,866 |
| MI | 0,675 | 0,704 |
| STTC | 0,721 | 0,725 |
| CD | 0,690 | 0,759 |
| HYP | 0,467 | 0,407 |

Test örneklerinin 1.191'inde iki model de doğru, 253'ünde (%15) ikisi de yanlış; yalnızca BiGRU doğru 118, yalnızca 1D-CNN doğru 88. Azınlık sınıflar çoğunlukla NORM'a karışıyor (örneğin HYP kayıtlarının yaklaşık %36-41'i). Eğitim eğrilerinde iki model de aşırı öğreniyor, 1D-CNN daha fazla (doğrulama kaybı eğitimin sonunda ≈1,85'e karşı ≈1,1).

## Dayanıklılık (test macro-F1, 3 tohum)

Değerler grafiklerden okunmuş yaklaşık değerlerdir; ayrıntı `grafikler/12-14_*` dosyalarında ve notebook 03 çıktısındadır.

| Koşul | 1D-CNN | BiGRU |
|---|---|---|
| Temiz (referans) | 0,69 | 0,68 |
| Gauss gürültüsü σ=1,0 | ≈0,47 | ≈0,50 |
| Taban kayması genliği 1,0 | ≈0,63 | ≈0,54 |
| Taban kayması genliği 2,0 | ≈0,57 | ≈0,40 |
| Yalnızca ilk 4 sn | ≈0,67 | ≈0,44 |
| Yalnızca ilk 2 sn | ≈0,62 | ≈0,19 |

Eğitimde yalnızca hafif gürültü, genlik değişimi ve kaydırma vardı; taban kayması ve kısaltma eğitimde görülmedi, ikisi de dağılım kayması testidir. Kısaltmada kalan kısım sıfırlanır; BiGRU'nun düşüşü sıfır dolgudan kaynaklanıyor olabilir (kesinleştirilmedi).

## Sınırlılıklar

- Tek merkez verisi, yalnızca tek etiketli kayıtlar, 100 Hz.
- Sınıf bazlı farklar tek koşu üzerinden, HYP yalnızca 56 test örneği; "eğilim" olarak okunmalı.
- Isı haritası (gradyan × girdi) yaklaşık bir açıklamadır, nedensellik iddia etmez.
- Sonuçlar klinik doğrulama değildir.

## Yeniden üretme (Google Colab, T4 GPU)

Drive'da `MyDrive/deep_learning_project` klasörü oluşturulur; `kod/modeller.py` bu klasöre konur (notebooklar bu yolu bekler).

1. `notebooklar/01_veri_ve_on_isleme.ipynb`: PTB-XL'i PhysioNet'ten indirir, etiketler, filtreler, ayırır, `veri/` altına yazar.
2. `notebooklar/02_egitim.ipynb`: ikinci hücrede `MODEL = "cnn"` ile, sonra `MODEL = "gru"` ile çalıştırılır (arama ve 3 tohumlu final). Önce `QUICK_TEST = True` ile deneme önerilir.
3. `notebooklar/03_analiz_ve_demo.ipynb`: grafikler, analizler ve demo.

Tohumlar sabittir (0, 1, 2); GPU işlemleri nedeniyle sonuçlarda küçük sapmalar olabilir. Bağımlılıklar `requirements.txt` içindedir.

## Demo

Notebook 03, bölüm 10: Gradio arayüzü. Bir test EKG'si seçilir, iki modelin tahmini ve olasılıkları yan yana görünür, ısı haritası çizilir, gürültü çubuğu kaydırılır. Bağlantı geçicidir (Colab oturumu kapanınca biter). Yedek görseller `grafikler/demo_yedek/` altındadır.

## Repo yapısı

```
kod/          model tanımları (modeller.py)
notebooklar/  01, 02, 03
grafikler/    sonuç grafikleri ve tablolar
sunum/        sunum dosyası
rapor/        kısa teknik rapor
veri/         
ciktilar/     
```

🎥 **[Canlı Demo Videosunu İzlemek İçin Tıklayın]  https://drive.google.com/file/d/1l3enA2nw7xn3ZxdbEnp9v8Wq93QzolTr/view?usp=drive_link **






## Kaynaklar

- Wagner vd. (2020). PTB-XL, a large publicly available electrocardiography dataset. Scientific Data. DOI: 10.1038/s41597-020-0495-6
- Strodthoff vd. (2021). Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL. IEEE J. Biomed. Health Inform., 25(5), 1519-1528. DOI: 10.1109/JBHI.2020.3022989
- Hannun vd. (2019). Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network. Nature Medicine, 25(1), 65-69. DOI: 10.1038/s41591-018-0268-3
- Ribeiro vd. (2020). Automatic diagnosis of the 12-lead ECG using a deep neural network. Nature Communications, 11, 1760. DOI: 10.1038/s41467-020-15432-4

Eğitim amaçlı çalışmadır, tıbbi tanı aracı değildir.
