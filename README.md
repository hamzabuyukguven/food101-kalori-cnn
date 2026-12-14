# Yemek Fotoğrafından Yemek Tanıma ve Yaklaşık Kalori

**BIL485 Derin Öğrenme · Dönem Projesi**
Hamza Büyükgüven (23120205047) · Bireysel proje

Bu projede bir yemek fotoğrafından yemeğin türü tanınır ve en olası yemek için 100 gram başına yaklaşık kalori değeri gösterilir. Aynı veri üzerinde iki CNN karşılaştırılır: sıfırdan eğitilen küçük bir CNN ve ImageNet ile ön eğitilmiş MobileNetV2'nin ince ayarı.

Ayrıntılı teknik rapor: `rapor/BIL485_DL_Teknik_Rapor_HamzaBuyukguven.docx`

**Araştırma sorusu:** Sınırlı veri ve hesaplama bütçesinde, sıfırdan eğitilen küçük bir CNN ile önceden eğitilmiş MobileNetV2'nin ince ayarı arasındaki başarım farkı nedir?

## Sonuçlar (test kümesi, 5.000 görüntü)

| Model | Parametre | Epoch | Eğitim süresi | Doğruluk | Makro F1 | İlk-3 doğruluk |
|---|---|---|---|---|---|---|
| Sıfırdan CNN | 394.036 | 15 | 19,2 dk | 0,560 | 0,554 | 0,801 |
| MobileNetV2 (transfer) | 2.249.492 | 3 + 7 | 13,1 dk | **0,857** | **0,856** | **0,958** |

- Transfer öğrenme, aynı veri ve aynı değerlendirmeyle test doğruluğunu 29,7 puan artırdı.
- Sıfırdan CNN'in doğrulama doğruluğu 15. epoch'ta hâlâ yükseliyordu; daha uzun eğitimle artabilir.
- MobileNetV2'nin en çok karıştırdığı çiftler: Biftek → Izgara somon (19), Lazanya → Pizza (17), Lazanya → Omlet (12), Yunan salatası → Sezar salata (12), Omlet → Pizza (11).
- Sınıf bazında en düşük F1: Omlet 0,737, Biftek 0,773. En yüksek: Bolonez spagetti 0,937, Patates kızartması 0,935.
- MobileNetV2'de test doğruluğu (0,857) doğrulama doğruluğundan (0,818) yüksektir: doğrulama kümesi Food-101'in elle temizlenmemiş eğitim kısmından ayrılmıştır, test kümesi ise temizlenmiştir.

Şekiller `sonuclar/` klasöründedir: sınıf dağılımı, örnek görüntüler, eğitim eğrileri, karışıklık matrisi ve yanlış tahmin örnekleri.

## Veri seti

[Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101) (Bossard vd., 2014): 101 sınıf, sınıf başına 750 eğitim ve 250 test görüntüsü. Bu projede 20 sınıf kullanıldı:

baklava, caesar_salad, chicken_wings, donuts, falafel, french_fries, fried_rice, greek_salad, grilled_salmon, hamburger, hummus, ice_cream, lasagna, omelette, pancakes, pizza, spaghetti_bolognese, steak, sushi, waffles

- Resmi eğitim kümesinin her sınıfından %10'u doğrulama kümesine ayrıldı (seed 42).
- Sınıf başına 675 eğitim / 75 doğrulama / 250 test; toplam 13.500 / 1.500 / 5.000 görüntü.
- Görüntüler okuma hızı için kısa kenarı 256 piksel olacak şekilde küçültüldü.
- Eğitim kısmı elle temizlenmemiştir ve etiket gürültüsü içerir; bu yüzden kayıpta label smoothing kullanıldı.
- Veri seti notebook içinde `torchvision.datasets.Food101` ile otomatik indirilir (yaklaşık 5 GB), depoya eklenmemiştir.

## Yöntem

**Ön işleme:** 224×224, ImageNet ortalama ve standart sapmasıyla normalizasyon. Eğitimde rastgele kırpma-ölçekleme, yatay çevirme ve renk değişimi; doğrulama ve testte merkezden kırpma.

**Model A, sıfırdan CNN:** 4 × [Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2] (32-64-128-256 kanal), global ortalama havuzlama, Dropout 0,3, 20 çıkışlı tam bağlı katman. 15 epoch, Adam, lr 1e-3.

**Model B, MobileNetV2:** ImageNet ağırlıkları, yeni 20 sınıflı sınıflandırıcı.
1. Gövde donuk, yalnızca sınıflandırıcı eğitilir: 3 epoch, lr 1e-3.
2. Son 5 blok çözülür, ince ayar: 7 epoch, lr 1e-4.

**Ortak eğitim ayarları:** çapraz entropi (label smoothing 0,1), Adam (weight decay 1e-4), kosinüs öğrenme oranı planı, batch 64, karışık hassasiyet (AMP). Her epoch sonunda doğrulama doğruluğu ölçülür, en iyi ağırlıklar saklanır. Test kümesi yalnızca son değerlendirmede kullanılır.

**Neden CNN:** Görüntüdeki bilgi yerel piksel komşuluklarında bulunur; evrişim katmanları ağırlık paylaşımıyla bu desenleri az parametreyle öğrenir. 224×224 renkli girdi için yalnızca 512 nöronlu bir tam bağlı katman 77 milyon parametre gerektirirken projedeki CNN'in tamamı 394 bin parametredir. RNN ve LSTM ardışık veriler içindir.

## Çalıştırma

Önerilen ortam: Google Colab, GPU çalışma zamanı.

1. `notebook/BIL485_DL_Proje_HamzaBuyukguven.ipynb` dosyasını Colab'da açın.
2. Çalışma zamanı türünü GPU yapın.
3. Hücreleri sırayla çalıştırın. Notebook Google Drive'ı bağlar; modeller, şekiller ve tablolar `MyDrive/BIL485_DL_proje` klasörüne kaydedilir.

Yerelde çalıştırmak için `pip install -r requirements.txt`; bu durumda Drive bağlama satırı kaldırılıp `PROJE` yolu yerel bir klasöre çevrilmelidir.

Tekrar üretilebilirlik: tüm rastgelelik seed 42 ile sabitlenmiştir; veri ayrımı `sonuclar/ayrim.json` dosyasına kaydedilmiştir. GPU üzerindeki işlemler nedeniyle sonuçlar küçük farklılıklar gösterebilir.

## Demo

Notebook'un son hücresi bir Gradio arayüzü açar. Yüklenen fotoğraf için en olası 3 yemeği ve en olası yemeğin 100 g başına yaklaşık kalori değerini gösterir. Bu hücre eğitimi tekrarlamadan kayıtlı `mobilenetv2_en_iyi.pt` ağırlıklarını yükler.

## Sınırlılıklar

- Model porsiyon miktarını tahmin etmez; kalori değeri sınıf başına sabit, 100 g için yaklaşık bir değerdir.
- Yalnızca 20 sınıf vardır; model bilmediği bir yemeği de bu sınıflardan birine atar.
- Her fotoğrafta tek yemek olduğu varsayılır.

## Klasör yapısı

```
├── README.md
├── requirements.txt
├── notebook/
│   └── BIL485_DL_Proje_HamzaBuyukguven.ipynb
├── rapor/
│   └── BIL485_DL_Teknik_Rapor_HamzaBuyukguven.docx
├── sunum/
│   └── BIL485_DL_Sunum_HamzaBuyukguven.pptx
├── sonuclar/
│   ├── sonuc_tablosu.csv
│   ├── ayrim.json
│   ├── sifirdan_cnn_gecmis.json
│   ├── mobilenetv2_gecmis.json
│   ├── sekil_sinif_dagilimi.png
│   ├── sekil_ornekler.png
│   ├── sekil_egitim_egrileri.png
│   ├── sekil_karisiklik_matrisi.png
│   └── sekil_yanlis_ornekler.png
└── modeller/
    ├── sifirdan_cnn_en_iyi.pt
    └── mobilenetv2_en_iyi.pt
```

## Kaynaklar

1. L. Bossard, M. Guillaumin, L. Van Gool. *Food-101 – Mining Discriminative Components with Random Forests.* ECCV, 2014.
2. A. Meyers vd. *Im2Calories: Towards an Automated Mobile Vision Food Diary.* ICCV, 2015.
3. M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen. *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR, 2018.
