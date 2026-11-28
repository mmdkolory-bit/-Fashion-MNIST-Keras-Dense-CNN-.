# Fashion-MNIST Classification: Dense vs CNN

پروژهٔ دسته‌بندی تصاویر **Fashion-MNIST** با دو معماری شبکهٔ عصبی:

1. **Dense (Fully Connected Neural Network)**؛ شبکهٔ تمام‌متصل که تصویر را به بردار تبدیل می‌کند.
2. **CNN (Convolutional Neural Network)**؛ شبکهٔ کانولوشنی که ویژگی‌های مکانی تصویر را استخراج می‌کند.

این مخزن بر اساس تمرین نوت‌بوک ارسالی ساخته شده است؛ در آن تمرین از MNIST و یک CNN ساده استفاده شده بود. در این نسخه، دیتاست به Fashion-MNIST تغییر کرده، مدل Dense اضافه شده و ارزیابی و مقایسهٔ دو مدل نیز انجام می‌شود.

## دیتاست

Fashion-MNIST شامل تصاویر خاکستری ۲۸×۲۸ از ۱۰ دستهٔ پوشاک است. دیتاست از طریق `tf.keras.datasets.fashion_mnist` دریافت می‌شود؛ بنابراین لازم نیست فایل دیتاست را دستی دانلود یا داخل GitHub آپلود کنید.

| برچسب | کلاس |
|---:|---|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

## ساختار پروژه

```text
fashion-mnist-dense-vs-cnn/
├── notebooks/
│   └── Fashion_MNIST_Dense_vs_CNN.ipynb
├── src/
│   ├── __init__.py
│   └── train.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## نصب و اجرا

پیشنهاد می‌شود از Python 3.10 یا 3.11 و یک محیط مجازی استفاده کنید.

### ۱. دریافت پروژه

```bash
git clone https://github.com/USERNAME/fashion-mnist-dense-vs-cnn.git
cd fashion-mnist-dense-vs-cnn
```

بعد از ساخت مخزن در GitHub، `USERNAME` را با نام کاربری خودتان جایگزین کنید. اگر پوشه را همین‌طور دریافت کرده‌ای و هنوز چیزی روی GitHub نرفته است، بعد از ساخت یک مخزن خالی با همین نام، دستورات زیر را از داخل پوشهٔ پروژه اجرا کن:

```bash
git init
git add .
git commit -m "Add Fashion-MNIST Dense and CNN classifier"
git branch -M main
git remote add origin https://github.com/USERNAME/fashion-mnist-dense-vs-cnn.git
git push -u origin main
```

اگر مخزن را قبلاً ساخته‌ای و remote تنظیم شده است، فقط تغییرات را با `git add`, `git commit` و `git push` ارسال کن.

### ۲. ساخت محیط مجازی

```bash
python -m venv .venv
```

فعال‌سازی در Windows:

```bash
.venv\Scripts\activate
```

فعال‌سازی در Linux و macOS:

```bash
source .venv/bin/activate
```

### ۳. نصب کتابخانه‌ها

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### ۴. آموزش هر دو مدل

```bash
python -m src.train --model both --epochs 10 --batch-size 128
```

فقط Dense:

```bash
python -m src.train --model dense --epochs 10
```

فقط CNN:

```bash
python -m src.train --model cnn --epochs 10
```

برای اجرای سریع‌تر یا آموزش طولانی‌تر می‌توانید تعداد epoch و batch size را تغییر دهید:

```bash
python -m src.train --model both --epochs 15 --batch-size 64 --seed 42
```

### ۵. اجرای نوت‌بوک

```bash
jupyter notebook
```

سپس فایل `notebooks/Fashion_MNIST_Dense_vs_CNN.ipynb` را باز و سلول‌ها را به ترتیب اجرا کنید. نوت‌بوک از توابع اصلی `src/train.py` استفاده می‌کند تا کد آموزش در دو محل جداگانه تکرار نشود.

## مراحل انجام پروژه

1. بارگذاری Fashion-MNIST و جداسازی داده‌های آموزش و آزمون.
2. نرمال‌سازی پیکسل‌ها از بازهٔ ۰ تا ۲۵۵ به بازهٔ ۰ تا ۱.
3. ساخت مدل Dense با لایه‌های Flatten، Dense، BatchNormalization و Dropout.
4. ساخت مدل CNN با لایه‌های Conv2D، MaxPooling2D، GlobalAveragePooling2D و Dense.
5. آموزش با تابع هزینهٔ `sparse_categorical_crossentropy` و بهینه‌ساز Adam.
6. استفاده از دادهٔ اعتبارسنجی و callbackهای EarlyStopping و ReduceLROnPlateau.
7. ارزیابی نهایی روی داده‌های آزمون با Accuracy، Loss، Precision، Recall و F1-score.
8. رسم نمودارهای آموزش، ماتریس درهم‌ریختگی و نمونهٔ پیش‌بینی‌ها.
9. ذخیره و مقایسهٔ خروجی دو مدل.

## خروجی‌ها

بعد از اجرای برنامه، پوشهٔ `outputs/` ساخته می‌شود. ساختار معمول آن:

```text
outputs/
├── dense/
│   ├── fashion_mnist_dense.keras
│   ├── metrics.json
│   ├── classification_report.txt
│   ├── classification_report.json
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── sample_predictions.png
├── cnn/
│   └── ...
├── comparison_results.json
└── model_comparison.png
```

- فایل `.keras`: مدل آموزش‌دیده و ذخیره‌شده.
- `metrics.json`: معیارهای اصلی مدل.
- `classification_report`: معیارهای هر کلاس به‌صورت متنی و JSON.
- `training_curves.png`: روند دقت و خطا در آموزش و اعتبارسنجی.
- `confusion_matrix.png`: ماتریس درهم‌ریختگی.
- `sample_predictions.png`: نمونه‌ای از تصاویر و برچسب‌های واقعی و پیش‌بینی‌شده.
- `model_comparison.png`: مقایسهٔ Accuracy و Loss دو مدل.

مقادیر دقت از پیش در README درج نشده‌اند؛ آن‌ها را پس از اجرای واقعی پروژه از `outputs/comparison_results.json` بردارید و در گزارش خود قرار دهید.

## مقایسهٔ مفهومی Dense و CNN

| ویژگی | Dense | CNN |
|---|---|---|
| ورودی | تصویر ۲۸×۲۸ | تصویر ۲۸×۲۸×۱ |
| استخراج ویژگی مکانی | به‌صورت مستقیم انجام نمی‌دهد | با فیلترهای کانولوشن انجام می‌دهد |
| لایهٔ اصلی | Dense | Conv2D و Pooling |
| مزیت | ساده و مناسب به‌عنوان مدل پایه | مناسب‌تر برای یادگیری الگوهای تصویری |
| هدف در این پروژه | ایجاد baseline | مقایسه با مدل تصویری کانولوشنی |

## نکات فنی

- تقسیم آزمون برای ارزیابی نهایی استفاده می‌شود و در فرایند آموزش به‌عنوان validation وارد نمی‌شود.
- ده درصد از داده‌های آموزشی برای validation کنار گذاشته می‌شود.
- `EarlyStopping` در صورت عدم بهبود معیار اعتبارسنجی، آموزش را متوقف می‌کند.
- برای تکرارپذیری، seed در Python، NumPy و TensorFlow تنظیم می‌شود؛ با این حال ممکن است به دلیل تفاوت سخت‌افزار و نسخهٔ کتابخانه‌ها نتایج دقیقاً یکسان نباشند.
- اگر نصب TensorFlow روی سیستم شما با خطا مواجه شد، نسخهٔ Python و راهنمای نصب رسمی TensorFlow را بررسی کنید.

## منابع

- [مخزن رسمی Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
- [مستندات Fashion-MNIST در Keras](https://keras.io/api/datasets/fashion_mnist/)
- [مستندات TensorFlow](https://www.tensorflow.org/)

## مجوز

این پروژه تحت مجوز MIT منتشر شده است. متن مجوز در فایل `LICENSE` قرار دارد.
