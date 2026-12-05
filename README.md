# تحليل المشاعر لتغريدات COVID-19 (RNN و BiLSTM و DistilBERT)

مشروع NLP لتصنيف تغريدات كورونا إلى Negative / Neutral / Positive، مع مقارنة بين
Simple RNN و BiLSTM و DistilBERT، وتطبيق Streamlit للتجربة.

## النتائج

| الموديل | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| DistilBERT | 0.9123 | 0.9122 | 0.9123 | 0.9120 |
| BiLSTM | 0.8468 | 0.8479 | 0.8468 | 0.8455 |
| Simple RNN | 0.7954 | 0.7949 | 0.7954 | 0.7950 |

(Precision / Recall / F1 هنا weighted average.)

## محتويات المشروع

- `NLP.ipynb`: النوتبوك (التحليل، التنظيف، التدريب، التقييم، المقارنة، الخلاصة)
- `app.py`: تطبيق Streamlit
- `requirements.txt`: المكتبات المطلوبة
- `saved_models/`: موديلات RNN و BiLSTM والـ tokenizer والـ label encoder
- `screenshots/`: لقطات من التطبيق
- موديل DistilBERT: حجمه حوالي 250MB وهو أكبر من حد GitHub، فهو في قسم **Releases**:
  [رابط التحميل](ضع-رابط-الـ-Release-هنا)

## التشغيل

1. نزّل `bert_sentiment_model.zip` من الـ Release وفك الضغط، وحط الفولدر
   `bert_sentiment_model` داخل `saved_models/`
2. ثبّت المكتبات:

   ```
   pip install -r requirements.txt
   ```

3. شغّل التطبيق:

   ```
   streamlit run app.py
   ```

## ملاحظات

- TF-IDF غير مستخدم في RNN ولا LSTM ولا BERT.
- الـ RNN والـ LSTM بياخدوا sequences مترقمة ومتساوية الطول، وBERT بياخد مخرجات الـ tokenizer الخاص بيه.
- الداتا: COVID-19 NLP Text Classification (`Corona_NLP_train.csv`) وهي غير مرفوعة هنا.
- الـ Preprocessing في `app.py` مطابق للنوتبوك، والـ padding بيتقرأ من `sequence_config.json`.
