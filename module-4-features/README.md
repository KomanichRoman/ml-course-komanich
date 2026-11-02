# 🛒 Module 4 — Online Shoppers: Инженерия признаков

**Автор:** Команич Роман Маркович, АСОиУб-23-2  
**Дата:** 2026-11-03

## 📊 Результаты

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC | Время |
|--------|----------|-----------|--------|-----|---------|-------|
| Random Forest | 0.878 | 0.582 | 0.746 | 0.654 | 0.9257 | 0.883 сек |
| XGBoost | 0.880 | 0.594 | 0.720 | 0.651 | 0.9221 | 0.227 сек |
| LightGBM | 0.875 | 0.571 | 0.777 | 0.659 | 0.9244 | 0.199 сек |
| CatBoost | 0.871 | 0.558 | 0.791 | 0.654 | 0.9268 | 0.544 сек |
| **LightGBM (Optuna)** | **0.865** | **0.543** | **0.835** | **0.658** | **0.9309** | — |

## 📁 Структура модуля

```
module-4-features/
├── README.md                    ← этот файл
├── notebook.ipynb               ← полный отчёт: 14 разделов
├── requirements.txt             ← зависимости
├── data/
│   ├── online_shoppers_intention.csv
│   └── dataset_info.md          ← описание датасета
├── models/                      ← сохранённые модели и метаданные
│   ├── best_model.pkl           ← LightGBM (Optuna), лучшая модель
│   ├── rf_model.pkl             ← Random Forest
│   ├── xgb_model.pkl            ← XGBoost
│   ├── lgbm_model.pkl           ← LightGBM (baseline)
│   ├── cat_model.pkl            ← CatBoost
│   ├── label_encoders.pkl       ← словарь кодировщиков
│   ├── feature_cols.json        ← список признаков
│   └── metrics.json             ← метрики всех моделей
└── examples/                    ← визуализации
    ├── eda_plots.png
    ├── feature_importance.png
    ├── roc_curves.png
    ├── shap_summary.png
    └── shap_waterfall.png
```

## 🚀 Быстрый старт

```python
import joblib
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/KomanichRoman/ml-course-komanich/main/module-4-features"
model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))