# 📈 Module 5 — Electricity Load: временные ряды и прогнозирование

**Автор:** Команич Роман Маркович, АСОиУб-23-2  
**Дата:** 2026-11-28  
**Датасет:** UCI ElectricityLoadDiagrams20112014 (почасовой срез, 5 клиентов)  
**Клиент:** MT_200 | **Горизонт:** H = 168 ч | **Стратегия:** recursive

## 📊 Результаты

| Модель | RMSE | MAE | MAPE, % | sMAPE, % | MASE | Время |
|--------|------|-----|---------|----------|------|-------|
| Naive | 3651.2 | 2906.1 | 28.13 | 35.27 | 5.096 | 0 сек |
| Seasonal Naive | 2277.6 | 1477.4 | 18.51 | 17.40 | 2.591 | 0 сек |
| ETS | 2422.9 | 2308.2 | 29.59 | 33.31 | 4.048 | 6.450 сек |
| **SARIMA** | **1747.0** | **991.9** | **15.05** | **12.23** | **1.740** | **11.322 сек** |
| ARIMAX + Fourier | 1750.1 | 1089.4 | 15.92 | 13.47 | 1.911 | 0.903 сек |
| GB (recursive) | 1768.3 | 1032.3 | 15.45 | 12.60 | 1.810 | 0.746 сек |

Дополнительный бейзлайн Seasonal Naive 168 получил MASE = 1.882. GB direct на том же горизонте получил MASE = 1.679 против 1.810 у GB recursive.

## 🔄 Backtest (4 фолда, MT_200)

| Fold | MASE Seasonal Naive | MASE GB |
|------|---------------------|---------|
| 1 | 1.727 | 0.900 |
| 2 | 0.702 | 0.631 |
| 3 | 0.996 | 1.162 |
| 4 | 2.591 | 1.828 |
| **Mean ± Std** | 1.504 ± 0.843 | **1.131 ± 0.513** |

## 📐 Диагностика

- F_S = 0.952, F_T = 0.783.
- ACF(1) = 0.929, ACF(24) = 0.952, ACF(168) = 0.909.
- Coverage 95% интервала = 85.7%, средняя ширина = 3171.4 кВт·ч.
- Честный R² = 0.9233 против 0.9769 при случайном split с утечкой и 0.9455 при временном split с утечкой.
- После сохранения и повторной загрузки максимальная разница прогнозов SARIMA, ARIMAX и GB составила 0.0.

## 🚀 Быстрый старт

```python
import joblib
import requests
import numpy as np
import pandas as pd

from io import BytesIO
from statsmodels.tsa.statespace.sarimax import SARIMAX

BASE_URL = (
    "https://raw.githubusercontent.com/KomanichRoman/"
    "ml-course-komanich/main/module-5-timeseries"
)


def load_from_repo(path):
    # Проверяем HTTP-статус до чтения содержимого файла.
    response = requests.get(f"{BASE_URL}/{path}", timeout=30)
    response.raise_for_status()
    return response


# Загружаем лучшую модель и метаданные проекта.
bundle = joblib.load(BytesIO(
    load_from_repo("models/best_model.pkl").content
))
cols = load_from_repo("models/feature_cols.json").json()
cfg = load_from_repo("models/forecast_config.json").json()

# best_model.pkl содержит компактный SARIMAX: параметры и историю.
history = np.asarray(bundle["history"], dtype=float)
index = pd.date_range(
    start=bundle["train_start"],
    periods=len(history),
    freq=bundle["freq"]
)
series = pd.Series(history, index=index)
params = [bundle["params"][name] for name in bundle["param_order"]]

# Восстанавливаем SARIMA без повторного обучения.
model = SARIMAX(
    series,
    order=tuple(bundle["order"]),
    seasonal_order=tuple(bundle["seasonal_order"]),
    trend=bundle["trend"],
    enforce_stationarity=bundle["enforce_stationarity"],
    enforce_invertibility=bundle["enforce_invertibility"]
)
restored_model = model.smooth(params)

# Строим прогноз на горизонт из сохранённой конфигурации.
forecast = restored_model.forecast(cfg["horizon"])
print(forecast.head())
print("Горизонт:", len(forecast), "часов; признаков GB в проекте:", len(cols))
```

## 📁 Структура

- `notebook.ipynb` — полный отчёт (14 разделов).
- `models/` — модели, параметры ARIMAX, конфигурация прогноза и метрики.
- `data/` — почасовой срез пяти клиентов и описание датасета.
- `examples/` — графики EDA, STL/MSTL, ACF/PACF, прогнозов и backtest.
