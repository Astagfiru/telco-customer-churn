# Прогнозирование оттока клиентов телекоммуникационной компании (Telco Customer Churn)

Кроссплатформенный (macOS / Linux / Windows) проект машинного обучения уровня production: от статистического анализа (Хи-квадрат, Манна–Уитни) и leak-free генерации признаков до ансамблирования на строгой 5-фолдовой OOF-валидации, калибровки вероятностей (Brier Score), бизнес-оптимизации порога под ROI, SHAP-интерпретации, отчёта по ГОСТ, 10-слайдовой презентации и веб-панели телеметрии на FastAPI + HTML5 Canvas.

**Автор:** Кузьмин Виктор Васильевич, группа М-МИИ-26  
**Вуз:** Северо-Восточный федеральный университет им. М.К. Аммосова (СВФУ), ИМИ  
**Город / Год:** Якутск, 2026

---

## Структура репозитория

```text
telco/
├── app/
│   ├── index.html                  # Инженерная панель телеметрии (Retina 3D Canvas, 5 пресетов, авто-симуляция)
│   └── server.py                   # FastAPI REST API (/predict, /meta, /health) с поддержкой SHAP ансамбля
├── assets/
│   ├── deductor_ref/               # Извлечённые материалы из отчёта Deductor Studio (стр. 170–189)
│   └── plots/                      # 12 графиков 300 DPI (EDA, ROC/PR, калибровка, ROI, SHAP, ошибки)
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  # 7 043 строки × 21 столбец
├── docs/
│   ├── Telco_Churn_Report.docx     # Итоговый отчёт в шаблоне ГОСТ
│   └── Telco_Churn_Presentation.pptx # Презентация на 10 слайдов (5–7 мин + заметки докладчика)
├── models/
│   ├── churn_pipeline.joblib       # Сериализованный leak-free ML-пайплайн (Soft-Voting Ensemble)
│   └── config.json                 # OOF/Test метрики, Brier Score, стат. тесты, когорты, ROI, SHAP
├── src/
│   ├── __init__.py
│   ├── features.py                 # DomainFeatureEngineer (7 признаков) + ColumnTransformer + рекомендации
│   └── train.py                    # Обучение, OOF CV, Soft-Voting Ensemble, калибровка, SHAP, 12 графиков
├── telco_churn_prediction.ipynb    # Выполненный Jupyter Notebook с полным анализом и стат. тестами
├── start_app.bat                   # Запуск веб-панели в один клик (Windows)
├── start_app.sh                    # Запуск веб-панели в один клик (macOS / Linux)
├── requirements.txt
└── README.md
```

---

## Статистические выводы (EDA) и преемственность с Deductor Studio

- **Критерий Хи-квадрат:** тип контракта (`χ² = 1184.6`, V Крамера = `0.41`, `p < 1e-250`) и оптоволокно без техподдержки (`HasFiberNoSupport`, `χ² = 696.9`, `p < 1e-153`) — сильнейшие категориальные драйверы оттока.
- **Критерий Манна–Уитни:** ушедшие абоненты имеют медианный стаж **10 мес.** против **38 мес.** у лояльных и более высокий медианный чек (**\$79.65** против **\$64.43**).
- **Эволюция от Deductor Studio:** экспертная формула в Deductor давала `Accuracy = 42,6%` (`Precision = 24,5%`, `Recall = 55,5%`). Переход на Python + ансамбль + SHAP удвоил точность при сохранении локальной объяснимости каждого прогноза.

---

## Результаты OOF кросс-валидации и тестовой выборки (20%)

| Модель | OOF ROC-AUC | OOF PR-AUC | OOF Brier | Test Accuracy | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (Dummy) | — | — | — | 0.7346 | 0.5000 | 0.2654 | 0.2654 |
| Baseline (LogReg) | 0.8455 | 0.6604 | 0.1350 | 0.7977 | 0.8417 | 0.6367 | 0.1378 |
| LogisticRegression (Tuned) | 0.8456 | 0.6606 | 0.1349 | 0.7970 | 0.8409 | 0.6340 | 0.1381 |
| RandomForest (Tuned) | 0.8460 | 0.6585 | 0.1357 | 0.7984 | 0.8437 | 0.6561 | 0.1370 |
| LightGBM (Tuned) | 0.8480 | 0.6615 | 0.1339 | 0.8048 | 0.8463 | **0.6608** | **0.1349** |
| **Soft-Voting Ensemble (thr=0.50)** | **0.8497** | **0.6661** | **0.1334** | **0.8091** | **0.8471** | 0.6558 | 0.1351 |
| **Soft-Voting Ensemble (ROI thr=0.21)** | — | — | — | 0.7076 | **0.8471** | 0.6558 | 0.1351 |

### Бизнес-ROI оптимизация порога
- Допущения: стоимость удержания = `$50` на клиента (`TP + FP`), LTV = `$500`, конверсия удержания = `50%` (`$250` ожидаемой выгоды на `TP`).
- Оптимальный порог **`0.21`** (найден строго на OOF CV) повысил `Recall` на тесте с `52.14%` до **`84.49%`** (`316` из `374` ушедших) и увеличил чистую прибыль кампании с **`$34,500`** до **`$45,500`** (**+31,9%**).

![ROC и Precision-Recall кривые](assets/plots/06_roc_pr_curves.png)
![Калибровочные кривые и Brier Score](assets/plots/12_calibration_curve.png)
![Глобальная значимость признаков SHAP](assets/plots/09_shap_summary.png)

---

## Быстрый старт (macOS / Linux / Windows)

### macOS и Linux
```bash
git clone https://github.com/Astagfiru/telco-customer-churn.git
cd telco-customer-churn
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Запуск веб-панели телеметрии в один клик:
chmod +x start_app.sh && ./start_app.sh
# или вручную:
python3 -m uvicorn app.server:app --reload
```

### Windows 11
```powershell
git clone https://github.com/Astagfiru/telco-customer-churn.git
cd telco-customer-churn
py -3.13 -m pip install -r requirements.txt

# Запуск веб-панели телеметрии в один клик:
.\start_app.bat
# или вручную:
py -3.13 -m uvicorn app.server:app --reload
```

После запуска откройте в браузере: `http://127.0.0.1:8000`
