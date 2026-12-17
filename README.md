# Прогнозирование оттока клиентов телекоммуникационной компании (Telco Customer Churn)

Комплексный проект по машинному обучению и прикладной аналитике: от разведочного анализа и защиты от утечек данных до бизнес-оптимизации порога классификации, SHAP-интерпретации, отчёта по ГОСТ, презентации и веб-панели телеметрии на FastAPI + HTML5 Canvas.

**Автор:** Кузьмин Виктор Васильевич, группа М-МИИ-26  
**Вуз:** Северо-Восточный федеральный университет им. М.К. Аммосова (СВФУ), ИМИ  
**Город / Год:** Якутск, 2026

---

## Структура репозитория

```text
telco/
├── app/
│   ├── index.html                  # 60-FPS Telemetry HUD (HTML5 Canvas + Vanilla JS, <200 строк)
│   └── server.py                   # FastAPI REST API (/predict, /meta, /health)
├── assets/
│   ├── deductor_ref/               # Извлечённые материалы из отчёта Deductor Studio (стр. 170–189)
│   └── plots/                      # Высокоразрешающие графики EDA, ROC/PR, ROI, SHAP и ошибок
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  # 7 043 строки × 21 столбец
├── docs/
│   ├── Telco_Churn_Report.docx     # Итоговый отчёт в шаблоне ГОСТ
│   └── Telco_Churn_Presentation.pptx # Презентация на 9 слайдов (5-минутный питч + заметки)
├── models/
│   ├── churn_pipeline.joblib       # Сериализованный leak-free ML-пайплайн
│   └── config.json                 # Метрики, порог ROI, параметры SHAP
├── src/
│   ├── __init__.py
│   ├── features.py                 # DomainFeatureEngineer + ColumnTransformer + рекомендации
│   └── train.py                    # Обучение, 5-Fold CV, SMOTE vs class_weight, графики, SHAP
├── telco_churn_prediction.ipynb    # Выполненный Jupyter Notebook с полным анализом
├── start_app.bat                   # Запуск веб-панели в один клик (Windows 11)
├── requirements.txt
└── README.md
```

---

## Преемственность с исследованием в Deductor Studio

Проект развивает предыдущую работу по этому же набору данных в low-code платформе **Deductor Studio** (белоящиковая аналитика):
- Экспертная формула в Deductor показала `Accuracy = 42,6%`, `Precision = 24,5%`, `Recall = 55,5%`.
- Дерево решений в Deductor выделило ключевые предикторы (`Contract`, `TotalCharges`, `MonthlyCharges`, `tenure`, `InternetService`).
- Переход на **Python + LightGBM + SHAP** удвоил точность прогнозирования при сохранении полной объяснимости каждого решения на уровне отдельного клиента.

---

## Результаты сравнения моделей (тестовая выборка, 20%)

| Модель | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (Dummy) | 0.7346 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2654 |
| Baseline (LogReg) | 0.7999 | 0.6554 | 0.5187 | 0.5791 | 0.8423 | 0.6378 |
| LogisticRegression (Tuned) | 0.7991 | 0.6512 | 0.5241 | 0.5807 | 0.8421 | 0.6390 |
| RandomForest (Tuned) | 0.7580 | 0.5293 | 0.7968 | 0.6361 | 0.8429 | 0.6503 |
| **LightGBM (Tuned, thr=0.50)** | **0.8027** | **0.6622** | 0.5241 | 0.5851 | **0.8465** | **0.6605** |
| **LightGBM (Tuned, ROI thr=0.20)** | 0.7147 | 0.4791 | **0.8583** | 0.6149 | **0.8465** | **0.6605** |

### Бизнес-ROI оптимизация порога
- Допущения: стоимость удержания = `$50` на клиента (`TP + FP`), ожидаемая сохранённая ценность при удержании (`LTV $500 × 50% конверсия`) = `$250` на `TP`.
- Оптимальный порог `0.20` (найден строго на out-of-fold кросс-валидации) увеличил чистую прибыль кампании на тесте с **`$34,200`** (при `0.50`) до **`$46,750`** (**+36,7%**).

![ROC и Precision-Recall кривые](assets/plots/06_roc_pr_curves.png)
![Глобальная значимость признаков SHAP](assets/plots/09_shap_summary.png)

---

## Интерактивная панель телеметрии (FastAPI + HTML5 Canvas HUD)

Веб-приложение в `app/` предоставляет:
- **Мгновенный инференс** (`POST /predict`) с разбивкой задержки по 5 этапам конвейера (`RAW INPUT -> FEATURE ENG -> SCALER/OHE -> ML INFERENCE -> SHAP & DECISION`);
- **3D-визуализацию пространства признаков** на HTML5 Canvas (60 FPS) с притяжением частицы клиента к полюсам `STAY` / `CHURN`;
- **Локальные SHAP-вклады** и автоматические рекомендации по удержанию на русском языке;
- **3 готовых профиля клиентов** (`[01] НОВЫЙ / ПОМЕСЯЧНО`, `[02] ЛОЯЛЬНЫЙ / 2 ГОДА`, `[03] ЗОНА РИСКА / ОПТОВОЛОКНО`).

---

## Установка и запуск (Windows 11)

```powershell
# 1. Клонировать репозиторий и перейти в папку проекта
git clone https://github.com/Astagfiru/telco-customer-churn.git
cd telco-customer-churn

# 2. Установить зависимости
py -3.13 -m pip install -r requirements.txt

# 3. (Опционально) Переобучить пайплайн и пересчитать графики
py -3.13 src/train.py

# 4. Открыть Jupyter Notebook
py -3.13 -m jupyter notebook telco_churn_prediction.ipynb

# 5. Запустить веб-сервер FastAPI Telemetry HUD (в один клик через start_app.bat или вручную)
.\start_app.bat
# или вручную:
py -3.13 -m uvicorn app.server:app --reload
```

После запуска откройте в браузере: `http://127.0.0.1:8000`
