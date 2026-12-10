# Кредитный скоринг Home Credit

ML-проект: предсказание вероятности дефолта клиента по данным Home Credit Default Risk (Kaggle). Сравнение моделей, feature engineering по 6 вспомогательным таблицам, интерпретация через SHAP, Streamlit-приложение для демонстрации.

## Результаты

| Модель | CV ROC-AUC (5 фолдов) |
|---|---|
| LogisticRegression | 0.6287 ± 0.0071 |
| RandomForest | 0.7545 ± 0.0028 |
| CatBoost | 0.7776 ± 0.0022 |
| **LightGBM (итоговая)** | **0.7800 ± 0.0018** |
| XGBoost | 0.7807 ± 0.0020 |

На отложенной выборке (20%, 61503 клиента): **ROC-AUC = 0.7829**, **PR-AUC = 0.2832** при доле дефолтов 8.07%. При пороге 15%: Recall = 46.69%, Precision = 26.42%.

Прирост от вспомогательных таблиц (CV ROC-AUC):

| Набор | Колонок | CV ROC-AUC |
|---|---|---|
| application_train (baseline) | 120 | 0.7554 ± 0.0018 |
| + bureau + bureau_balance | 156 | 0.7633 ± 0.0012 |
| + previous_application | 219 | 0.7710 ± 0.0024 |
| + POS_CASH_balance | 234 | 0.7741 ± 0.0021 |
| + credit_card_balance | 253 | 0.7772 ± 0.0020 |
| + installments_payments | 260 | **0.7800 ± 0.0018** |

Суммарный прирост: **+0.0246** к baseline.

## Данные

- *application_train.csv* - 307511 строк, 122 колонки, TARGET = 1 при дефолте (8.07%).
- 6 вспомогательных таблиц: *bureau*, *bureau_balance*, *previous_application*, *POS_CASH_balance*, *credit_card_balance*, *installments_payments*.

## Структура проекта

```
home_credit_scoring/
├── data/
│   ├── raw/                     # сырые CSV (не в git)
│   └── processed/               # обработанные датасеты (не в git)
├── notebooks/
│   ├── 01_eda.ipynb             # разведочный анализ
│   ├── 02_feature_engineering.ipynb  # агрегаты 6 таблиц
│   ├── 03_preprocessing.ipynb   # пайплайн (эксперимент)
│   ├── 04_models.ipynb          # сравнение моделей, CV, ROC/PR, SHAP
│   └── 05_feature_analysis.ipynb # дубли, мультиколлинеарность
├── src/
│   ├── config.py                # пути, константы, списки колонок
│   ├── preprocessing/           # sklearn-трансформеры + pipeline
│   ├── features/                # агрегаты 6 таблиц + _utils
│   └── models/                  # обучение, сохранение
├── models/                      # обученные модели (не в git)
├── app/
│   └── streamlit_app.py         # Streamlit-приложение
├── reports/
│   └── figures/                 # графики
├── tests/
├── requirements.txt
└── README.md
```

## Препроцессинг

*src/preprocessing/* - sklearn-совместимые трансформеры, собранные в *Pipeline*:

- *FeatureEngineer* - FLAG_NO_WORK, CREDIT_GOODS_DIFF;
- *NanReplacer* - замена выбросов на NaN;
- *NumericClipper*, *RareCategoryGrouper* - clip и объединение редких категорий;
- *Log1pTransformer* - логарифмирование дохода;
- *MissingIndicator* - 32 индикатора пропусков;
- *Imputer* - заполнение медианой/модой (OWN_CAR_AGE - среди владельцев);
- *ColumnDropper* - удаление 47 колонок;
- *NumericScaler* - RobustScaler для числовых;
- *Encoder* - ordinal + Y/N + one-hot;
- *ColumnNameCleaner* - очистка имен для LightGBM.

Все преобразования обучаются на train, применяются к valid - утечки нет.

**Воронка признаков:** 120 входных колонок *application_train* → 264 после мерджа агрегатов 6 таблиц → 266 после *FeatureEngineer* → 298 после *MissingIndicator* → 251 после *ColumnDropper* → 342 после *Encoder* (one-hot).  
Модель видит 342 колонки. 
*model_columns.joblib* хранит 260 входных имен до one-hot - их использует Streamlit для сборки *client_full* (т.к. 260 - это вход пайплайна).

## Feature engineering по вспомогательным таблицам

*src/features/* - по одной функции на таблицу:

- *build_bureau_features* - 36 колонок (статусы, типы, просрочка, суммы, аннуитет, пролонгации);
- *build_bureau_balance_features* - 4 (статус помесячно, max/sum/flag_5plus, is_missing);
- *build_previous_features* - 63 (статусы заявок, суммы, срок, причины отказа, типы, товары, комбинации);
- *build_pos_cash_features* - 15 (просрочка, дефолтная просрочка, остаток платежей, статусы);
- *build_credit_card_features* - 19 (просрочка, баланс, утилизация лимита, активность, статусы);
- *build_installments_features* - 7 (DPD, PAYMENT_DIFF).

Удалены 8 дублей (корреляция > 0.95): *CREDIT_DAY_OVERDUE_sum*, *AMT_CREDIT_SUM_DEBT_sum*, *AMT_APPLICATION_**, *credit_application_ratio*, *CNT_INSTALMENT_max*, *SK_DPD_sum*. Качество не изменилось (0.7803 → 0.7800, в пределах шума), std снизился.

## Итоговая модель

**LightGBM** (learning_rate=0.019, num_leaves=31, n_estimators=1000 с early stopping):

- CV ROC-AUC = 0.7800 ± 0.0018;
- на отложенной выборке ROC-AUC = 0.7829, PR-AUC = 0.2832;
- быстрее XGBoost, стабильнее (std ниже), сопоставимое качество.

Выбор LightGBM - скорость, меньше памяти, стабильность (std ниже, чем у XGBoost), качество не хуже (разница 0.0007 - в пределах шума).

## Интерпретация (SHAP)

**Глобальная SHAP-важность** (средний модуль вклада по 50 000 клиентам, 342 колонки). Топ-5: *EXT_SOURCE_2* (0.314), *EXT_SOURCE_3* (0.274), *EXT_SOURCE_1* (0.130), *CREDIT_GOODS_DIFF* (0.126), *CODE_GENDER_M* (0.111). Далее - *DAYS_EMPLOYED* (0.091), *previous_CNT_PAYMENT_max* (0.080), *NAME_EDUCATION_TYPE* (0.078), *pos_cash_NAME_CONTRACT_STATUS_Active* (0.077), *AMT_ANNUITY* (0.075).

Модель опирается на факторы: внешние рейтинги, возраст, стаж, параметры кредита и историю платежей. SHAP summary plot подтверждает направления: высокий *EXT_SOURCE_** снижает риск, молодость и короткий стаж - повышают.

*CODE_GENDER_M* на 5-м месте по SHAP (в split count был на 40-м) - признак технически сильный, но в кредитном скоринге ограничивается регуляторами как дискриминационный (ECOA / Regulation B), поэтому в демо-форму не включен.

## Streamlit-приложение

Демо-версия: оператор заполняет 9 полей на клиента → модель оценивает вероятность дефолта → под графиком - объяснение вклада каждого поля в процентных пунктах.
**Онлайн-демо:** https://homecreditscoring-bkvwvy2sxesvvhg2qhovpx.streamlit.app

**Форма (9 полей):** доход, сумма кредита, регулярный платеж, стоимость товара, дата рождения, дата последнего трудоустройства (или отметка «Не работает»), три внешних рейтинга *EXT_SOURCE_1/2/3* (с опцией «нет данных»).

**Выбор полей обоснован** глобальной SHAP-важностью: 4 из 9 полей в топ-5 (*EXT_SOURCE_2/3/1*, *CREDIT_GOODS_DIFF* через стоимость товара), еще 4 - в топ-15 (*DAYS_EMPLOYED*, *AMT_ANNUITY*, *DAYS_BIRTH*, *AMT_CREDIT*). *AMT_INCOME_TOTAL* вне топ-30 по SHAP, но оставлен как обязательный атрибут заявки. *CODE_GENDER_M* (5-е место по SHAP) исключен как запрещенное основание (ECOA / Regulation B). Слабые демографические признаки (*FLAG_OWN_CAR* - 21-е место, *CNT_CHILDREN*, *FLAG_OWN_REALTY*) не включены.

**Объяснение решения** - SHAP (*TreeExplainer*) по 9 введенным признакам. Вклад пересчитан из логитов в **процентные пункты вероятности** и показан горизонтальным барчартом с русскими подписями и реальными значениями полей (возраст в годах, доход в рублях, рейтинг 0-1). Красные бары повышают риск, синие - понижают. Под графиком - текстовое резюме: топ-3 «повышают риск» и топ-3 «снижают риск».

**Порог классификации** - слайдер 0-100%, по умолчанию порог 15% (выбран по precision/recall на кросс-валидации). Под вероятностью - сравнение с порогом в п.п. и решение: «Заявку можно одобрить» / «Заявку нужно отклонить».

**Ограничение:** агрегаты из 6 таблиц у нового клиента отсутствуют - *Imputer* заполняет медианой. Модель видит 342 колонки (260 входных до one-hot), но для клиента без истории агрегаты = медиана, поэтому в объяснении показываются только 9 введенных полей; вклад остальных 333 признаков считается нулевым относительно типичного клиента. В проде именно агрегаты дают основной прирост качества (+0.0246 ROC-AUC к baseline).

Запуск:

```bash
streamlit run app/streamlit_app.py
```

## Визуализация (reports/figures/)

**Распределение TARGET** — дисбаланс 8.07%:
![Распределение TARGET](reports/figures/target_distribution.png)

**Топ-15 числовых признаков по |corr| с TARGET:**
![Корреляция с TARGET](reports/figures/corr_with_target.png)

**KDE EXT_SOURCE_1/2/3 по TARGET:**
![KDE EXT_SOURCE](reports/figures/ext_source_kde.png)

**Профиль 6 таблиц (размер, глубина, разреженность):**
![Профиль таблиц](reports/figures/tables_profile.png)

**Воронка признаков (120 → 342):**
![Воронка признаков](reports/figures/preprocessing_funnel.png)

**Сравнение моделей с полосой ± std:**
![Сравнение моделей](reports/figures/models_comparison.png)

**Прирост ROC-AUC от добавления таблиц:**
![Прирост от таблиц](reports/figures/cumulative_gain.png)

**ROC-кривая:**

![ROC](reports/figures/roc_curve.png)

**Precision-Recall кривая:**

![PR](reports/figures/pr_curve.png)

**Матрица ошибок при пороге 15%:**

![Confusion matrix](reports/figures/confusion_matrix_15.png)

**Топ-30 по SHAP-важности:**
![SHAP важность](reports/figures/top30_shap_importance.png)

**SHAP summary (beeswarm):**
![SHAP summary](reports/figures/shap_summary.png)

## Тесты

```bash
pytest tests/ -v -s
```

- *test_pipeline.py* - пайплайн обучается и трансформирует данные;
- *test_model_artifacts.py* - артефакты согласованы (260 входных / 342 у модели / importance покрывает признаки);
- *test_streamlit_app.py* - форма отрисовывается, «Оценить» дает вероятность (Streamlit *AppTest*).

## Установка и запуск

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Обучение модели:

```python
from src.models.build import build_and_save_model
build_and_save_model()
```

Запуск Streamlit:

**Онлайн-демо:** https://homecreditscoring-bkvwvy2sxesvvhg2qhovpx.streamlit.app

Локальный запуск:

```bash
streamlit run app/streamlit_app.py
```

## Технологии

Python 3.12, pandas, numpy, scikit-learn, LightGBM, XGBoost, CatBoost, Streamlit, matplotlib, seaborn, shap.

## Ограничения

- Модель обучена на *application_train* (307511 строк). На других данных (другой банк, другой период) качество может отличаться.
- Streamlit-демо: агрегаты из 6 таблиц для нового клиента - медиана. Для клиента с историей нужны реальные агрегаты.
- Датасет Kaggle, не реальные данные банка. Для продакшна - валидация, мониторинг, переобучение.