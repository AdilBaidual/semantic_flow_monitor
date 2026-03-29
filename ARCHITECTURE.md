# Архитектура: Мониторинг смыслового информационного потока

## Обзор системы

Система предназначена для динамического мониторинга смыслового содержания Telegram-каналов. Она отвечает на два ключевых вопроса:

1. **О чём говорят?** → Тематический анализ (NMF)
2. **Как говорят?** → Анализ тональности (Logistic Regression)

---

## Компоненты системы

### 1. Data Ingestion (Загрузка данных)

**Файл:** `ingestion/telegram_loader.py`

**Функционал:**
- Подключение к Telegram через Telethon API
- Загрузка сообщений из публичных каналов
- Инкрементальная дозагрузка (только новые сообщения)
- Сохранение в CSV с метаданными

**Алгоритм дозагрузки:**
```
1. Проверить существование CSV для канала
2. Если CSV есть:
   - Найти максимальную дату в файле
   - Загрузить только сообщения новее этой даты
3. Если CSV нет:
   - Загрузить все сообщения за указанный период
4. Объединить и сохранить
```

**Ограничения Telegram API:**
- Лимит ~3000 сообщений за запрос
- Задержка между запросами для избежания бана
- Только публичные каналы без авторизации в канале

---

### 2. Preprocessing (Предобработка)

**Файл:** `preprocessing/text_processor.py`

**Этапы очистки:**
1. Удаление URL и ссылок
2. Удаление эмодзи
3. Удаление хэштегов и упоминаний (@username)
4. Удаление специальных символов
5. Приведение к нижнему регистру
6. Удаление лишних пробелов

**Лемматизация:**
```python
import pymorphy2
from razdel import tokenize

morph = pymorphy2.MorphAnalyzer()

def lemmatize(text):
    tokens = [t.text for t in tokenize(text)]
    lemmas = [morph.parse(t)[0].normal_form for t in tokens]
    return ' '.join(lemmas)
```

**Стоп-слова:**
- Используется расширенный список русских стоп-слов
- Добавляются частотные слова без смысловой нагрузки

---

### 3. Vectorization (Векторизация)

**Файл:** `vectorization/tfidf_vectorizer.py`

**TF-IDF конфигурация:**
```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),      # униграммы и биграммы
    min_df=5,                 # минимум в 5 документах
    max_df=0.85,              # не более 85% документов
    max_features=50000,       # топ-50k признаков
    sublinear_tf=True         # логарифмическое сглаживание TF
)
```

**Почему эти параметры:**
- `ngram_range=(1,2)` — захватывает устойчивые словосочетания
- `min_df=5` — отсекает редкие опечатки
- `max_df=0.85` — отсекает слишком частые слова
- `sublinear_tf=True` — уменьшает влияние многократных повторений

**Единый словарь:**
- Один TF-IDF векторизатор для всех каналов
- Обеспечивает сопоставимость анализа между каналами
- Переобучается при накоплении >20% новых уникальных слов

---

### 4. Topic Modeling (Тематический анализ)

**Файл:** `analysis/topic_model.py`

**Модель: Non-negative Matrix Factorization (NMF)**

NMF разлагает матрицу TF-IDF (V) на две неотрицательные матрицы:
- W — распределение документов по темам
- H — распределение слов по темам

```
V ≈ W × H

V: [n_docs × n_features]
W: [n_docs × n_topics]    # какие темы в документе
H: [n_topics × n_features] # какие слова в теме
```

**Автоподбор числа тем k:**

```python
def find_optimal_k(tfidf_matrix, k_range=(5, 15)):
    scores = []
    for k in range(k_range[0], k_range[1] + 1):
        nmf = NMF(n_components=k, init='nndsvda', max_iter=500)
        W = nmf.fit_transform(tfidf_matrix)
        H = nmf.components_

        # Coherence: насколько слова в теме семантически близки
        coherence = calculate_coherence(H, feature_names)

        # Stability: насколько темы похожи на предыдущую модель
        stability = calculate_stability(H, previous_H) if previous_H else 1.0

        score = 0.7 * coherence + 0.3 * stability
        scores.append((k, score))

    return max(scores, key=lambda x: x[1])[0]
```

**Coherence (согласованность):**
- Измеряет, насколько топ-слова темы встречаются вместе
- Высокий coherence = интерпретируемые темы

**Stability (стабильность):**
- Косинусное сходство между старыми и новыми темами
- Высокая стабильность = темы не "прыгают" между переобучениями

**Маппинг тем при переобучении:**

```python
from scipy.optimize import linear_sum_assignment

def map_topics(old_H, new_H):
    # Матрица косинусных сходств
    similarity = cosine_similarity(old_H, new_H)

    # Венгерский алгоритм для оптимального назначения
    row_ind, col_ind = linear_sum_assignment(-similarity)

    # Результат: old_topic_id -> new_topic_id
    return dict(zip(row_ind, col_ind))
```

**Триггеры переобучения:**

| Триггер | Условие | Причина |
|---------|---------|---------|
| Время | 14 дней с последнего обучения | Плановое обновление |
| Низкая уверенность | >20% сообщений с max(W_i) < 0.12 | Темы не покрывают контент |
| OOV слова | >10% слов не в словаре | Появились новые термины |
| Дрейф распределения | JS-дивергенция > 0.25 | Сильное изменение контента |

---

### 5. Sentiment Analysis (Анализ тональности)

**Файл:** `analysis/sentiment_model.py`

**Модель: Logistic Regression (мультиклассовая)**

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    multi_class='multinomial',  # мультиклассовая классификация
    solver='lbfgs',             # оптимизатор
    max_iter=1000,
    class_weight='balanced',    # балансировка классов
    C=1.0                       # регуляризация
)
```

**Метки классов:**
- `0` — Neutral (нейтральный)
- `1` — Positive (позитивный)
- `2` — Negative (негативный)

**Почему Logistic Regression:**
- Быстрое обучение и предсказание
- Выдаёт калиброванные вероятности
- Хорошо работает с TF-IDF признаками
- Интерпретируемые веса признаков

**Предсказание:**
```python
def predict_sentiment(texts):
    X = tfidf.transform(texts)
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    return {
        'labels': predictions,           # [0, 2, 1, ...]
        'prob_neutral': probabilities[:, 0],
        'prob_positive': probabilities[:, 1],
        'prob_negative': probabilities[:, 2]
    }
```

---

### 6. Aggregation (Агрегация)

**Файл:** `analysis/aggregator.py`

**Временные окна:**
- День (`D`) — детальный анализ
- Неделя (`W`) — обзорный анализ (по умолчанию)

**Агрегация тем:**
```python
def aggregate_topics_by_window(df, window='W'):
    # Группировка по временному окну
    grouped = df.groupby(pd.Grouper(key='datetime', freq=window))

    result = []
    for period, group in grouped:
        # Средние вероятности тем
        topic_shares = group['topic_probs'].apply(json.loads).mean()

        # Доминирующая тема
        top_topic = max(topic_shares.items(), key=lambda x: x[1])

        result.append({
            'period': period,
            'topic_shares': topic_shares,
            'top_topic_id': top_topic[0],
            'top_topic_weight': top_topic[1],
            'message_count': len(group)
        })

    return pd.DataFrame(result)
```

**Агрегация тональности:**
```python
def aggregate_sentiment_by_window(df, window='W'):
    grouped = df.groupby(pd.Grouper(key='datetime', freq=window))

    result = []
    for period, group in grouped:
        sentiment_counts = group['sentiment'].value_counts(normalize=True)

        result.append({
            'period': period,
            'neutral_ratio': sentiment_counts.get(0, 0),
            'positive_ratio': sentiment_counts.get(1, 0),
            'negative_ratio': sentiment_counts.get(2, 0),
            'avg_sentiment': group['sentiment'].mean(),  # "температура"
            'message_count': len(group)
        })

    return pd.DataFrame(result)
```

**Сравнение периодов (до/после события):**
```python
def compare_periods(df, event_date, days_before=7, days_after=7):
    before = df[(df['datetime'] >= event_date - timedelta(days=days_before)) &
                (df['datetime'] < event_date)]
    after = df[(df['datetime'] >= event_date) &
               (df['datetime'] < event_date + timedelta(days=days_after))]

    return {
        'before': {
            'sentiment': before['sentiment'].value_counts(normalize=True),
            'topics': before['topic_id'].value_counts(normalize=True)
        },
        'after': {
            'sentiment': after['sentiment'].value_counts(normalize=True),
            'topics': after['topic_id'].value_counts(normalize=True)
        },
        'delta_negative': after_neg - before_neg,
        'delta_topics': topic_shift_score
    }
```

---

### 7. Reporting (Отчёты)

**Файл:** `reporting/report_generator.py`

**Типы отчётов:**

1. **Недельный отчёт** (`weekly_report.html`)
   - Топ-темы недели
   - Распределение тональности
   - Ключевые посты

2. **Сравнение событий** (`event_comparison.html`)
   - До/после указанной даты
   - Изменение тем и тональности
   - Визуализация сдвига

3. **Сводный по каналу** (`channel_summary.html`)
   - Общая статистика
   - История изменений
   - Аномалии и тренды

**Генерация:**
```python
from jinja2 import Environment, FileSystemLoader
from weasyprint import HTML

def generate_report(report_type, data, output_format='html'):
    env = Environment(loader=FileSystemLoader('reporting/templates'))
    template = env.get_template(f'{report_type}.html')

    html_content = template.render(**data)

    if output_format == 'pdf':
        HTML(string=html_content).write_pdf(output_path)
    else:
        with open(output_path, 'w') as f:
            f.write(html_content)
```

---

### 8. UI (Пользовательский интерфейс)

**Фреймворк:** Streamlit

**Структура страниц:**

```
app.py (точка входа)
└── ui/pages/
    ├── 1_📊_Dashboard.py    # Главная панель
    ├── 2_📝_Topics.py       # Анализ тем
    ├── 3_😊_Sentiment.py    # Анализ тональности
    └── 4_📄_Reports.py      # Отчёты
```

**Dashboard:**
- Sidebar: выбор канала, даты
- Метрики: всего сообщений, период, последнее обновление
- Мини-графики: тренды за неделю

**Topics:**
- Line chart: доли тем по времени (Plotly)
- Таблица: топ-темы с ключевыми словами
- Drill-down: посты выбранной темы

**Sentiment:**
- Stacked area chart: neg/neu/pos
- Gauge: "эмоциональная температура"
- Таблица: экстремальные посты

**Reports:**
- Список файлов из `reports/`
- Форма генерации нового отчёта
- Предпросмотр и скачивание

---

## Поток данных

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER INPUT                                │
│   Channel: @technews_ru    Period: 2025-11-01 — 2025-12-19      │
└───────────────────────────────┬─────────────────────────────────┘
                                │
                                ▼
┌───────────────────────────────────────────────────────────────────┐
│                     TELEGRAM LOADER                                │
│   • Connect via Telethon                                          │
│   • Fetch messages (incremental)                                  │
│   • Save to data/technews_ru.csv                                  │
└───────────────────────────────┬───────────────────────────────────┘
                                │
                                ▼
┌───────────────────────────────────────────────────────────────────┐
│                     TEXT PROCESSOR                                 │
│   • Clean text (URLs, emojis, hashtags)                           │
│   • Lemmatize (pymorphy2)                                         │
│   • Update clean_text column                                      │
└───────────────────────────────┬───────────────────────────────────┘
                                │
                                ▼
┌───────────────────────────────────────────────────────────────────┐
│                     TF-IDF VECTORIZER                              │
│   • Transform clean_text → sparse matrix                          │
│   • Use shared vocabulary (models/tfidf.pkl)                      │
└───────────────────────────────┬───────────────────────────────────┘
                                │
                    ┌───────────┴───────────┐
                    │                       │
                    ▼                       ▼
┌─────────────────────────────┐ ┌─────────────────────────────┐
│       NMF TOPIC MODEL       │ │    SENTIMENT MODEL          │
│   • Per-channel model       │ │   • Shared LogReg           │
│   • Auto-select k           │ │   • Predict 0/1/2           │
│   • Map to previous topics  │ │   • Output probabilities    │
└─────────────┬───────────────┘ └─────────────┬───────────────┘
              │                               │
              └───────────────┬───────────────┘
                              │
                              ▼
┌───────────────────────────────────────────────────────────────────┐
│                        AGGREGATOR                                  │
│   • Group by time window (day/week)                               │
│   • Calculate topic shares, sentiment ratios                      │
│   • Detect anomalies and trends                                   │
└───────────────────────────────┬───────────────────────────────────┘
                                │
                    ┌───────────┴───────────┐
                    │                       │
                    ▼                       ▼
┌─────────────────────────────┐ ┌─────────────────────────────┐
│      STREAMLIT UI           │ │     REPORT GENERATOR        │
│   • Interactive dashboards  │ │   • HTML/PDF reports        │
│   • Charts (Plotly)         │ │   • Jinja2 templates        │
│   • Data tables             │ │   • WeasyPrint              │
└─────────────────────────────┘ └─────────────────────────────┘
```

---

## Метрики качества

### Тематическая модель (NMF)

| Метрика | Описание | Целевое значение |
|---------|----------|------------------|
| Coherence | Согласованность слов в теме | > 0.4 |
| Stability | Сходство с предыдущей моделью | > 0.7 |
| Topic diversity | Уникальность тем между собой | > 0.6 |
| Coverage | % сообщений с уверенной темой | > 80% |

### Модель тональности (LogReg)

| Метрика | Описание | Целевое значение |
|---------|----------|------------------|
| Accuracy | Общая точность | > 0.75 |
| Macro F1 | Средний F1 по классам | > 0.70 |
| Per-class F1 | F1 для каждого класса | > 0.65 |

---

## Оптимизации производительности

1. **Ленивая загрузка моделей**
   - Модели загружаются только при первом обращении
   - Кэширование через `@st.cache_resource`

2. **Инкрементальная обработка**
   - Обрабатываются только новые сообщения
   - TF-IDF трансформация без переобучения

3. **Пакетная обработка**
   - Предсказания батчами по 1000 сообщений
   - Уменьшает накладные расходы

4. **Сжатие данных**
   - Sparse matrices для TF-IDF
   - JSON сжатие для topic_probs

---

## Безопасность

1. **Telegram API credentials**
   - Хранятся в `.env` файле
   - Не коммитятся в репозиторий

2. **Rate limiting**
   - Задержки между запросами к Telegram
   - Обработка FloodWaitError

3. **Валидация входных данных**
   - Проверка формата канала
   - Ограничение периода загрузки

---

## Расширяемость

Система спроектирована для лёгкого добавления:

1. **Новых источников данных**
   - Абстрактный класс `DataLoader`
   - Реализации для Twitter, VK, RSS

2. **Новых моделей анализа**
   - Абстрактный класс `AnalysisModel`
   - Plug-and-play архитектура

3. **Новых типов отчётов**
   - Jinja2 шаблоны в `reporting/templates/`
   - Конфигурация через JSON
