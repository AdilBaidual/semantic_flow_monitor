# Техническая документация: Система мониторинга смыслового информационного потока

## Оглавление

1. [Обзор проекта и архитектура](#1-обзор-проекта-и-архитектура)
2. [Технологический стек](#2-технологический-стек)
3. [Модуль Telegram API](#3-модуль-telegram-api)
4. [Модуль предобработки текста](#4-модуль-предобработки-текста)
5. [ML модели](#5-ml-модели)
6. [Система мониторинга](#6-система-мониторинга)
7. [Управление процессами](#7-управление-процессами)
8. [Пользовательский интерфейс](#8-пользовательский-интерфейс)
9. [Форматы данных](#9-форматы-данных)
10. [Конфигурация](#10-конфигурация)

---

## 1. Обзор проекта и архитектура

### 1.1 Цели и задачи системы

**Система мониторинга смыслового информационного потока** — это информационно-аналитический инструментарий для отслеживания и анализа контента в Telegram-каналах. Система в динамике (по дням/неделям) анализирует:

- **Темы** — о чём говорят пользователи в разных каналах (тематическое моделирование)
- **Тональность сообщений** — нейтрально, позитивно или негативно (анализ тональности)
- **Динамику изменений** — отслеживание изменений смыслового фона во времени

### 1.2 Общая архитектура системы

```mermaid
flowchart TB
    subgraph TelegramAPI [Telegram API]
        TG[Telegram Servers]
    end

    subgraph DataIngestion [Data Ingestion Layer]
        TC[TelegramClient]
        AL[AsyncChannelListener]
        MQ[Message Queue]
    end

    subgraph Processing [Processing Layer]
        PP[Preprocessor]
        TF[TF-IDF Vectorizer]
    end

    subgraph MLModels [ML Models Layer]
        NMF[NMF Topic Model]
        LR[LogReg Sentiment]
    end

    subgraph Storage [Storage Layer]
        CSV[data.csv]
        PKL[Models .pkl]
        JSON[topics.json / state.json]
    end

    subgraph ProcessMgmt [Process Management]
        PM[ProcessManager]
        CM1[ChannelMonitor 1]
        CM2[ChannelMonitor 2]
        CMN[ChannelMonitor N]
    end

    subgraph UI [User Interface - Streamlit]
        DASH[Dashboard]
        TOP[Topics Page]
        SENT[Sentiment Page]
        MON[Monitoring Page]
    end

    TG -->|Telethon| TC
    TC --> AL
    AL -->|Real-time events| MQ
    MQ -->|Batch processing| PP
    PP --> TF
    TF --> NMF
    TF --> LR
    NMF --> CSV
    LR --> CSV
    NMF --> PKL
    LR --> PKL
    NMF --> JSON

    PM -->|subprocess| CM1
    PM -->|subprocess| CM2
    PM -->|subprocess| CMN

    CSV --> UI
    JSON --> UI
    PM --> MON
```

### 1.3 Структура файлов и папок проекта

```
semantic_flow_monitor/
│
├── app.py                      # Главная точка входа Streamlit приложения
├── auth_telegram.py            # Скрипт первичной авторизации в Telegram
├── config.py                   # Конфигурация системы (константы, пути, параметры)
├── requirements.txt            # Зависимости Python
├── README.md                   # Описание проекта
├── TECHNICAL_DOCS.md           # Техническая документация (этот файл)
│
├── .env                        # Переменные окружения (TG_API_ID, TG_API_HASH)
├── semantic_monitor.session    # Глобальная сессия Telegram (SQLite)
├── monitors_state.json         # Состояние всех запущенных мониторингов
│
├── core/                       # Ядро системы
│   ├── __init__.py
│   ├── telegram_client.py      # Клиент для работы с Telegram API
│   ├── preprocessor.py         # Модуль предобработки текста
│   ├── models.py               # ML модели (TF-IDF, Sentiment, NMF)
│   ├── monitor.py              # Основной модуль мониторинга канала
│   └── process_manager.py      # Менеджер процессов мониторинга
│
├── pages/                      # Страницы Streamlit UI
│   ├── 1_📊_Dashboard.py       # Главная панель с обзором
│   ├── 2_📝_Topics.py          # Анализ тем
│   ├── 3_😊_Sentiment.py       # Анализ тональности
│   └── 4_⚙️_Monitoring.py      # Управление мониторингами
│
├── channels/                   # Данные и модели по каналам
│   └── <channel_name>/         # Папка конкретного канала
│       ├── data.csv            # Сообщения с предсказаниями
│       ├── tfidf.pkl           # TF-IDF векторизатор
│       ├── sentiment.pkl       # Модель тональности
│       ├── nmf.pkl             # NMF модель тем
│       ├── topics.json         # Описание тем (top-words)
│       ├── state.json          # Состояние мониторинга
│       ├── session.session     # Копия сессии Telegram
│       └── monitor.log         # Логи процесса мониторинга
│
├── training_data/              # Данные для обучения
│   └── sentiment_dataset.csv   # Датасет для Sentiment модели
│
├── reports/                    # Сгенерированные отчёты
│
└── ui/                         # Дополнительные UI компоненты
    └── __init__.py
```

### 1.4 Описание директорий

| Директория | Назначение |
|------------|------------|
| `core/` | Ядро системы: работа с Telegram, предобработка, ML модели, мониторинг |
| `pages/` | Страницы Streamlit-приложения для пользовательского интерфейса |
| `channels/` | Изолированные данные и модели для каждого мониторируемого канала |
| `training_data/` | Обучающие датасеты для ML моделей |
| `reports/` | Сгенерированные HTML/PDF отчёты |

---

## 2. Технологический стек

### 2.1 Язык программирования

- **Python 3.11** — основной язык разработки
- Выбран за богатую экосистему ML/NLP библиотек и асинхронные возможности

### 2.2 Фреймворки и библиотеки

#### Web UI
| Библиотека | Версия | Назначение |
|------------|--------|------------|
| `streamlit` | >=1.28.0 | Фреймворк для создания веб-интерфейса |

#### Telegram API
| Библиотека | Версия | Назначение |
|------------|--------|------------|
| `telethon` | >=1.24.0 | Асинхронный клиент Telegram MTProto API |

#### Обработка данных
| Библиотека | Версия | Назначение |
|------------|--------|------------|
| `pandas` | >=2.0.0 | Работа с табличными данными (DataFrame) |
| `numpy` | >=1.24.0, <2.0.0 | Численные вычисления, массивы |

#### NLP - Предобработка текста
| Библиотека | Версия | Назначение |
|------------|--------|------------|
| `pymorphy3` | >=1.0.0 | Морфологический анализатор русского языка |
| `razdel` | >=0.5.0 | Токенизация русского текста |
| `nltk` | >=3.8.0 | Стоп-слова и NLP утилиты |
| `clean-text[gpl]` | >=0.6.0 | Очистка текста (URL, emoji, пунктуация) |

#### ML модели
| Библиотека | Версия | Назначение |
|------------|--------|------------|
| `scikit-learn` | >=1.3.0 | TF-IDF, LogisticRegression, NMF |

#### Визуализация
| Библиотека | Версия | Назначение |
|------------|--------|------------|
| `plotly` | >=5.18.0 | Интерактивные графики |
| `matplotlib` | >=3.7.0 | Статические графики |

#### Утилиты
| Библиотека | Версия | Назначение |
|------------|--------|------------|
| `python-dotenv` | >=1.0.0 | Загрузка переменных окружения из .env |
| `joblib` | >=1.3.0 | Сериализация ML моделей |
| `jinja2` | >=3.1.0 | Шаблонизатор для отчётов |
| `aiofiles` | >=23.0.0 | Асинхронная работа с файлами |

### 2.3 Форматы данных

| Формат | Применение | Особенности |
|--------|------------|-------------|
| **CSV** | Хранение сообщений (`data.csv`) | Табличный формат, читается pandas |
| **JSON** | Метаданные (`topics.json`, `state.json`) | Человекочитаемый, вложенные структуры |
| **PKL (Pickle)** | Сериализация ML моделей | Бинарный формат joblib, быстрая загрузка |
| **SQLite** | Сессии Telegram (`*.session`) | Хранение авторизационных данных Telethon |

---

## 3. Модуль Telegram API

### 3.1 Описание Telethon

**Telethon** — это асинхронная Python-библиотека для работы с Telegram MTProto API. В отличие от Bot API, MTProto позволяет:
- Авторизоваться как обычный пользователь
- Читать сообщения из публичных каналов без бота
- Подписываться на события в реальном времени

### 3.2 Механизм сессий

**Сессия Telegram** — это SQLite-файл (`*.session`), содержащий:
- Авторизационные ключи (auth_key)
- DC (Data Center) информацию
- Кэш сущностей (каналы, пользователи)

**Важно:** Один файл сессии не может использоваться несколькими процессами одновременно (ошибка `database is locked`). Поэтому система копирует глобальную сессию в папку каждого канала.

### 3.3 Диаграмма потока данных Telegram

```mermaid
sequenceDiagram
    participant User as Пользователь
    participant Auth as auth_telegram.py
    participant TG as Telegram API
    participant Session as session.session
    participant Monitor as ChannelMonitor
    participant Queue as Message Queue

    User->>Auth: Запуск авторизации
    Auth->>TG: Запрос кода подтверждения
    TG-->>User: SMS/Telegram код
    User->>Auth: Ввод кода
    Auth->>Session: Сохранение auth_key

    Note over Monitor: Запуск мониторинга
    Monitor->>Session: Копирование сессии
    Monitor->>TG: Подключение (start)
    Monitor->>TG: Подписка на NewMessage

    loop Real-time события
        TG-->>Monitor: NewMessage event
        Monitor->>Queue: Добавление в очередь
    end

    loop Каждые 60 сек
        Monitor->>Queue: Получение батча
        Queue-->>Monitor: Список сообщений
        Monitor->>Monitor: Обработка и сохранение
    end
```

### 3.4 Файл: `core/telegram_client.py`

#### Класс `TelegramLoader`

Основной класс для загрузки сообщений из Telegram каналов.

```python
class TelegramLoader:
    """Загрузчик сообщений из Telegram каналов"""

    def __init__(self, session_path: str = None):
        """
        Инициализация загрузчика.

        Args:
            session_path: Путь к файлу сессии Telegram.
                          Если None, используется глобальная сессия TG_SESSION_NAME.

        Атрибуты:
            client: TelegramClient — экземпляр клиента Telethon
            _connected: bool — флаг состояния подключения
        """

    async def connect(self) -> None:
        """
        Подключение к Telegram.
        Вызывает client.start() если ещё не подключен.
        """

    async def disconnect(self) -> None:
        """
        Отключение от Telegram.
        Вызывает client.disconnect() если подключен.
        """

    async def validate_channel(self, channel: str) -> dict:
        """
        Проверка существования и доступности канала.

        Args:
            channel: Username канала (@channel или channel)

        Returns:
            dict: {
                "valid": bool,        # Канал доступен
                "title": str | None,  # Название канала
                "username": str | None,
                "error": str | None   # Текст ошибки если valid=False
            }

        Возможные ошибки:
            - UsernameNotOccupiedError: Канал не найден
            - ChannelPrivateError: Канал приватный
        """

    async def fetch_initial_messages(
        self,
        channel: str,
        limit: int = 1000
    ) -> List[dict]:
        """
        Загрузка начальных сообщений при добавлении канала.

        Args:
            channel: Username канала
            limit: Максимальное количество сообщений (по умолчанию 1000)

        Returns:
            List[dict]: Список сообщений в формате:
                {
                    "id": int,           # ID сообщения
                    "datetime": str,     # ISO формат даты
                    "channel": str,      # Username канала
                    "text": str,         # Текст сообщения
                    "views": int,        # Количество просмотров
                    "forwards": int      # Количество пересылок
                }

        Обработка FloodWait:
            При получении FloodWaitError ожидает указанное время
            и продолжает загрузку рекурсивно.
        """

    async def fetch_messages_since(
        self,
        channel: str,
        since_id: int,
        limit: int = 500
    ) -> List[dict]:
        """
        Загрузка новых сообщений после указанного ID.

        Args:
            channel: Username канала
            since_id: ID последнего известного сообщения
            limit: Максимум сообщений за раз

        Returns:
            List[dict]: Список новых сообщений
        """

    async def start_listening(
        self,
        channel: str,
        callback: Callable[[dict], None]
    ) -> None:
        """
        Запуск real-time слушателя новых сообщений.

        Args:
            channel: Username канала
            callback: Функция обратного вызова, принимает dict сообщения

        Note:
            Блокирующий метод, использует client.run_until_disconnected()
        """

    def _message_to_dict(self, message: Message, channel: str) -> dict:
        """
        Конвертация Telegram Message в словарь.

        Args:
            message: Объект telethon.tl.types.Message
            channel: Username канала

        Returns:
            dict: Словарь с полями id, datetime, channel, text, views, forwards
        """
```

#### Класс `AsyncChannelListener`

Асинхронный слушатель с очередью сообщений для гибридного подхода.

```python
class AsyncChannelListener:
    """
    Асинхронный слушатель канала с очередью сообщений.
    Реализует гибридный подход: real-time события + батчевая обработка.
    """

    def __init__(self, channel: str, session_path: str):
        """
        Args:
            channel: Username канала
            session_path: Путь к файлу сессии

        Атрибуты:
            loader: TelegramLoader — загрузчик сообщений
            message_queue: asyncio.Queue — очередь сообщений
            _running: bool — флаг работы слушателя
        """

    async def start(self) -> None:
        """
        Запуск слушателя.
        Регистрирует обработчик события NewMessage.
        """

    async def stop(self) -> None:
        """
        Остановка слушателя.
        Устанавливает _running=False и отключается от Telegram.
        """

    async def get_batch(self, timeout: float = 1.0) -> List[dict]:
        """
        Получение всех накопленных сообщений из очереди.

        Args:
            timeout: Время ожидания первого сообщения (сек)

        Returns:
            List[dict]: Список сообщений (может быть пустым)
        """

    @property
    def queue_size(self) -> int:
        """Текущий размер очереди сообщений"""
```

---

## 4. Модуль предобработки текста

### 4.1 Пайплайн предобработки

```mermaid
flowchart LR
    A[Сырой текст] --> B[clean_text]
    B --> C[lemmatize]
    C --> D[Чистый текст]

    subgraph clean_text [Очистка - clean-text]
        B1[Lowercase]
        B2[Удаление URL]
        B3[Удаление email]
        B4[Удаление телефонов]
        B5[Удаление чисел]
        B6[Удаление emoji]
        B7[Удаление пунктуации]
    end

    subgraph lemmatize [Лемматизация]
        C1[Токенизация - razdel]
        C2[Морфоанализ - pymorphy3]
        C3[Удаление стоп-слов - NLTK]
    end
```

### 4.2 Компоненты предобработки

#### Очистка текста (clean-text)

Библиотека `clean-text` выполняет комплексную очистку:

| Параметр | Значение | Эффект |
|----------|----------|--------|
| `lower` | True | Приведение к нижнему регистру |
| `to_ascii` | **False** | Сохранение кириллицы (важно!) |
| `no_urls` | True | Удаление URL-адресов |
| `no_emails` | True | Удаление email |
| `no_phone_numbers` | True | Удаление телефонов |
| `no_numbers` | True | Удаление чисел |
| `no_digits` | True | Удаление цифр |
| `no_currency_symbols` | True | Удаление символов валют |
| `no_punct` | True | Удаление пунктуации |
| `no_emoji` | True | Удаление эмодзи |
| `lang` | "ru" | Русский язык |

**Важно:** Параметр `to_ascii=False` критичен для русского языка — без него кириллица транслитерируется в латиницу.

#### Лемматизация (pymorphy3 + razdel)

1. **Токенизация** — `razdel.tokenize()` разбивает текст на токены с учётом особенностей русского языка
2. **Морфологический анализ** — `pymorphy3.MorphAnalyzer().parse()` определяет начальную форму слова
3. **Фильтрация** — удаление коротких токенов (< 2 символов) и стоп-слов

#### Стоп-слова (NLTK)

Базовый список из `nltk.corpus.stopwords.words('russian')` расширен дополнительными частотными словами.

### 4.3 Файл: `core/preprocessor.py`

```python
# Глобальные объекты
morph = pymorphy3.MorphAnalyzer()  # Морфологический анализатор
STOP_WORDS = set(stopwords.words('russian'))  # Стоп-слова NLTK

def clean_text(text: str) -> str:
    """
    Очистка текста с помощью библиотеки clean-text.

    Удаляет: URL, email, телефоны, эмодзи, пунктуацию, числа.
    Приводит к нижнему регистру.
    Сохраняет кириллицу (to_ascii=False).

    Args:
        text: Исходный текст

    Returns:
        str: Очищенный текст

    Example:
        >>> clean_text("Привет! Ссылка: https://t.me/channel 📱")
        "привет ссылка"
    """

def lemmatize(text: str) -> str:
    """
    Лемматизация текста (приведение к начальной форме).

    Этапы:
        1. Токенизация через razdel
        2. Фильтрация коротких токенов (< 2 символов)
        3. Фильтрация стоп-слов
        4. Морфологический анализ через pymorphy3
        5. Извлечение нормальной формы (normal_form)

    Args:
        text: Очищенный текст

    Returns:
        str: Лемматизированный текст (слова через пробел)

    Example:
        >>> lemmatize("российские новости показывают")
        "российский новость показывать"
    """

def preprocess_text(text: str) -> str:
    """
    Полная предобработка: очистка + лемматизация.

    Args:
        text: Исходный текст

    Returns:
        str: Предобработанный текст
    """

def preprocess_batch(texts: List[str]) -> List[str]:
    """
    Батчевая предобработка списка текстов.

    Args:
        texts: Список исходных текстов

    Returns:
        List[str]: Список предобработанных текстов
    """

def get_word_count(text: str) -> int:
    """
    Количество слов в тексте.

    Args:
        text: Текст

    Returns:
        int: Количество слов
    """

def calculate_oov_ratio(texts: List[str], vocabulary: set) -> float:
    """
    Расчёт доли OOV (Out-of-Vocabulary) слов.

    Используется для определения необходимости переобучения моделей.

    Args:
        texts: Список текстов
        vocabulary: Словарь известных слов (из TF-IDF)

    Returns:
        float: Доля OOV слов (0.0 - 1.0)

    Example:
        >>> calculate_oov_ratio(["новое слово"], {"старое"})
        1.0  # Все слова неизвестны
    """
```

---

## 5. ML модели

### 5.1 Обзор моделей

Система использует три типа ML моделей, каждая из которых изолирована для каждого канала:

| Модель | Библиотека | Назначение |
|--------|------------|------------|
| TF-IDF Vectorizer | sklearn.feature_extraction.text | Преобразование текста в числовые векторы |
| Logistic Regression | sklearn.linear_model | Классификация тональности (0/1/2) |
| NMF | sklearn.decomposition | Тематическое моделирование |

### 5.2 Диаграмма обучения и предсказания

```mermaid
flowchart TB
    subgraph Training [Обучение моделей]
        T1[Тексты канала] --> T2[preprocess_batch]
        T2 --> T3[TF-IDF fit]
        T3 --> T4[TF-IDF Matrix]

        T4 --> T5[NMF fit]
        T5 --> T6[nmf.pkl]
        T5 --> T7[topics.json]

        SD[sentiment_dataset.csv] --> SD1[preprocess]
        SD1 --> SD2[TF-IDF transform]
        SD2 --> SD3[LogReg fit]
        SD3 --> SD4[sentiment.pkl]

        T3 --> T8[tfidf.pkl]
    end

    subgraph Prediction [Предсказание]
        P1[Новый текст] --> P2[preprocess_text]
        P2 --> P3[TF-IDF transform]
        P3 --> P4[LogReg predict]
        P3 --> P5[NMF transform]
        P4 --> P6[sentiment: 0/1/2]
        P5 --> P7[topic_id, topic_probs]
    end
```

### 5.3 TF-IDF Векторизация

#### Теоретические основы

**TF-IDF (Term Frequency - Inverse Document Frequency)** — метод преобразования текста в числовой вектор, учитывающий важность слова в документе относительно коллекции.

Формула:
```
TF-IDF(t, d, D) = TF(t, d) × IDF(t, D)

где:
- TF(t, d) = количество вхождений термина t в документ d
- IDF(t, D) = log(N / df(t)) + 1
- N = общее количество документов
- df(t) = количество документов, содержащих термин t
```

При `sublinear_tf=True` используется логарифмическое сглаживание:
```
TF(t, d) = 1 + log(raw_count)
```

#### Параметры конфигурации

| Параметр | Значение | Описание |
|----------|----------|----------|
| `ngram_range` | (1, 2) | Униграммы и биграммы |
| `min_df` | 3 | Минимальная частота документов |
| `max_df` | 0.9 | Максимальная доля документов (90%) |
| `max_features` | 10000 | Максимальный размер словаря |

### 5.4 Анализ тональности (Sentiment Analysis)

#### Модель: Logistic Regression

**Логистическая регрессия** — алгоритм классификации, предсказывающий вероятность принадлежности к классу.

Функция активации (сигмоида для бинарного случая):
```
P(y=1|x) = 1 / (1 + exp(-z))
где z = w·x + b
```

Для многоклассовой классификации (3 класса) используется softmax:
```
P(y=k|x) = exp(z_k) / Σ exp(z_j)
```

#### Параметры модели

| Параметр | Значение | Описание |
|----------|----------|----------|
| `solver` | 'lbfgs' | Оптимизатор L-BFGS |
| `max_iter` | 1000 | Максимум итераций |
| `class_weight` | 'balanced' | Балансировка классов |
| `random_state` | 42 | Фиксация случайности |

#### Метки тональности

| Код | Название | Описание |
|----|----------|----------|
| 0 | Neutral | Нейтральная тональность |
| 1 | Positive | Позитивная тональность |
| 2 | Negative | Негативная тональность |

#### Обучающий датасет

Модель обучается на внешнем датасете `training_data/sentiment_dataset.csv`:
- Колонки: `text`, `label`, `src`
- Метки: 0, 1, 2 (соответствуют Neutral, Positive, Negative)

### 5.5 Тематическое моделирование (NMF)

#### Модель: Non-negative Matrix Factorization

**NMF** — алгоритм матричной факторизации, раскладывающий матрицу V на произведение двух неотрицательных матриц W и H:

```
V ≈ W × H

где:
- V (n × m) — TF-IDF матрица документов
- W (n × k) — матрица документ-тема (topic_probs)
- H (k × m) — матрица тема-слово (components_)
- k — количество тем
```

Неотрицательность обеспечивает интерпретируемость: компоненты тем содержат только положительные веса слов.

#### Параметры модели

| Параметр | Значение | Описание |
|----------|----------|----------|
| `n_components` | auto (5-15) | Количество тем (подбирается) |
| `init` | 'nndsvda' | Инициализация через SVD |
| `max_iter` | 300 | Максимум итераций |
| `random_state` | 42 | Фиксация случайности |

#### Автоподбор количества тем (k)

Система автоматически подбирает оптимальное k в диапазоне [NMF_K_MIN, NMF_K_MAX]:

```python
for k in range(k_min, k_max + 1):
    nmf = NMF(n_components=k, ...)
    W = nmf.fit_transform(tfidf_matrix)

    reconstruction_err = nmf.reconstruction_err_
    score = -reconstruction_err - 0.01 * k  # Штраф за сложность

    if score > best_score:
        best_k = k
```

Критерий: минимизация ошибки реконструкции с регуляризацией по сложности модели.

#### Извлечение тем

Для каждой темы извлекаются топ-N слов с наибольшими весами:

```python
for topic_idx, topic_weights in enumerate(nmf.components_):
    top_indices = topic_weights.argsort()[:-10-1:-1]
    top_words = [feature_names[i] for i in top_indices]
```

### 5.6 Файл: `core/models.py`

```python
class ChannelModels:
    """
    Контейнер ML моделей для одного канала.
    Каждый канал имеет свои изолированные модели.
    """

    def __init__(self, channel_name: str):
        """
        Инициализация контейнера моделей.

        Args:
            channel_name: Имя канала (без @)

        Атрибуты:
            channel_name: str — имя канала
            tfidf_path: str — путь к tfidf.pkl
            sentiment_path: str — путь к sentiment.pkl
            nmf_path: str — путь к nmf.pkl
            topics_path: str — путь к topics.json
            _tfidf: TfidfVectorizer | None — TF-IDF модель
            _sentiment: LogisticRegression | None — Sentiment модель
            _nmf: NMF | None — NMF модель
            _topics_info: dict | None — информация о темах
            last_nmf_train_date: datetime | None — дата последнего обучения NMF
            nmf_k: int — текущее количество тем
        """

    # === ЗАГРУЗКА / СОХРАНЕНИЕ ===

    def load_all(self) -> bool:
        """
        Загрузка всех моделей с диска.

        Returns:
            bool: True если успешно загружены

        Загружает:
            - tfidf.pkl через joblib
            - sentiment.pkl через joblib
            - nmf.pkl через joblib
            - topics.json как JSON
        """

    def save_all(self) -> None:
        """
        Сохранение всех моделей на диск.

        Создаёт директорию канала если не существует.
        Сохраняет все модели через joblib и JSON.
        """

    def models_exist(self) -> bool:
        """
        Проверка существования всех моделей.

        Returns:
            bool: True если существуют tfidf.pkl, sentiment.pkl, nmf.pkl
        """

    # === ОБУЧЕНИЕ ===

    def train_all(self, texts: List[str], clean_texts: List[str] = None) -> None:
        """
        Обучение всех моделей на начальных данных канала.

        Args:
            texts: Оригинальные тексты сообщений
            clean_texts: Предобработанные тексты (если уже есть)

        Raises:
            ValueError: Если текстов меньше 10

        Порядок обучения:
            1. TF-IDF на текстах канала
            2. Sentiment на внешнем датасете (с TF-IDF канала)
            3. NMF на текстах канала
        """

    def _train_tfidf(self, clean_texts: List[str]) -> None:
        """
        Обучение TF-IDF векторизатора.

        Args:
            clean_texts: Предобработанные тексты

        Параметры из config:
            - TFIDF_NGRAM_RANGE: (1, 2)
            - TFIDF_MIN_DF: 3
            - TFIDF_MAX_DF: 0.9
            - TFIDF_MAX_FEATURES: 10000
        """

    def _train_sentiment(self) -> None:
        """
        Обучение Sentiment модели на внешнем датасете.

        Загружает SENTIMENT_DATASET_PATH, предобрабатывает тексты,
        трансформирует через TF-IDF канала, обучает LogisticRegression.

        Raises:
            FileNotFoundError: Если датасет не найден
        """

    def _train_nmf(self, clean_texts: List[str]) -> None:
        """
        Обучение NMF с автоподбором числа тем.

        Args:
            clean_texts: Предобработанные тексты

        Вызывает _find_optimal_k для подбора k,
        обучает NMF, извлекает информацию о темах.
        """

    def _find_optimal_k(self, tfidf_matrix) -> int:
        """
        Подбор оптимального числа тем k.

        Args:
            tfidf_matrix: TF-IDF матрица

        Returns:
            int: Оптимальное k

        Алгоритм:
            Перебор k от NMF_K_MIN до NMF_K_MAX,
            выбор k с минимальной ошибкой реконструкции
            с штрафом за сложность.
        """

    def _extract_topics_info(self) -> Dict:
        """
        Извлечение информации о темах (топ-слова).

        Returns:
            dict: {
                "topics": [
                    {"id": int, "top_words": List[str], "label": str},
                    ...
                ],
                "last_train_date": str (ISO),
                "n_topics": int
            }
        """

    # === ПРЕДСКАЗАНИЕ ===

    def predict(self, texts: List[str]) -> Dict:
        """
        Предсказание тональности и тем для текстов.

        Args:
            texts: Список оригинальных текстов

        Returns:
            dict: {
                "clean_texts": List[str],      # Предобработанные тексты
                "sentiment": List[int],        # Метки тональности [0,1,2]
                "sentiment_probs": List[List[float]],  # Вероятности [[p0,p1,p2], ...]
                "topic_ids": List[int],        # ID тем
                "topic_probs": List[List[float]],      # Распределение по темам
                "max_topic_probs": List[float] # Максимальная уверенность темы
            }
        """

    # === ПЕРЕОБУЧЕНИЕ ===

    def retrain_nmf(self, clean_texts: List[str]) -> None:
        """
        Переобучение NMF модели на новых данных.

        Args:
            clean_texts: Все предобработанные тексты канала

        Note:
            Требует минимум 50 текстов.
            Сохраняет маппинг старых тем на новые.
        """

    def _map_topics(self, old_H: np.ndarray, new_H: np.ndarray) -> None:
        """
        Маппинг старых тем на новые по косинусному сходству.

        Args:
            old_H: Старая матрица тема-слово
            new_H: Новая матрица тема-слово

        Сохраняет mapping в self._topics_info['topic_mapping']
        """

    # === УТИЛИТЫ ===

    def get_vocabulary(self) -> set:
        """
        Получение словаря TF-IDF.

        Returns:
            set: Множество слов словаря
        """

    def get_topics_info(self) -> Dict:
        """
        Получение информации о темах.

        Returns:
            dict: Структура с темами и метаданными
        """

    def get_topic_label(self, topic_id: int) -> str:
        """
        Получение метки темы по ID.

        Args:
            topic_id: Идентификатор темы

        Returns:
            str: Метка вида "Тема N: слово1, слово2, слово3"
        """
```

---

## 6. Система мониторинга

### 6.1 Гибридный подход

Система использует **гибридный подход** к мониторингу, сочетающий преимущества real-time событий и батчевой обработки:

| Подход | Реализация | Преимущества |
|--------|------------|--------------|
| **Real-time** | Подписка на события NewMessage через Telethon | Мгновенное получение новых сообщений |
| **Batch** | Обработка очереди каждые N секунд | Эффективное использование ML моделей |

### 6.2 Диаграмма работы мониторинга

```mermaid
flowchart TB
    subgraph Init [Инициализация канала]
        I1[Создание папки канала]
        I2[Копирование сессии]
        I3[Валидация канала]
        I4[Загрузка 1000 сообщений]
        I5[Предобработка]
        I6[Обучение моделей]
        I7[Сохранение data.csv]

        I1 --> I2 --> I3 --> I4 --> I5 --> I6 --> I7
    end

    subgraph Monitoring [Цикл мониторинга]
        M1[Подключение к Telegram]
        M2[Регистрация обработчика NewMessage]

        subgraph Parallel [Параллельные задачи]
            direction TB
            L[_listen_events]
            B[_batch_processor]
        end

        M1 --> M2 --> Parallel

        L -->|Новое сообщение| Q[message_queue]

        B -->|Каждые 60 сек| Q
        Q --> P[_process_batch]
        P --> CSV[data.csv]
        P --> Check{Нужно переобучение?}
        Check -->|Да| R[retrain_nmf]
        Check -->|Нет| B
        R --> B
    end
```

### 6.3 Очередь сообщений

**`message_queue`** — `collections.deque`, используемая для накопления сообщений между батчами:

```python
# При получении нового сообщения (real-time)
self.message_queue.append(msg)

# При обработке батча
batch = []
while self.message_queue:
    batch.append(self.message_queue.popleft())
```

### 6.4 Триггеры переобучения NMF

Система автоматически определяет необходимость переобучения NMF по трём триггерам:

| Триггер | Порог | Описание |
|---------|-------|----------|
| **Время** | 14 дней | Плановое переобучение каждые NMF_RETRAIN_DAYS |
| **Низкая уверенность** | >20% сообщений с max(topic_prob) < 0.12 | Модель плохо классифицирует |
| **OOV слова** | >15% неизвестных слов | Появилась новая лексика |

### 6.5 Файл: `core/monitor.py`

```python
class ChannelMonitor:
    """
    Мониторинг одного Telegram канала.

    Функции:
        - Загрузка начальных данных при создании
        - Real-time слушатель новых сообщений
        - Батчевая обработка каждые N секунд
        - Автоматическое переобучение NMF по триггерам
    """

    def __init__(
        self,
        channel_name: str,
        process_interval: int = 60
    ):
        """
        Args:
            channel_name: Username канала (с @ или без)
            process_interval: Интервал обработки батча (сек)

        Атрибуты:
            channel_name: str — имя канала (без @)
            process_interval: int — интервал обработки
            channel_dir: str — путь к папке канала
            data_path: str — путь к data.csv
            state_path: str — путь к state.json
            loader: TelegramLoader — клиент Telegram
            models: ChannelModels — ML модели
            message_queue: deque — очередь сообщений
            _running: bool — флаг работы
            last_message_id: int — ID последнего сообщения
            total_processed: int — всего обработано
            low_confidence_count: int — счётчик низкоуверенных
            stats: dict — статистика мониторинга
        """

    def _setup_session(self) -> None:
        """
        Копирование глобальной сессии Telegram в папку канала.

        Необходимо для изоляции процессов — каждый процесс
        использует свою копию session файла.
        """

    # === ИНИЦИАЛИЗАЦИЯ ===

    async def initialize(self) -> bool:
        """
        Инициализация канала при первом добавлении.

        Этапы:
            1. Создание папки канала
            2. Валидация канала через Telegram API
            3. Загрузка последних INITIAL_MESSAGES_LIMIT сообщений
            4. Предобработка текстов
            5. Обучение моделей (TF-IDF, Sentiment, NMF)
            6. Предсказание для всех сообщений
            7. Сохранение data.csv

        Returns:
            bool: True если успешно инициализирован
        """

    # === ОСНОВНОЙ ЦИКЛ ===

    async def start(self) -> None:
        """
        Запуск мониторинга.

        Загружает модели, восстанавливает состояние,
        запускает параллельно _listen_events и _batch_processor.
        """

    async def stop(self) -> None:
        """
        Остановка мониторинга.

        Устанавливает _running=False, отключается от Telegram,
        сохраняет состояние.
        """

    async def _listen_events(self) -> None:
        """
        Real-time слушатель новых сообщений.

        Регистрирует обработчик события NewMessage,
        добавляет сообщения в message_queue.
        """

    async def _batch_processor(self) -> None:
        """
        Батчевая обработка очереди каждые N секунд.

        Забирает все сообщения из очереди,
        вызывает _process_batch,
        проверяет триггеры переобучения.
        """

    async def _process_batch(self, messages: List[dict]) -> None:
        """
        Обработка батча сообщений.

        Args:
            messages: Список сообщений из очереди

        Этапы:
            1. Извлечение текстов
            2. Предсказание через models.predict()
            3. Формирование DataFrame
            4. Добавление к существующим данным
            5. Сохранение data.csv
            6. Обновление статистики
        """

    # === ПЕРЕОБУЧЕНИЕ ===

    def _should_retrain_nmf(self) -> bool:
        """
        Проверка триггеров переобучения NMF.

        Returns:
            bool: True если нужно переобучить

        Триггеры:
            1. Прошло >= NMF_RETRAIN_DAYS дней
            2. Доля низкоуверенных > NMF_LOW_CONFIDENCE_RATIO
            3. Доля OOV слов > NMF_OOV_THRESHOLD
        """

    async def _retrain_nmf(self) -> None:
        """
        Переобучение NMF модели.

        Загружает данные из data.csv,
        фильтрует последние 60 дней,
        вызывает models.retrain_nmf(),
        сбрасывает счётчики.
        """

    # === СОСТОЯНИЕ ===

    def _save_state(self) -> None:
        """
        Сохранение состояния мониторинга в state.json.

        Структура:
            {
                "channel_name": str,
                "last_message_id": int,
                "total_processed": int,
                "low_confidence_count": int,
                "stats": {...},
                "updated_at": str (ISO)
            }
        """

    def _load_state(self) -> None:
        """
        Загрузка состояния мониторинга из state.json.

        Восстанавливает last_message_id, total_processed,
        low_confidence_count, stats.
        """


# === ТОЧКА ВХОДА ===

async def main(channel_name: str, process_interval: int) -> None:
    """
    Основная функция для запуска из subprocess.

    Args:
        channel_name: Username канала
        process_interval: Интервал обработки (сек)

    Если модели не существуют — вызывает initialize(),
    затем запускает start().
    """

# Запуск из командной строки:
# python core/monitor.py channel_name --interval 60
```

---

## 7. Управление процессами

### 7.1 Архитектура процессов

Каждый мониторируемый канал работает в **отдельном процессе Python**, запущенном через `subprocess.Popen`. Это обеспечивает:

- **Изоляцию** — ошибка в одном канале не влияет на другие
- **Параллельность** — независимая обработка каналов
- **Масштабируемость** — можно добавлять каналы без перезапуска

### 7.2 Диаграмма архитектуры процессов

```mermaid
flowchart TB
    subgraph MainProcess [Основной процесс - Streamlit UI]
        PM[ProcessManager]
        UI[Streamlit Pages]
    end

    subgraph SubProcesses [Дочерние процессы]
        P1[Python: monitor.py channel1]
        P2[Python: monitor.py channel2]
        P3[Python: monitor.py channelN]
    end

    PM -->|subprocess.Popen| P1
    PM -->|subprocess.Popen| P2
    PM -->|subprocess.Popen| P3

    PM -->|os.kill SIGTERM| P1
    PM -->|os.kill SIGTERM| P2
    PM -->|os.kill SIGTERM| P3

    P1 -->|stdout/stderr| L1[channel1/monitor.log]
    P2 -->|stdout/stderr| L2[channel2/monitor.log]
    P3 -->|stdout/stderr| L3[channelN/monitor.log]

    PM <-->|JSON| S[monitors_state.json]
```

### 7.3 Изоляция сессий

Каждый subprocess использует свою копию сессии Telegram:

```
semantic_monitor.session          # Глобальная (создаётся auth_telegram.py)
    ↓ копируется при запуске
channels/channel1/session.session # Копия для channel1
channels/channel2/session.session # Копия для channel2
```

Это предотвращает ошибку `sqlite3.OperationalError: database is locked`.

### 7.4 Файл: `core/process_manager.py`

```python
class ProcessManager:
    """
    Менеджер процессов мониторинга.

    Функции:
        - Запуск/остановка мониторинга каналов
        - Отслеживание статуса процессов
        - Сохранение состояния между перезапусками UI
    """

    def __init__(self):
        """
        Инициализация менеджера.

        Атрибуты:
            monitors: Dict[str, dict] — словарь информации о мониторингах
                {
                    "channel_name": {
                        "pid": int,
                        "interval": int,
                        "started_at": str,
                        "status": str  # "running" | "stopped"
                    }
                }

        Загружает состояние из monitors_state.json.
        """

    # === УПРАВЛЕНИЕ ПРОЦЕССАМИ ===

    def start_monitor(
        self,
        channel_name: str,
        interval: int = 60
    ) -> dict:
        """
        Запуск нового процесса мониторинга.

        Args:
            channel_name: Имя канала (без @)
            interval: Интервал обработки в секундах

        Returns:
            dict: {
                "success": bool,
                "pid": int | None,
                "error": str | None
            }

        Реализация:
            subprocess.Popen([
                python, "-u", "core/monitor.py",
                channel_name, "--interval", interval
            ], stdout=log_file, stderr=log_file, start_new_session=True)
        """

    def stop_monitor(self, channel_name: str) -> dict:
        """
        Остановка процесса мониторинга.

        Args:
            channel_name: Имя канала

        Returns:
            dict: {"success": bool, "error": str | None}

        Реализация:
            os.kill(pid, signal.SIGTERM)
        """

    def restart_monitor(self, channel_name: str) -> dict:
        """
        Перезапуск мониторинга.

        Вызывает stop_monitor(), ждёт 1 сек, вызывает start_monitor().
        """

    # === СТАТУС И ИНФОРМАЦИЯ ===

    def get_status(self, channel_name: str = None) -> dict:
        """
        Получение статуса мониторинга.

        Args:
            channel_name: Имя канала (если None — все каналы)

        Returns:
            dict: Информация о мониторинге(ах)
        """

    def get_all_channels(self) -> List[str]:
        """
        Список всех каналов (включая не запущенные).

        Сканирует monitors + папку channels/.

        Returns:
            List[str]: Отсортированный список имён каналов
        """

    def get_channel_info(self, channel_name: str) -> dict:
        """
        Подробная информация о канале.

        Returns:
            dict: {
                "name": str,
                "exists": bool,
                "monitor_status": str,
                "messages_count": int,
                "last_update": str | None,
                "pid": int | None,
                "started_at": str | None,
                "stats": dict | None
            }
        """

    def is_running(self, channel_name: str) -> bool:
        """
        Проверка, запущен ли мониторинг.

        Args:
            channel_name: Имя канала

        Returns:
            bool: True если процесс жив
        """

    # === ВСПОМОГАТЕЛЬНЫЕ ===

    def _is_process_alive(self, pid: int) -> bool:
        """
        Проверка, жив ли процесс.

        Args:
            pid: Process ID

        Returns:
            bool: True если процесс существует

        Реализация:
            os.kill(pid, 0) — сигнал 0 только проверяет
        """

    def _update_statuses(self) -> None:
        """
        Обновление статусов всех мониторов.

        Проверяет каждый PID через _is_process_alive,
        обновляет status на "running" или "stopped".
        """

    def _save_state(self) -> None:
        """
        Сохранение состояния в monitors_state.json.
        """

    def _load_state(self) -> None:
        """
        Загрузка состояния из monitors_state.json.
        """


# === ГЛОБАЛЬНЫЙ ЭКЗЕМПЛЯР ===

def get_process_manager() -> ProcessManager:
    """
    Получение глобального экземпляра ProcessManager.

    Реализует паттерн Singleton для доступа
    из разных страниц Streamlit.
    """
```

---

## 8. Пользовательский интерфейс

### 8.1 Обзор UI

Интерфейс реализован на **Streamlit** — фреймворке для создания data-приложений на Python. Streamlit автоматически преобразует Python-скрипты в интерактивные веб-страницы.

### 8.2 Структура страниц

| Файл | Название | Назначение |
|------|----------|------------|
| `app.py` | Главная | Описание системы, быстрый статус каналов |
| `pages/1_📊_Dashboard.py` | Dashboard | Обзор канала: метрики, графики, последние сообщения |
| `pages/2_📝_Topics.py` | Темы | Анализ тем: динамика, топ-темы, просмотр по теме |
| `pages/3_😊_Sentiment.py` | Тональность | Анализ тональности: метрики, динамика, сравнение периодов |
| `pages/4_⚙️_Monitoring.py` | Мониторинг | Управление процессами: добавление, запуск/стоп, логи |

### 8.3 Главная страница (`app.py`)

**Назначение:** Точка входа, описание возможностей, быстрый статус.

**Компоненты:**
- Заголовок и описание системы
- Карточки статуса активных каналов (до 4)
- Навигационные подсказки

```python
# Основные элементы
st.set_page_config(
    page_title="Мониторинг смыслового потока",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Мониторинг смыслового информационного потока")

# Карточки статуса
for channel in channels[:4]:
    info = manager.get_channel_info(channel)
    if info['monitor_status'] == 'running':
        st.success(f"@{channel}")
    else:
        st.warning(f"@{channel}")
```

### 8.4 Dashboard (`pages/1_📊_Dashboard.py`)

**Назначение:** Обзор данных выбранного канала.

**Компоненты:**

| Блок | Описание | Визуализация |
|------|----------|--------------|
| **Метрики** | Всего сообщений, статус, даты | 4 карточки st.metric |
| **Период анализа** | Фильтр по датам | st.date_input |
| **Динамика тональности** | Изменение долей во времени | Stacked Area Chart (Plotly) |
| **Распределение тональности** | Текущее распределение | Donut Chart (Plotly) |
| **Топ-темы** | Самые частые темы | Horizontal Bar Chart |
| **Последние сообщения** | Таблица с текстами | st.dataframe |

**Графики:**

1. **Stacked Area Chart (Динамика тональности)**
   - Ось X: дата
   - Ось Y: доля (0-1)
   - Цвета: Negative (красный), Neutral (серый), Positive (зелёный)
   - Агрегация: по дням

2. **Donut Chart (Распределение)**
   - Секторы: Neutral, Positive, Negative
   - Отображает процентное соотношение

3. **Horizontal Bar Chart (Топ-темы)**
   - Ось X: количество сообщений
   - Ось Y: названия тем

### 8.5 Темы (`pages/2_📝_Topics.py`)

**Назначение:** Детальный анализ тематик канала.

**Компоненты:**

| Блок | Описание |
|------|----------|
| **Обнаруженные темы** | Карточки с top-words для каждой темы |
| **Динамика тем** | Stacked Area Chart по неделям/дням |
| **Топ-темы за период** | Таблица: тема, количество, доля, уверенность |
| **Сообщения по теме** | Expander-список сообщений выбранной темы |

**Графики:**

1. **Stacked Area Chart (Динамика тем)**
   - Ось X: период (день/неделя)
   - Ось Y: доля темы (0-1)
   - Серии: по количеству тем
   - Позволяет видеть, как менялись приоритеты тем

### 8.6 Тональность (`pages/3_😊_Sentiment.py`)

**Назначение:** Анализ эмоционального фона канала.

**Компоненты:**

| Блок | Описание |
|------|----------|
| **Метрики** | % нейтральных, позитивных, негативных + "температура" |
| **Динамика тональности** | Line Chart с fill для негатива |
| **Эмоциональная температура** | Gauge Chart (спидометр) |
| **Топ негативных/позитивных** | Expander-списки с текстами |
| **Сравнение периодов** | До/после события с delta |

**Графики:**

1. **Line Chart (Динамика)**
   - Три линии: Negative, Neutral, Positive
   - Fill area для негатива (визуальный акцент)

2. **Gauge Chart (Температура)**
   - Шкала: 0 (Neutral) — 1 (Positive) — 2 (Negative)
   - Зоны: зелёная (спокойно), жёлтая (нейтрально), красная (напряжённо)
   - Стрелка указывает среднее значение sentiment

3. **Сравнение периодов**
   - Выбор даты события
   - Настройка окна (дней до/после)
   - Метрики: негатив до, негатив после, delta

**Формула "температуры":**
```
avg_sentiment = mean(sentiment)  # 0, 1, или 2
если avg < 0.7: "Спокойно"
если 0.7 <= avg < 1.3: "Нейтрально"
если avg >= 1.3: "Напряжённо"
```

### 8.7 Мониторинг (`pages/4_⚙️_Monitoring.py`)

**Назначение:** Управление процессами мониторинга.

**Компоненты:**

| Блок | Описание |
|------|----------|
| **Добавление канала** | Input для имени, настройка интервала, кнопка запуска |
| **Активные мониторинги** | Список каналов с кнопками управления |
| **Логи** | Expander с последними 50 строками monitor.log |
| **Справка** | Описание работы системы |

**Действия:**
- ▶️ Старт — `manager.start_monitor()`
- ⏹️ Стоп — `manager.stop_monitor()`
- 🔄 Перезапуск — `manager.restart_monitor()`

---

## 9. Форматы данных

### 9.1 CSV: data.csv

Основное хранилище сообщений и предсказаний.

| Колонка | Тип | Описание |
|---------|-----|----------|
| `id` | int | ID сообщения в Telegram |
| `datetime` | str (ISO) | Дата и время публикации |
| `channel` | str | Username канала |
| `text` | str | Оригинальный текст сообщения |
| `views` | int | Количество просмотров |
| `forwards` | int | Количество пересылок |
| `clean_text` | str | Предобработанный текст |
| `sentiment` | int | Метка тональности (0/1/2) |
| `prob_neu` | float | Вероятность Neutral |
| `prob_pos` | float | Вероятность Positive |
| `prob_neg` | float | Вероятность Negative |
| `topic_id` | int | ID темы (0, 1, 2, ...) |
| `topic_probs` | str (JSON) | Распределение по всем темам |
| `max_topic_prob` | float | Максимальная уверенность темы |

**Пример строки:**
```csv
621,2025-12-19T07:17:38+00:00,medvedev_telegram,"Текст...",1202001,34416,"очищенный текст",2,0.26,0.04,0.70,0,"[0.09, 0.01, ...]",0.09
```

### 9.2 JSON: topics.json

Информация о темах NMF модели.

```json
{
  "topics": [
    {
      "id": 0,
      "top_words": ["страна", "наш", "россия", "который", "свой", "украина", "война", "сша", "новый", "мир"],
      "label": "Тема 1: страна, наш, россия"
    },
    {
      "id": 1,
      "top_words": ["журналист", "вопрос", "ответить", "пользователь", ...],
      "label": "Тема 2: журналист, вопрос, ответить"
    }
  ],
  "last_train_date": "2025-12-24T00:33:16.295970",
  "n_topics": 5,
  "topic_mapping": {
    "0": 0,
    "1": 2
  }
}
```

| Поле | Тип | Описание |
|------|-----|----------|
| `topics` | array | Список объектов тем |
| `topics[].id` | int | Идентификатор темы |
| `topics[].top_words` | array | 10 топ-слов темы |
| `topics[].label` | str | Человекочитаемая метка |
| `last_train_date` | str | Дата последнего обучения (ISO) |
| `n_topics` | int | Количество тем |
| `topic_mapping` | object | Маппинг старых ID на новые (после переобучения) |

### 9.3 JSON: state.json

Состояние мониторинга канала.

```json
{
  "channel_name": "medvedev_telegram",
  "last_message_id": 621,
  "total_processed": 1000,
  "low_confidence_count": 50,
  "stats": {
    "started_at": "2025-12-24T00:30:00.000000",
    "messages_processed": 1000,
    "last_batch_at": "2025-12-24T01:00:00.000000",
    "nmf_retrain_count": 0
  },
  "updated_at": "2025-12-24T01:00:05.123456"
}
```

| Поле | Тип | Описание |
|------|-----|----------|
| `channel_name` | str | Имя канала |
| `last_message_id` | int | ID последнего обработанного сообщения |
| `total_processed` | int | Всего обработано с последнего переобучения |
| `low_confidence_count` | int | Счётчик низкоуверенных сообщений |
| `stats.started_at` | str | Время запуска мониторинга |
| `stats.messages_processed` | int | Всего обработано сообщений |
| `stats.last_batch_at` | str | Время последнего батча |
| `stats.nmf_retrain_count` | int | Количество переобучений NMF |

### 9.4 JSON: monitors_state.json

Глобальное состояние всех мониторингов.

```json
{
  "medvedev_telegram": {
    "pid": 12345,
    "interval": 60,
    "started_at": "2025-12-24T00:30:00.000000",
    "status": "running"
  },
  "another_channel": {
    "pid": 12346,
    "interval": 120,
    "started_at": "2025-12-24T00:35:00.000000",
    "status": "stopped",
    "stopped_at": "2025-12-24T01:00:00.000000"
  }
}
```

### 9.5 PKL: Модели

Бинарные файлы, сериализованные через `joblib`:

| Файл | Содержимое | Размер (примерно) |
|------|------------|-------------------|
| `tfidf.pkl` | TfidfVectorizer с vocabulary_ | 200-500 KB |
| `sentiment.pkl` | LogisticRegression с coef_ | 100-200 KB |
| `nmf.pkl` | NMF с components_ | 150-300 KB |

### 9.6 SQLite: *.session

Сессии Telegram (Telethon).

**Таблицы:**
- `sessions` — авторизационные данные (dc_id, server_address, port, auth_key)
- `entities` — кэш сущностей (каналы, пользователи)
- `sent_files` — кэш отправленных файлов
- `update_state` — состояние обновлений

**Важно:** Файлы сессий содержат приватные ключи авторизации и не должны передаваться третьим лицам.

---

## 10. Конфигурация

### 10.1 Файл: config.py

Все конфигурационные параметры системы.

```python
# =============================================================================
# ГЛАВНЫЕ НАСТРОЙКИ
# =============================================================================

PROCESS_INTERVAL_SECONDS = 60    # Интервал обработки батча (сек)
INITIAL_MESSAGES_LIMIT = 1000    # Сколько сообщений загрузить при добавлении канала

# =============================================================================
# Telegram API
# =============================================================================

TG_API_ID = int(os.getenv("TG_API_ID", "0"))   # API ID из my.telegram.org
TG_API_HASH = os.getenv("TG_API_HASH", "")     # API Hash из my.telegram.org
TG_SESSION_NAME = "semantic_monitor"            # Имя файла сессии
TG_REQUEST_DELAY = 1.0                          # Задержка между запросами (сек)

# =============================================================================
# Пути к директориям
# =============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHANNELS_DIR = os.path.join(BASE_DIR, "channels")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
TRAINING_DATA_DIR = os.path.join(BASE_DIR, "training_data")
SENTIMENT_DATASET_PATH = os.path.join(TRAINING_DATA_DIR, "sentiment_dataset.csv")
MONITORS_STATE_FILE = os.path.join(BASE_DIR, "monitors_state.json")

# =============================================================================
# TF-IDF параметры
# =============================================================================

TFIDF_NGRAM_RANGE = (1, 2)      # Униграммы и биграммы
TFIDF_MIN_DF = 3                 # Минимальная частота документов
TFIDF_MAX_DF = 0.9               # Максимальная доля документов
TFIDF_MAX_FEATURES = 10000       # Размер словаря

# =============================================================================
# NMF параметры
# =============================================================================

NMF_K_MIN = 5                    # Минимальное число тем
NMF_K_MAX = 15                   # Максимальное число тем
NMF_MAX_ITER = 300               # Максимум итераций
NMF_RANDOM_STATE = 42            # Seed для воспроизводимости
NMF_TOP_WORDS = 10               # Топ слов для описания темы

# =============================================================================
# Триггеры переобучения NMF
# =============================================================================

NMF_RETRAIN_DAYS = 14                   # Дней до планового переобучения
NMF_LOW_CONFIDENCE_THRESHOLD = 0.12     # Порог низкой уверенности темы
NMF_LOW_CONFIDENCE_RATIO = 0.20         # Доля сообщений с низкой уверенностью
NMF_OOV_THRESHOLD = 0.15                # Доля OOV слов для триггера

# =============================================================================
# Sentiment
# =============================================================================

SENTIMENT_LABELS = {
    0: "Neutral",
    1: "Positive",
    2: "Negative"
}

# =============================================================================
# Агрегация и отчёты
# =============================================================================

TIME_WINDOW_DAY = "D"
TIME_WINDOW_WEEK = "W"
DEFAULT_TIME_WINDOW = TIME_WINDOW_WEEK
TOP_POSTS_DEFAULT = 10
CHART_HEIGHT = 400

# =============================================================================
# Функции путей
# =============================================================================

def get_channel_dir(channel_name: str) -> str:
    """Путь к папке канала: channels/<channel_name>/"""

def get_channel_data_path(channel_name: str) -> str:
    """Путь к CSV с данными: channels/<channel_name>/data.csv"""

def get_channel_tfidf_path(channel_name: str) -> str:
    """Путь к TF-IDF модели: channels/<channel_name>/tfidf.pkl"""

def get_channel_sentiment_path(channel_name: str) -> str:
    """Путь к Sentiment модели: channels/<channel_name>/sentiment.pkl"""

def get_channel_nmf_path(channel_name: str) -> str:
    """Путь к NMF модели: channels/<channel_name>/nmf.pkl"""

def get_channel_topics_path(channel_name: str) -> str:
    """Путь к JSON с темами: channels/<channel_name>/topics.json"""

def get_channel_state_path(channel_name: str) -> str:
    """Путь к состоянию: channels/<channel_name>/state.json"""
```

### 10.2 Файл: .env

Переменные окружения (не коммитятся в Git).

```env
# Telegram API credentials
# Получить на https://my.telegram.org/apps
TG_API_ID=12345678
TG_API_HASH=abcdef1234567890abcdef1234567890
```

### 10.3 Файл: requirements.txt

```
# Web UI
streamlit>=1.28.0

# Telegram API
telethon>=1.24.0

# Data processing
pandas>=2.0.0
numpy>=1.24.0,<2.0.0

# NLP - preprocessing
pymorphy3>=1.0.0
razdel>=0.5.0
nltk>=3.8.0

# ML models
scikit-learn>=1.3.0

# Visualization
plotly>=5.18.0
matplotlib>=3.7.0

# Reports
jinja2>=3.1.0

# Utils
python-dotenv>=1.0.0
joblib>=1.3.0

# Async
aiofiles>=23.0.0

# Text cleaning
clean-text[gpl]>=0.6.0
```

---

## Приложения

### A. Запуск системы

1. **Установка зависимостей:**
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
```

2. **Настройка Telegram API:**
   - Получить API credentials на https://my.telegram.org/apps
   - Создать файл `.env` с TG_API_ID и TG_API_HASH

3. **Авторизация:**
```bash
python auth_telegram.py
# Ввести код из Telegram
```

4. **Запуск UI:**
```bash
streamlit run app.py
```

### B. Добавление канала

1. Перейти на страницу "⚙️ Мониторинг"
2. Ввести username канала (например, `medvedev_telegram`)
3. Настроить интервал обработки (60-600 сек)
4. Нажать "🚀 Добавить и запустить"
5. Дождаться инициализации (~1-2 минуты)

### C. Диагностика проблем

| Проблема | Причина | Решение |
|----------|---------|---------|
| `database is locked` | Параллельный доступ к сессии | Перезапустить процесс |
| `FloodWaitError` | Превышен лимит запросов | Подождать указанное время |
| Канал не добавляется | Канал приватный / не существует | Проверить username |
| Нет новых данных | Процесс остановлен | Проверить логи, перезапустить |

---

## Глоссарий

| Термин | Определение |
|--------|-------------|
| **TF-IDF** | Term Frequency - Inverse Document Frequency. Метод векторизации текста. |
| **NMF** | Non-negative Matrix Factorization. Алгоритм тематического моделирования. |
| **Sentiment** | Тональность текста (нейтральная, позитивная, негативная). |
| **Лемматизация** | Приведение слова к начальной (словарной) форме. |
| **OOV** | Out-of-Vocabulary. Слова, отсутствующие в словаре модели. |
| **Batch** | Группа объектов, обрабатываемых вместе. |
| **Real-time** | Обработка данных в момент их поступления. |
| **Subprocess** | Дочерний процесс, запущенный из основного. |
| **Session** | Файл с авторизационными данными Telegram. |
| **MTProto** | Протокол Telegram для клиентских приложений. |
