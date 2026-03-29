# Мониторинг смыслового информационного потока

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python)](https://python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=flat-square&logo=streamlit)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square&logo=scikit-learn)](https://scikit-learn.org/)

Инструмент для отслеживания тематики и тональности в Telegram-каналах. Умеет определять темы (NMF), анализировать тональность, строить графики динамики.

## Возможности

- Тематический анализ (NMF topic modeling)
- Анализ тональности (нейтрально/позитивно/негативно)
- Графики динамики по дням и неделям
- Мониторинг нескольких каналов одновременно
- Автопереобучение модели по триггерам

## Структура

```
semantic_flow_monitor/
├── app.py                   # Streamlit приложение
├── config.py                # Конфигурация
├── requirements.txt
│
├── core/                    # Ядро
│   ├── telegram_client.py   # Telegram API
│   ├── preprocessor.py      # Обработка текста
│   ├── models.py            # ML модели
│   ├── monitor.py           # Цикл мониторинга
│   └── process_manager.py   # Управление процессами
│
├── pages/                   # Страницы Streamlit
│   ├── 1_📊_Dashboard.py
│   ├── 2_📝_Topics.py
│   ├── 3_😊_Sentiment.py
│   └── 4_⚙️_Monitoring.py
│
├── channels/                # Данные каналов
├── training_data/           # Датасеты
└── reports/                 # Отчёты
```

## Как работает

**Каждый канал = отдельный процесс со своими моделями:**
- TF-IDF для векторизации
- Logistic Regression для тональности
- NMF для тематического моделирования

**Гибридный мониторинг:**
- Real-time слушатель ловит новые посты
- Сообщения накапливаются в очереди
- Каждые 60 секунд батчевая обработка

**Триггеры переобучения:**
- Прошло 14 дней с последнего обучения
- Больше 20% сообщений с низкой уверенностью
- Больше 15% новых слов

## Запуск

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Настроить Telegram API
cp .env.example .env
# API_ID и API_HASH с https://my.telegram.org

streamlit run app.py
```

Будет доступно на `http://localhost:8501`

## Использование

1. Перейти в раздел "Мониторинг"
2. Ввести username канала (например: `durov`)
3. Нажать "Добавить и запустить"
4. Ждать 1-2 минуты инициализации

## Дашборды

- **Dashboard** — общий обзор, графики тональности
- **Темы** — динамика тем, ключевые слова
- **Тональность** — эмоциональная динамика

## Датасет тональности

Формат: `training_data/sentiment_dataset.csv`

```csv
text,label,src
"Отличный товар!",1,source
"Ужасное качество",2,source
```

Метки: 0 — нейтральный, 1 — позитивный, 2 — негативный

## Зависимости

```
streamlit>=1.25.0
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
plotly>=5.15.0
telethon>=1.29.0
pymorphy2>=0.9.0
```

## Документация

- [ARCHITECTURE.md](ARCHITECTURE.md) — подробная архитектура
- [TECHNICAL_DOCS.md](TECHNICAL_DOCS.md) — техническая документация
