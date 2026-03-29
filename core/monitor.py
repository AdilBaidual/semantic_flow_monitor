"""
Основной модуль мониторинга канала
Гибридный подход: real-time события + батчевая обработка
"""
import os
import sys
import json
import asyncio
from datetime import datetime, timedelta
from typing import List, Optional
from collections import deque
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import shutil

from config import (
    PROCESS_INTERVAL_SECONDS,
    INITIAL_MESSAGES_LIMIT,
    NMF_RETRAIN_DAYS,
    NMF_LOW_CONFIDENCE_THRESHOLD,
    NMF_LOW_CONFIDENCE_RATIO,
    NMF_OOV_THRESHOLD,
    TG_SESSION_NAME,
    BASE_DIR,
    get_channel_dir,
    get_channel_data_path,
    get_channel_state_path
)
from core.telegram_client import TelegramLoader
from core.models import ChannelModels
from core.preprocessor import preprocess_batch, calculate_oov_ratio


class ChannelMonitor:
    """
    Мониторинг одного Telegram канала

    - Загружает начальные данные при создании
    - Слушает новые сообщения в real-time
    - Обрабатывает батчами каждые N секунд
    - Автоматически переобучает NMF по триггерам
    """

    def __init__(
        self,
        channel_name: str,
        process_interval: int = PROCESS_INTERVAL_SECONDS
    ):
        self.channel_name = channel_name.lstrip('@')
        self.process_interval = process_interval

        # Пути
        self.channel_dir = get_channel_dir(self.channel_name)
        self.data_path = get_channel_data_path(self.channel_name)
        self.state_path = get_channel_state_path(self.channel_name)

        # Создаём папку канала
        os.makedirs(self.channel_dir, exist_ok=True)

        # Telegram клиент (копируем сессию для изоляции процессов)
        self._setup_session()
        session_path = os.path.join(self.channel_dir, "session")
        self.loader = TelegramLoader(session_path)

        # ML модели
        self.models = ChannelModels(self.channel_name)

        # Очередь сообщений (гибридный подход)
        self.message_queue: deque = deque()

        # Состояние
        self._running = False
        self.last_message_id: int = 0
        self.total_processed: int = 0
        self.low_confidence_count: int = 0

        # Статистика
        self.stats = {
            "started_at": None,
            "messages_processed": 0,
            "last_batch_at": None,
            "nmf_retrain_count": 0
        }

    def _setup_session(self):
        """Копирование глобальной сессии Telegram в папку канала"""
        channel_session = os.path.join(self.channel_dir, "session.session")
        global_session = os.path.join(BASE_DIR, f"{TG_SESSION_NAME}.session")

        # Если сессия канала уже существует — не трогаем
        if os.path.exists(channel_session):
            return

        # Копируем глобальную сессию
        if os.path.exists(global_session):
            shutil.copy2(global_session, channel_session)
            print(f"📋 Сессия скопирована для канала {self.channel_name}")
        else:
            print(f"⚠️ Глобальная сессия не найдена: {global_session}")
            print("   Запустите: python auth_telegram.py")

    # =========================================================================
    # ИНИЦИАЛИЗАЦИЯ КАНАЛА
    # =========================================================================

    async def initialize(self) -> bool:
        """
        Инициализация канала при первом добавлении

        1. Создаёт папку канала
        2. Загружает начальные сообщения
        3. Обучает модели
        """
        print(f"🚀 Инициализация канала: @{self.channel_name}")

        # Создаём директорию
        os.makedirs(self.channel_dir, exist_ok=True)

        # Проверяем канал
        validation = await self.loader.validate_channel(self.channel_name)
        if not validation['valid']:
            print(f"❌ Ошибка: {validation['error']}")
            return False

        print(f"✅ Канал найден: {validation['title']}")

        # Загружаем начальные сообщения
        print(f"📥 Загрузка последних {INITIAL_MESSAGES_LIMIT} сообщений...")
        messages = await self.loader.fetch_initial_messages(
            self.channel_name,
            limit=INITIAL_MESSAGES_LIMIT
        )

        if not messages:
            print("❌ Не удалось загрузить сообщения")
            return False

        print(f"✅ Загружено {len(messages)} сообщений")

        # Сохраняем в CSV
        df = pd.DataFrame(messages)
        texts = df['text'].tolist()

        # Предобработка
        clean_texts = preprocess_batch(texts)
        df['clean_text'] = clean_texts

        # Обучаем модели
        try:
            self.models.train_all(texts, clean_texts)
        except Exception as e:
            print(f"❌ Ошибка обучения моделей: {e}")
            return False

        # Предсказания для начальных данных
        predictions = self.models.predict(texts)
        df['sentiment'] = predictions['sentiment']
        df['prob_neu'] = [p[0] for p in predictions['sentiment_probs']]
        df['prob_pos'] = [p[1] for p in predictions['sentiment_probs']]
        df['prob_neg'] = [p[2] for p in predictions['sentiment_probs']]
        df['topic_id'] = predictions['topic_ids']
        df['topic_probs'] = [json.dumps(p) for p in predictions['topic_probs']]
        df['max_topic_prob'] = predictions['max_topic_probs']

        # Сохраняем
        df.to_csv(self.data_path, index=False)

        # Обновляем состояние
        self.last_message_id = df['id'].max()
        self._save_state()

        print(f"✅ Канал инициализирован: {len(df)} сообщений")
        return True

    # =========================================================================
    # ОСНОВНОЙ ЦИКЛ МОНИТОРИНГА
    # =========================================================================

    async def start(self):
        """Запуск мониторинга"""
        if not self.models.models_exist():
            print("⚠️ Модели не найдены. Запустите initialize() сначала.")
            return

        # Загружаем модели и состояние
        self.models.load_all()
        self._load_state()

        self._running = True
        self.stats['started_at'] = datetime.now().isoformat()

        print(f"▶️ Мониторинг запущен: @{self.channel_name}")
        print(f"   Интервал обработки: {self.process_interval} сек")

        # Запускаем параллельно: слушатель + обработчик
        await asyncio.gather(
            self._listen_events(),
            self._batch_processor()
        )

    async def stop(self):
        """Остановка мониторинга"""
        self._running = False
        await self.loader.disconnect()
        self._save_state()
        print(f"⏹️ Мониторинг остановлен: @{self.channel_name}")

    async def _listen_events(self):
        """Real-time слушатель новых сообщений"""
        from telethon import events

        await self.loader.connect()

        @self.loader.client.on(events.NewMessage(chats=[self.channel_name]))
        async def on_new_message(event):
            if event.message.text and self._running:
                msg = self.loader._message_to_dict(event.message, self.channel_name)
                self.message_queue.append(msg)

        # Держим соединение
        while self._running:
            await asyncio.sleep(1)

    async def _batch_processor(self):
        """Батчевая обработка очереди каждые N секунд"""
        while self._running:
            await asyncio.sleep(self.process_interval)

            if not self.message_queue:
                continue

            # Забираем все сообщения из очереди
            batch = []
            while self.message_queue:
                batch.append(self.message_queue.popleft())

            print(f"⚙️ Обработка батча: {len(batch)} сообщений")

            # Обрабатываем
            await self._process_batch(batch)

            # Проверяем триггеры переобучения
            if self._should_retrain_nmf():
                await self._retrain_nmf()

    async def _process_batch(self, messages: List[dict]):
        """Обработка батча сообщений"""
        if not messages:
            return

        texts = [m['text'] for m in messages]

        # Предсказания
        predictions = self.models.predict(texts)

        # Формируем DataFrame
        df = pd.DataFrame(messages)
        df['clean_text'] = predictions['clean_texts']
        df['sentiment'] = predictions['sentiment']
        df['prob_neu'] = [p[0] for p in predictions['sentiment_probs']]
        df['prob_pos'] = [p[1] for p in predictions['sentiment_probs']]
        df['prob_neg'] = [p[2] for p in predictions['sentiment_probs']]
        df['topic_id'] = predictions['topic_ids']
        df['topic_probs'] = [json.dumps(p) for p in predictions['topic_probs']]
        df['max_topic_prob'] = predictions['max_topic_probs']

        # Добавляем к существующим данным
        if os.path.exists(self.data_path):
            existing_df = pd.read_csv(self.data_path)
            df = pd.concat([existing_df, df], ignore_index=True)
            df = df.drop_duplicates(subset=['id'], keep='last')

        df.to_csv(self.data_path, index=False)

        # Обновляем статистику
        self.total_processed += len(messages)
        self.low_confidence_count += sum(
            1 for p in predictions['max_topic_probs']
            if p < NMF_LOW_CONFIDENCE_THRESHOLD
        )

        if messages:
            self.last_message_id = max(m['id'] for m in messages)

        self.stats['messages_processed'] = self.total_processed
        self.stats['last_batch_at'] = datetime.now().isoformat()

        self._save_state()

        print(f"   ✅ Сохранено. Всего: {len(df)} сообщений")

    # =========================================================================
    # ПЕРЕОБУЧЕНИЕ NMF
    # =========================================================================

    def _should_retrain_nmf(self) -> bool:
        """Проверка триггеров переобучения NMF"""

        # Триггер 1: Время (14 дней)
        if self.models.last_nmf_train_date:
            days_since = (datetime.now() - self.models.last_nmf_train_date).days
            if days_since >= NMF_RETRAIN_DAYS:
                print(f"🔄 Триггер: {days_since} дней с последнего обучения NMF")
                return True

        # Триггер 2: Низкая уверенность (>20% сообщений)
        if self.total_processed > 100:
            low_conf_ratio = self.low_confidence_count / self.total_processed
            if low_conf_ratio > NMF_LOW_CONFIDENCE_RATIO:
                print(f"🔄 Триггер: {low_conf_ratio:.1%} сообщений с низкой уверенностью")
                return True

        # Триггер 3: OOV слова
        if self.total_processed > 100 and os.path.exists(self.data_path):
            df = pd.read_csv(self.data_path)
            clean_texts = df['clean_text'].dropna().tolist()
            vocabulary = self.models.get_vocabulary()

            oov_ratio = calculate_oov_ratio(clean_texts[-500:], vocabulary)
            if oov_ratio > NMF_OOV_THRESHOLD:
                print(f"🔄 Триггер: {oov_ratio:.1%} OOV слов")
                return True

        return False

    async def _retrain_nmf(self):
        """Переобучение NMF модели"""
        if not os.path.exists(self.data_path):
            return

        df = pd.read_csv(self.data_path)
        clean_texts = df['clean_text'].dropna().tolist()

        # Берём последние 60 дней или все данные
        if 'datetime' in df.columns:
            df['datetime'] = pd.to_datetime(df['datetime'])
            cutoff = datetime.now() - timedelta(days=60)
            recent_df = df[df['datetime'] >= cutoff]
            if len(recent_df) >= 100:
                clean_texts = recent_df['clean_text'].dropna().tolist()

        self.models.retrain_nmf(clean_texts)

        # Сброс счётчиков
        self.low_confidence_count = 0
        self.total_processed = 0
        self.stats['nmf_retrain_count'] = self.stats.get('nmf_retrain_count', 0) + 1

        self._save_state()

    # =========================================================================
    # СОСТОЯНИЕ
    # =========================================================================

    def _save_state(self):
        """Сохранение состояния мониторинга"""
        state = {
            "channel_name": self.channel_name,
            "last_message_id": int(self.last_message_id) if self.last_message_id else 0,
            "total_processed": int(self.total_processed),
            "low_confidence_count": int(self.low_confidence_count),
            "stats": self.stats,
            "updated_at": datetime.now().isoformat()
        }

        with open(self.state_path, 'w', encoding='utf-8') as f:
            json.dump(state, f, ensure_ascii=False, indent=2)

    def _load_state(self):
        """Загрузка состояния мониторинга"""
        if os.path.exists(self.state_path):
            with open(self.state_path, 'r', encoding='utf-8') as f:
                state = json.load(f)
                self.last_message_id = state.get('last_message_id', 0)
                self.total_processed = state.get('total_processed', 0)
                self.low_confidence_count = state.get('low_confidence_count', 0)
                self.stats = state.get('stats', {})


# =============================================================================
# ТОЧКА ВХОДА ДЛЯ SUBPROCESS
# =============================================================================

async def main(channel_name: str, process_interval: int):
    """Основная функция для запуска из subprocess"""
    monitor = ChannelMonitor(channel_name, process_interval)

    # Если канал не инициализирован — инициализируем
    if not monitor.models.models_exist():
        success = await monitor.initialize()
        if not success:
            return

    # Запускаем мониторинг
    try:
        await monitor.start()
    except KeyboardInterrupt:
        await monitor.stop()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Channel Monitor Worker")
    parser.add_argument("channel", help="Telegram channel username")
    parser.add_argument(
        "--interval",
        type=int,
        default=PROCESS_INTERVAL_SECONDS,
        help=f"Processing interval in seconds (default: {PROCESS_INTERVAL_SECONDS})"
    )

    args = parser.parse_args()

    asyncio.run(main(args.channel, args.interval))
