"""
Telegram клиент для загрузки сообщений из каналов
"""
import asyncio
from datetime import datetime, timedelta
from typing import List, Optional, Callable
from telethon import TelegramClient, events
from telethon.errors import FloodWaitError, ChannelPrivateError, UsernameNotOccupiedError
from telethon.tl.types import Message

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    TG_API_ID,
    TG_API_HASH,
    TG_SESSION_NAME,
    TG_REQUEST_DELAY,
    INITIAL_MESSAGES_LIMIT
)


class TelegramLoader:
    """Загрузчик сообщений из Telegram каналов"""

    def __init__(self, session_path: str = None):
        """
        Args:
            session_path: Путь к файлу сессии (для изоляции по каналам)
        """
        session = session_path or TG_SESSION_NAME
        self.client = TelegramClient(session, TG_API_ID, TG_API_HASH)
        self._connected = False

    async def connect(self):
        """Подключение к Telegram"""
        if not self._connected:
            await self.client.start()
            self._connected = True

    async def disconnect(self):
        """Отключение от Telegram"""
        if self._connected:
            await self.client.disconnect()
            self._connected = False

    async def validate_channel(self, channel: str) -> dict:
        """
        Проверка существования и доступности канала

        Returns:
            dict: {"valid": bool, "title": str, "error": str}
        """
        await self.connect()

        try:
            entity = await self.client.get_entity(channel)
            return {
                "valid": True,
                "title": getattr(entity, 'title', channel),
                "username": getattr(entity, 'username', channel),
                "error": None
            }
        except UsernameNotOccupiedError:
            return {"valid": False, "title": None, "error": "Канал не найден"}
        except ChannelPrivateError:
            return {"valid": False, "title": None, "error": "Канал приватный"}
        except Exception as e:
            return {"valid": False, "title": None, "error": str(e)}

    async def fetch_initial_messages(
        self,
        channel: str,
        limit: int = INITIAL_MESSAGES_LIMIT
    ) -> List[dict]:
        """
        Загрузка начальных сообщений при добавлении канала

        Args:
            channel: Username канала (@channel или channel)
            limit: Максимум сообщений

        Returns:
            Список сообщений в формате dict
        """
        await self.connect()

        messages = []
        try:
            async for message in self.client.iter_messages(channel, limit=limit):
                if message.text:
                    messages.append(self._message_to_dict(message, channel))

                # Небольшая пауза каждые 100 сообщений
                if len(messages) % 100 == 0:
                    await asyncio.sleep(TG_REQUEST_DELAY)

        except FloodWaitError as e:
            print(f"⏳ FloodWait: ждём {e.seconds} сек")
            await asyncio.sleep(e.seconds)
            # Рекурсивный вызов с оставшимся лимитом
            remaining = limit - len(messages)
            if remaining > 0:
                more = await self.fetch_initial_messages(channel, remaining)
                messages.extend(more)
        except Exception as e:
            print(f"❌ Ошибка загрузки: {e}")

        return messages

    async def fetch_messages_since(
        self,
        channel: str,
        since_id: int,
        limit: int = 500
    ) -> List[dict]:
        """
        Загрузка новых сообщений после указанного ID

        Args:
            channel: Username канала
            since_id: ID последнего известного сообщения
            limit: Максимум сообщений за раз

        Returns:
            Список новых сообщений
        """
        await self.connect()

        messages = []
        try:
            async for message in self.client.iter_messages(
                channel,
                limit=limit,
                min_id=since_id
            ):
                if message.text:
                    messages.append(self._message_to_dict(message, channel))

        except FloodWaitError as e:
            print(f"⏳ FloodWait: ждём {e.seconds} сек")
            await asyncio.sleep(e.seconds)
        except Exception as e:
            print(f"❌ Ошибка загрузки: {e}")

        return messages

    async def start_listening(
        self,
        channel: str,
        callback: Callable[[dict], None]
    ):
        """
        Запуск real-time слушателя новых сообщений

        Args:
            channel: Username канала
            callback: Функция обратного вызова для новых сообщений
        """
        await self.connect()

        @self.client.on(events.NewMessage(chats=[channel]))
        async def handler(event):
            if event.message.text:
                msg_dict = self._message_to_dict(event.message, channel)
                callback(msg_dict)

        print(f"👂 Слушаем канал: {channel}")
        await self.client.run_until_disconnected()

    def _message_to_dict(self, message: Message, channel: str) -> dict:
        """Конвертация Telegram Message в словарь"""
        return {
            "id": message.id,
            "datetime": message.date.isoformat() if message.date else None,
            "channel": channel.lstrip('@'),
            "text": message.text or "",
            "views": getattr(message, 'views', 0),
            "forwards": getattr(message, 'forwards', 0),
        }


class AsyncChannelListener:
    """
    Асинхронный слушатель канала с очередью сообщений
    Реализует гибридный подход: real-time события + батчевая обработка
    """

    def __init__(self, channel: str, session_path: str):
        self.channel = channel
        self.loader = TelegramLoader(session_path)
        self.message_queue: asyncio.Queue = asyncio.Queue()
        self._running = False

    async def start(self):
        """Запуск слушателя"""
        await self.loader.connect()
        self._running = True

        @self.loader.client.on(events.NewMessage(chats=[self.channel]))
        async def on_new_message(event):
            if event.message.text and self._running:
                msg = self.loader._message_to_dict(event.message, self.channel)
                await self.message_queue.put(msg)

        print(f"👂 Слушатель запущен: {self.channel}")

    async def stop(self):
        """Остановка слушателя"""
        self._running = False
        await self.loader.disconnect()
        print(f"🛑 Слушатель остановлен: {self.channel}")

    async def get_batch(self, timeout: float = 1.0) -> List[dict]:
        """
        Получение всех накопленных сообщений из очереди

        Args:
            timeout: Время ожидания если очередь пуста

        Returns:
            Список сообщений
        """
        messages = []

        try:
            # Ждём первое сообщение с таймаутом
            msg = await asyncio.wait_for(
                self.message_queue.get(),
                timeout=timeout
            )
            messages.append(msg)

            # Забираем все остальные без ожидания
            while not self.message_queue.empty():
                messages.append(self.message_queue.get_nowait())

        except asyncio.TimeoutError:
            pass  # Очередь пуста — норм

        return messages

    @property
    def queue_size(self) -> int:
        """Размер очереди"""
        return self.message_queue.qsize()
