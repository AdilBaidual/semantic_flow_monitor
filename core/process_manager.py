"""
Process Manager: управление процессами мониторинга каналов
"""
import os
import sys
import json
import signal
import subprocess
from datetime import datetime
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    MONITORS_STATE_FILE,
    PROCESS_INTERVAL_SECONDS,
    CHANNELS_DIR,
    get_channel_dir,
    get_channel_state_path,
    get_channel_data_path
)


class ProcessManager:
    """
    Менеджер процессов мониторинга

    - Запуск/остановка мониторинга каналов
    - Отслеживание статуса процессов
    - Сохранение состояния между перезапусками UI
    """

    def __init__(self):
        self.monitors: Dict[str, dict] = {}
        self._load_state()

    # =========================================================================
    # УПРАВЛЕНИЕ ПРОЦЕССАМИ
    # =========================================================================

    def start_monitor(
        self,
        channel_name: str,
        interval: int = PROCESS_INTERVAL_SECONDS
    ) -> dict:
        """
        Запуск нового процесса мониторинга

        Args:
            channel_name: Имя канала (без @)
            interval: Интервал обработки в секундах

        Returns:
            {"success": bool, "pid": int, "error": str}
        """
        channel_name = channel_name.lstrip('@')

        # Проверяем, не запущен ли уже
        if channel_name in self.monitors:
            if self._is_process_alive(self.monitors[channel_name].get('pid')):
                return {
                    "success": False,
                    "error": "Мониторинг уже запущен",
                    "pid": self.monitors[channel_name]['pid']
                }

        # Запускаем subprocess
        monitor_script = os.path.join(
            os.path.dirname(__file__),
            "monitor.py"
        )

        # Логи в файл канала
        channel_dir = get_channel_dir(channel_name)
        os.makedirs(channel_dir, exist_ok=True)
        log_path = os.path.join(channel_dir, "monitor.log")

        try:
            log_file = open(log_path, 'a', encoding='utf-8')

            process = subprocess.Popen(
                [
                    sys.executable,
                    "-u",  # Unbuffered output
                    monitor_script,
                    channel_name,
                    "--interval", str(interval)
                ],
                stdout=log_file,
                stderr=log_file,
                start_new_session=True  # Отвязываем от родительского процесса
            )

            self.monitors[channel_name] = {
                "pid": process.pid,
                "interval": interval,
                "started_at": datetime.now().isoformat(),
                "status": "running"
            }

            self._save_state()

            return {
                "success": True,
                "pid": process.pid,
                "error": None
            }

        except Exception as e:
            return {
                "success": False,
                "pid": None,
                "error": str(e)
            }

    def stop_monitor(self, channel_name: str) -> dict:
        """
        Остановка процесса мониторинга

        Args:
            channel_name: Имя канала

        Returns:
            {"success": bool, "error": str}
        """
        channel_name = channel_name.lstrip('@')

        if channel_name not in self.monitors:
            return {"success": False, "error": "Мониторинг не найден"}

        pid = self.monitors[channel_name].get('pid')

        if pid:
            try:
                # Отправляем SIGTERM для корректного завершения
                os.kill(pid, signal.SIGTERM)
                self.monitors[channel_name]['status'] = 'stopped'
                self.monitors[channel_name]['stopped_at'] = datetime.now().isoformat()
                self._save_state()

                return {"success": True, "error": None}

            except ProcessLookupError:
                # Процесс уже завершён
                self.monitors[channel_name]['status'] = 'stopped'
                self._save_state()
                return {"success": True, "error": None}

            except Exception as e:
                return {"success": False, "error": str(e)}

        return {"success": False, "error": "PID не найден"}

    def restart_monitor(self, channel_name: str) -> dict:
        """Перезапуск мониторинга"""
        channel_name = channel_name.lstrip('@')

        # Останавливаем если запущен
        if channel_name in self.monitors:
            interval = self.monitors[channel_name].get('interval', PROCESS_INTERVAL_SECONDS)
            self.stop_monitor(channel_name)
        else:
            interval = PROCESS_INTERVAL_SECONDS

        # Небольшая пауза
        import time
        time.sleep(1)

        # Запускаем заново
        return self.start_monitor(channel_name, interval)

    # =========================================================================
    # СТАТУС И ИНФОРМАЦИЯ
    # =========================================================================

    def get_status(self, channel_name: str = None) -> dict:
        """
        Получение статуса мониторинга

        Args:
            channel_name: Имя канала (если None — все каналы)

        Returns:
            Словарь со статусом
        """
        self._update_statuses()

        if channel_name:
            channel_name = channel_name.lstrip('@')
            return self.monitors.get(channel_name, {})

        return self.monitors.copy()

    def get_all_channels(self) -> List[str]:
        """Список всех каналов (включая не запущенные)"""
        channels = set()

        # Из состояния менеджера
        channels.update(self.monitors.keys())

        # Из директории channels/
        if os.path.exists(CHANNELS_DIR):
            for name in os.listdir(CHANNELS_DIR):
                if os.path.isdir(os.path.join(CHANNELS_DIR, name)):
                    if name != '.gitkeep':
                        channels.add(name)

        return sorted(channels)

    def get_channel_info(self, channel_name: str) -> dict:
        """Подробная информация о канале"""
        channel_name = channel_name.lstrip('@')
        channel_dir = get_channel_dir(channel_name)

        info = {
            "name": channel_name,
            "exists": os.path.exists(channel_dir),
            "monitor_status": "not_running",
            "messages_count": 0,
            "last_update": None
        }

        # Статус мониторинга
        if channel_name in self.monitors:
            self._update_statuses()
            info["monitor_status"] = self.monitors[channel_name].get('status', 'unknown')
            info["pid"] = self.monitors[channel_name].get('pid')
            info["started_at"] = self.monitors[channel_name].get('started_at')

        # Данные канала
        data_path = get_channel_data_path(channel_name)
        if os.path.exists(data_path):
            try:
                import pandas as pd
                df = pd.read_csv(data_path)
                info["messages_count"] = len(df)
                if 'datetime' in df.columns:
                    info["last_update"] = df['datetime'].max()
            except Exception:
                pass

        # Состояние мониторинга
        state_path = get_channel_state_path(channel_name)
        if os.path.exists(state_path):
            try:
                with open(state_path, 'r') as f:
                    state = json.load(f)
                    info["stats"] = state.get('stats', {})
            except Exception:
                pass

        return info

    def is_running(self, channel_name: str) -> bool:
        """Проверка, запущен ли мониторинг"""
        channel_name = channel_name.lstrip('@')

        if channel_name not in self.monitors:
            return False

        pid = self.monitors[channel_name].get('pid')
        return self._is_process_alive(pid)

    # =========================================================================
    # ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ
    # =========================================================================

    def _is_process_alive(self, pid: int) -> bool:
        """Проверка, жив ли процесс"""
        if not pid:
            return False

        try:
            os.kill(pid, 0)  # Сигнал 0 = только проверка
            return True
        except (ProcessLookupError, PermissionError):
            return False

    def _update_statuses(self):
        """Обновление статусов всех мониторов"""
        for channel_name, info in self.monitors.items():
            pid = info.get('pid')
            if self._is_process_alive(pid):
                info['status'] = 'running'
            else:
                info['status'] = 'stopped'

    def _save_state(self):
        """Сохранение состояния на диск"""
        with open(MONITORS_STATE_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.monitors, f, ensure_ascii=False, indent=2)

    def _load_state(self):
        """Загрузка состояния с диска"""
        if os.path.exists(MONITORS_STATE_FILE):
            try:
                with open(MONITORS_STATE_FILE, 'r', encoding='utf-8') as f:
                    self.monitors = json.load(f)
                # Обновляем статусы
                self._update_statuses()
            except Exception:
                self.monitors = {}
        else:
            self.monitors = {}


# Глобальный экземпляр
_manager: Optional[ProcessManager] = None


def get_process_manager() -> ProcessManager:
    """Получение глобального экземпляра ProcessManager"""
    global _manager
    if _manager is None:
        _manager = ProcessManager()
    return _manager
