"""
Управление мониторингом каналов
"""
import streamlit as st
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import PROCESS_INTERVAL_SECONDS, CHANNELS_DIR, get_channel_dir
from core.process_manager import get_process_manager

st.set_page_config(page_title="Мониторинг", page_icon="⚙️", layout="wide")
st.title("⚙️ Управление мониторингом")

# Получаем менеджер процессов
manager = get_process_manager()

# Добавление нового канала
st.markdown("---")
st.subheader("➕ Добавить новый канал")

col1, col2, col3 = st.columns([2, 1, 1])

with col1:
    new_channel = st.text_input(
        "Имя канала",
        placeholder="@channel_name или channel_name",
        help="Введите username публичного Telegram канала"
    )

with col2:
    interval = st.number_input(
        "Интервал (сек)",
        min_value=10,
        max_value=600,
        value=PROCESS_INTERVAL_SECONDS,
        step=10,
        help="Как часто обрабатывать новые сообщения"
    )

with col3:
    st.write("")  # Spacer
    st.write("")
    add_button = st.button("🚀 Добавить и запустить", type="primary")

if add_button and new_channel:
    channel_name = new_channel.strip().lstrip('@')

    if not channel_name:
        st.error("Введите имя канала")
    else:
        with st.spinner(f"Инициализация канала @{channel_name}..."):
            # Проверяем, не существует ли уже
            if manager.is_running(channel_name):
                st.warning(f"Мониторинг @{channel_name} уже запущен")
            else:
                # Запускаем мониторинг (initialize + start)
                result = manager.start_monitor(channel_name, interval)

                if result['success']:
                    st.success(f"✅ Мониторинг @{channel_name} запущен (PID: {result['pid']})")
                    st.info("Инициализация канала занимает 1-2 минуты. Обновите страницу через некоторое время.")
                    st.rerun()
                else:
                    st.error(f"❌ Ошибка: {result['error']}")

# Список активных мониторингов
st.markdown("---")
st.subheader("📋 Активные мониторинги")

channels = manager.get_all_channels()

if not channels:
    st.info("Нет добавленных каналов. Добавьте первый канал выше.")
else:
    for channel in channels:
        info = manager.get_channel_info(channel)
        status = info.get('monitor_status', 'unknown')

        with st.container():
            col1, col2, col3, col4 = st.columns([3, 1, 1, 2])

            with col1:
                if status == 'running':
                    st.markdown(f"### 🟢 @{channel}")
                else:
                    st.markdown(f"### ⚪ @{channel}")

                st.caption(f"Сообщений: {info.get('messages_count', 0)}")

            with col2:
                if status == 'running':
                    st.success("Активен")
                    st.caption(f"PID: {info.get('pid', '—')}")
                else:
                    st.warning("Остановлен")

            with col3:
                if info.get('stats'):
                    last_batch = info['stats'].get('last_batch_at', '—')
                    if last_batch and last_batch != '—':
                        from datetime import datetime
                        try:
                            dt = datetime.fromisoformat(last_batch)
                            st.caption(f"Обновлено: {dt.strftime('%H:%M')}")
                        except:
                            st.caption("—")

            with col4:
                btn_col1, btn_col2 = st.columns(2)

                with btn_col1:
                    if status == 'running':
                        if st.button("⏹️ Стоп", key=f"stop_{channel}"):
                            result = manager.stop_monitor(channel)
                            if result['success']:
                                st.success("Остановлен")
                                st.rerun()
                            else:
                                st.error(result['error'])
                    else:
                        if st.button("▶️ Старт", key=f"start_{channel}"):
                            result = manager.start_monitor(channel, PROCESS_INTERVAL_SECONDS)
                            if result['success']:
                                st.success("Запущен")
                                st.rerun()
                            else:
                                st.error(result['error'])

                with btn_col2:
                    if st.button("🔄", key=f"restart_{channel}", help="Перезапустить"):
                        result = manager.restart_monitor(channel)
                        if result['success']:
                            st.success("Перезапущен")
                            st.rerun()
                        else:
                            st.error(result['error'])

            # Просмотр логов
            log_path = os.path.join(get_channel_dir(channel), "monitor.log")
            if os.path.exists(log_path):
                with st.expander(f"📄 Логи @{channel}"):
                    try:
                        with open(log_path, 'r', encoding='utf-8') as f:
                            lines = f.readlines()
                            # Последние 50 строк
                            last_lines = lines[-50:] if len(lines) > 50 else lines
                            st.code(''.join(last_lines), language='text')
                    except Exception as e:
                        st.error(f"Ошибка чтения логов: {e}")

            st.markdown("---")

# Информация
st.markdown("---")
st.subheader("ℹ️ Справка")

with st.expander("Как работает мониторинг"):
    st.markdown(f"""
    ### Процесс мониторинга

    1. **Добавление канала**
       - Система проверяет доступность канала
       - Загружает последние 1000 сообщений
       - Обучает модели (TF-IDF, Sentiment, NMF)
       - Сохраняет данные и запускает мониторинг

    2. **Real-time слушатель**
       - Система подписывается на новые сообщения канала
       - Новые посты мгновенно попадают в очередь

    3. **Батчевая обработка**
       - Каждые **{PROCESS_INTERVAL_SECONDS} секунд** накопленные сообщения обрабатываются
       - Применяются модели тональности и тем
       - Результаты сохраняются в CSV

    4. **Автопереобучение NMF**
       - Каждые 14 дней модель тем переобучается
       - Или при обнаружении дрейфа данных
    """)

with st.expander("Возможные проблемы"):
    st.markdown("""
    ### Частые проблемы

    **Канал не добавляется:**
    - Проверьте, что канал публичный
    - Убедитесь, что API credentials в `.env` корректны

    **Мониторинг останавливается:**
    - Проверьте логи в терминале
    - Возможно, FloodWait от Telegram (подождите и перезапустите)

    **Нет новых данных:**
    - Убедитесь, что в канале появляются новые посты
    - Проверьте статус процесса (PID)
    """)

# Обновление статуса
st.markdown("---")
if st.button("🔄 Обновить статус"):
    st.rerun()
