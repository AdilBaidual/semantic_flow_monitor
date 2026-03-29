import streamlit as st

st.set_page_config(
    page_title="Мониторинг смыслового потока",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📊 Мониторинг смыслового информационного потока")
st.markdown("---")

st.markdown("""
### Возможности системы

- **Тематический анализ** — определение о чём говорят (NMF topic modeling)
- **Анализ тональности** — нейтрально / позитивно / негативно (LogReg)
- **Динамика во времени** — отслеживание изменений по дням и неделям
- **Мультиканальность** — мониторинг нескольких Telegram-каналов параллельно

### Навигация

Используйте боковое меню для перехода между страницами:

- **📊 Dashboard** — главная панель с обзором всех каналов
- **📝 Темы** — анализ тематик канала
- **😊 Тональность** — анализ эмоционального фона
- **⚙️ Мониторинг** — управление процессами мониторинга
""")

st.markdown("---")
st.subheader("📌 Быстрый статус")

try:
    from core.process_manager import get_process_manager

    manager = get_process_manager()
    channels = manager.get_all_channels()

    if channels:
        cols = st.columns(min(len(channels), 4))

        for i, channel in enumerate(channels[:4]):
            with cols[i]:
                info = manager.get_channel_info(channel)
                status = info.get('monitor_status', 'unknown')

                if status == 'running':
                    st.success(f"@{channel}")
                    st.caption(f"🟢 Активен | {info.get('messages_count', 0)} сообщений")
                else:
                    st.warning(f"@{channel}")
                    st.caption(f"⚪ Остановлен | {info.get('messages_count', 0)} сообщений")

        if len(channels) > 4:
            st.info(f"... и ещё {len(channels) - 4} каналов")
    else:
        st.info("Нет добавленных каналов. Перейдите в раздел **⚙️ Мониторинг** чтобы добавить первый канал.")

except Exception as e:
    st.error(f"Ошибка загрузки статуса: {e}")

st.markdown("---")
st.caption("Система мониторинга смыслового информационного потока в Telegram-каналах")
