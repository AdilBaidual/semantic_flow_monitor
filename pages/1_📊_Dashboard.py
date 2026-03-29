"""
Dashboard: главная панель с обзором каналов
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_channel_data_path, SENTIMENT_LABELS, CHART_HEIGHT
from core.process_manager import get_process_manager

st.set_page_config(page_title="Dashboard", page_icon="📊", layout="wide")
st.title("📊 Dashboard")

# Получаем менеджер процессов
manager = get_process_manager()
channels = manager.get_all_channels()

if not channels:
    st.info("Нет добавленных каналов. Перейдите в раздел **⚙️ Мониторинг** чтобы добавить первый канал.")
    st.stop()

# Выбор канала
selected_channel = st.selectbox(
    "Выберите канал",
    channels,
    format_func=lambda x: f"@{x}"
)

# Загрузка данных
data_path = get_channel_data_path(selected_channel)

if not os.path.exists(data_path):
    st.warning(f"Данные для канала @{selected_channel} ещё не загружены.")
    st.stop()

df = pd.read_csv(data_path)
df['datetime'] = pd.to_datetime(df['datetime'])

# Информация о канале
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Всего сообщений", len(df))

with col2:
    status = manager.get_status(selected_channel)
    status_text = "🟢 Активен" if status.get('status') == 'running' else "⚪ Остановлен"
    st.metric("Статус мониторинга", status_text)

with col3:
    if 'datetime' in df.columns:
        first_date = df['datetime'].min().strftime("%d.%m.%Y")
        st.metric("Начало данных", first_date)

with col4:
    if 'datetime' in df.columns:
        last_date = df['datetime'].max().strftime("%d.%m.%Y %H:%M")
        st.metric("Последнее обновление", last_date)

# Фильтр по времени
st.markdown("---")
st.subheader("📅 Период анализа")

col1, col2 = st.columns(2)
with col1:
    min_date = df['datetime'].min().date()
    max_date = df['datetime'].max().date()
    start_date = st.date_input("С", value=min_date, min_value=min_date, max_value=max_date)
with col2:
    end_date = st.date_input("По", value=max_date, min_value=min_date, max_value=max_date)

# Фильтруем данные
mask = (df['datetime'].dt.date >= start_date) & (df['datetime'].dt.date <= end_date)
filtered_df = df[mask]

st.caption(f"Показано {len(filtered_df)} сообщений из {len(df)}")

# Графики
st.markdown("---")
col1, col2 = st.columns(2)

# График тональности по времени
with col1:
    st.subheader("📈 Динамика тональности")

    if 'sentiment' in filtered_df.columns:
        # Агрегация по дням
        daily = filtered_df.groupby(filtered_df['datetime'].dt.date)['sentiment'].value_counts(normalize=True).unstack(fill_value=0)
        daily.columns = [SENTIMENT_LABELS.get(c, c) for c in daily.columns]
        daily = daily.reset_index()
        daily['datetime'] = pd.to_datetime(daily['datetime'])

        fig = go.Figure()

        colors = {'Neutral': '#808080', 'Positive': '#2ecc71', 'Negative': '#e74c3c'}
        for col in ['Negative', 'Neutral', 'Positive']:
            if col in daily.columns:
                fig.add_trace(go.Scatter(
                    x=daily['datetime'],
                    y=daily[col],
                    name=col,
                    stackgroup='one',
                    line=dict(color=colors.get(col, '#333'))
                ))

        fig.update_layout(
            height=CHART_HEIGHT,
            yaxis_title="Доля",
            xaxis_title="Дата",
            legend=dict(orientation="h", yanchor="bottom", y=1.02)
        )

        st.plotly_chart(fig, width="stretch")

# Распределение тональности (pie chart)
with col2:
    st.subheader("🥧 Распределение тональности")

    if 'sentiment' in filtered_df.columns:
        sentiment_counts = filtered_df['sentiment'].value_counts()
        labels = [SENTIMENT_LABELS.get(i, f"Class {i}") for i in sentiment_counts.index]

        fig = px.pie(
            values=sentiment_counts.values,
            names=labels,
            color=labels,
            color_discrete_map={'Neutral': '#808080', 'Positive': '#2ecc71', 'Negative': '#e74c3c'},
            hole=0.4
        )
        fig.update_layout(height=CHART_HEIGHT)

        st.plotly_chart(fig, width="stretch")

# Топ-темы
st.markdown("---")
st.subheader("📝 Топ-темы")

if 'topic_id' in filtered_df.columns:
    topic_counts = filtered_df['topic_id'].value_counts().head(10)

    # Пытаемся загрузить названия тем
    try:
        from core.models import ChannelModels
        models = ChannelModels(selected_channel)
        models.load_all()
        topics_info = models.get_topics_info()

        labels = []
        for topic_id in topic_counts.index:
            label = models.get_topic_label(topic_id)
            labels.append(label)
    except:
        labels = [f"Тема {i}" for i in topic_counts.index]

    fig = px.bar(
        x=topic_counts.values,
        y=labels,
        orientation='h',
        labels={'x': 'Количество сообщений', 'y': 'Тема'}
    )
    fig.update_layout(height=CHART_HEIGHT, yaxis=dict(autorange="reversed"))

    st.plotly_chart(fig, width="stretch")

# Последние сообщения
st.markdown("---")
st.subheader("📋 Последние сообщения")

display_df = filtered_df.sort_values('datetime', ascending=False).head(20)[
    ['datetime', 'text', 'sentiment', 'topic_id']
].copy()

display_df['sentiment'] = display_df['sentiment'].map(SENTIMENT_LABELS)
display_df['text'] = display_df['text'].str[:200] + '...'

# Преобразуем topic_id в название темы
try:
    from core.models import ChannelModels
    models = ChannelModels(selected_channel)
    models.load_all()
    display_df['topic_id'] = display_df['topic_id'].apply(
        lambda x: f"Тема {int(x)+1}" if pd.notna(x) else "—"
    )
except:
    display_df['topic_id'] = display_df['topic_id'].apply(
        lambda x: f"Тема {int(x)+1}" if pd.notna(x) else "—"
    )

display_df.columns = ['Дата', 'Текст', 'Тональность', 'Тема']

st.dataframe(display_df, width="stretch", hide_index=True)
