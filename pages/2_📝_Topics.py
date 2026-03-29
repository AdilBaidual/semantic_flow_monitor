"""
Анализ тем (Topic Modeling)
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_channel_data_path, get_channel_topics_path, CHART_HEIGHT
from core.process_manager import get_process_manager
from core.models import ChannelModels

st.set_page_config(page_title="Темы", page_icon="📝", layout="wide")
st.title("📝 Анализ тем")

# Получаем менеджер процессов
manager = get_process_manager()
channels = manager.get_all_channels()

if not channels:
    st.info("Нет добавленных каналов.")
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

# Загружаем информацию о темах
try:
    models = ChannelModels(selected_channel)
    models.load_all()
    topics_info = models.get_topics_info()
except Exception as e:
    st.error(f"Ошибка загрузки моделей: {e}")
    topics_info = {}

# Информация о темах
st.markdown("---")
st.subheader("📊 Обнаруженные темы")

if topics_info and 'topics' in topics_info:
    topics = topics_info['topics']

    cols = st.columns(min(len(topics), 3))
    for i, topic in enumerate(topics):
        with cols[i % 3]:
            st.markdown(f"**Тема {topic['id'] + 1}**")
            st.caption(", ".join(topic['top_words'][:7]))
else:
    st.info("Информация о темах недоступна")

# Фильтр по времени
st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    min_date = df['datetime'].min().date()
    max_date = df['datetime'].max().date()
    start_date = st.date_input("С", value=min_date, min_value=min_date, max_value=max_date, key="topic_start")
with col2:
    end_date = st.date_input("По", value=max_date, min_value=min_date, max_value=max_date, key="topic_end")

mask = (df['datetime'].dt.date >= start_date) & (df['datetime'].dt.date <= end_date)
filtered_df = df[mask]

# Агрегация по времени
st.subheader("📈 Динамика тем по неделям")

time_window = st.selectbox("Временное окно", ["День", "Неделя"], index=1)
freq = "D" if time_window == "День" else "W"

if 'topic_id' in filtered_df.columns:
    # Группировка по времени и теме
    topic_dynamics = filtered_df.groupby([
        pd.Grouper(key='datetime', freq=freq),
        'topic_id'
    ]).size().unstack(fill_value=0)

    # Нормализация
    topic_dynamics_norm = topic_dynamics.div(topic_dynamics.sum(axis=1), axis=0)

    # Переименовываем колонки
    if topics_info and 'topics' in topics_info:
        topic_dynamics_norm.columns = [
            models.get_topic_label(c) for c in topic_dynamics_norm.columns
        ]

    fig = go.Figure()

    for col in topic_dynamics_norm.columns:
        fig.add_trace(go.Scatter(
            x=topic_dynamics_norm.index,
            y=topic_dynamics_norm[col],
            name=col[:30],
            stackgroup='one'
        ))

    fig.update_layout(
        height=CHART_HEIGHT + 100,
        yaxis_title="Доля",
        xaxis_title="Период",
        legend=dict(orientation="h", yanchor="bottom", y=-0.3)
    )

    st.plotly_chart(fig, width="stretch")

# Таблица топ-тем
st.markdown("---")
st.subheader("🏆 Топ-темы за период")

if 'topic_id' in filtered_df.columns:
    topic_stats = filtered_df.groupby('topic_id').agg({
        'id': 'count',
        'max_topic_prob': 'mean'
    }).reset_index()
    topic_stats.columns = ['topic_id', 'Сообщений', 'Средняя уверенность']
    topic_stats = topic_stats.sort_values('Сообщений', ascending=False)

    # Добавляем названия тем
    topic_stats['Тема'] = topic_stats['topic_id'].apply(
        lambda x: models.get_topic_label(x) if topics_info else f"Тема {x}"
    )

    topic_stats['Доля'] = (topic_stats['Сообщений'] / topic_stats['Сообщений'].sum() * 100).round(1).astype(str) + '%'
    topic_stats['Средняя уверенность'] = topic_stats['Средняя уверенность'].round(3)

    st.dataframe(
        topic_stats[['Тема', 'Сообщений', 'Доля', 'Средняя уверенность']],
        width="stretch",
        hide_index=True
    )

# Просмотр сообщений по теме
st.markdown("---")
st.subheader("🔍 Сообщения по теме")

if topics_info and 'topics' in topics_info:
    topic_options = {t['id']: t['label'] for t in topics_info['topics']}
    selected_topic = st.selectbox(
        "Выберите тему",
        options=list(topic_options.keys()),
        format_func=lambda x: topic_options[x]
    )

    topic_messages = filtered_df[filtered_df['topic_id'] == selected_topic].sort_values(
        'max_topic_prob', ascending=False
    ).head(20)

    for _, row in topic_messages.iterrows():
        with st.expander(f"{row['datetime'].strftime('%d.%m.%Y %H:%M')} | Уверенность: {row['max_topic_prob']:.2f}"):
            st.write(row['text'])
