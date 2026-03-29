"""
Анализ тональности (Sentiment Analysis)
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_channel_data_path, SENTIMENT_LABELS, CHART_HEIGHT, TOP_POSTS_DEFAULT
from core.process_manager import get_process_manager

st.set_page_config(page_title="Тональность", page_icon="😊", layout="wide")
st.title("😊 Анализ тональности")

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

# Фильтр по времени
st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    min_date = df['datetime'].min().date()
    max_date = df['datetime'].max().date()
    start_date = st.date_input("С", value=min_date, min_value=min_date, max_value=max_date, key="sent_start")
with col2:
    end_date = st.date_input("По", value=max_date, min_value=min_date, max_value=max_date, key="sent_end")

mask = (df['datetime'].dt.date >= start_date) & (df['datetime'].dt.date <= end_date)
filtered_df = df[mask]

# Метрики
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)

if 'sentiment' in filtered_df.columns:
    sentiment_counts = filtered_df['sentiment'].value_counts()
    total = len(filtered_df)

    with col1:
        neutral_pct = sentiment_counts.get(0, 0) / total * 100 if total > 0 else 0
        st.metric("😐 Нейтральные", f"{neutral_pct:.1f}%")

    with col2:
        positive_pct = sentiment_counts.get(1, 0) / total * 100 if total > 0 else 0
        st.metric("😊 Позитивные", f"{positive_pct:.1f}%")

    with col3:
        negative_pct = sentiment_counts.get(2, 0) / total * 100 if total > 0 else 0
        st.metric("😠 Негативные", f"{negative_pct:.1f}%")

    with col4:
        # "Эмоциональная температура" — среднее значение sentiment
        avg_sentiment = filtered_df['sentiment'].mean()
        if avg_sentiment < 0.7:
            temp_text = "🟢 Спокойно"
        elif avg_sentiment < 1.3:
            temp_text = "🟡 Нейтрально"
        else:
            temp_text = "🔴 Напряжённо"
        st.metric("Температура", temp_text)

# Графики
st.markdown("---")
col1, col2 = st.columns(2)

with col1:
    st.subheader("📈 Динамика тональности")

    time_window = st.selectbox("Временное окно", ["День", "Неделя"], index=1, key="sent_window")
    freq = "D" if time_window == "День" else "W"

    # Агрегация
    daily = filtered_df.groupby(pd.Grouper(key='datetime', freq=freq))['sentiment'].value_counts(normalize=True).unstack(fill_value=0)
    daily.columns = [SENTIMENT_LABELS.get(c, c) for c in daily.columns]

    fig = go.Figure()

    colors = {'Neutral': '#808080', 'Positive': '#2ecc71', 'Negative': '#e74c3c'}
    for col in ['Negative', 'Neutral', 'Positive']:
        if col in daily.columns:
            fig.add_trace(go.Scatter(
                x=daily.index,
                y=daily[col],
                name=col,
                fill='tozeroy' if col == 'Negative' else None,
                line=dict(color=colors.get(col))
            ))

    fig.update_layout(
        height=CHART_HEIGHT,
        yaxis_title="Доля",
        xaxis_title="Период",
        legend=dict(orientation="h", yanchor="bottom", y=1.02)
    )

    st.plotly_chart(fig, width="stretch")

with col2:
    st.subheader("🌡️ Эмоциональная температура")

    # Gauge chart для средней тональности
    avg_sent = filtered_df['sentiment'].mean() if 'sentiment' in filtered_df.columns else 1

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=avg_sent,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Средняя тональность"},
        gauge={
            'axis': {'range': [0, 2], 'tickvals': [0, 1, 2], 'ticktext': ['Neutral', 'Positive', 'Negative']},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 0.7], 'color': '#2ecc71'},
                {'range': [0.7, 1.3], 'color': '#f1c40f'},
                {'range': [1.3, 2], 'color': '#e74c3c'}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': avg_sent
            }
        }
    ))

    fig.update_layout(height=CHART_HEIGHT)
    st.plotly_chart(fig, width="stretch")

# Топ негативных/позитивных постов
st.markdown("---")
col1, col2 = st.columns(2)

top_n = st.slider("Количество постов", 5, 30, TOP_POSTS_DEFAULT)

with col1:
    st.subheader("😠 Топ негативных постов")

    if 'prob_neg' in filtered_df.columns:
        negative_posts = filtered_df.nlargest(top_n, 'prob_neg')[['datetime', 'text', 'prob_neg']]

        for _, row in negative_posts.iterrows():
            prob = row['prob_neg']
            date = row['datetime'].strftime('%d.%m.%Y %H:%M')

            with st.expander(f"🔴 {prob:.0%} негатива | {date}"):
                st.write(row['text'])

with col2:
    st.subheader("😊 Топ позитивных постов")

    if 'prob_pos' in filtered_df.columns:
        positive_posts = filtered_df.nlargest(top_n, 'prob_pos')[['datetime', 'text', 'prob_pos']]

        for _, row in positive_posts.iterrows():
            prob = row['prob_pos']
            date = row['datetime'].strftime('%d.%m.%Y %H:%M')

            with st.expander(f"🟢 {prob:.0%} позитива | {date}"):
                st.write(row['text'])

# Сравнение периодов
st.markdown("---")
st.subheader("⚖️ Сравнение периодов")

st.info("Выберите событие (дату) и сравните тональность до и после")

col1, col2 = st.columns(2)

with col1:
    event_date = st.date_input(
        "Дата события",
        value=max_date,
        min_value=min_date,
        max_value=max_date,
        key="event_date"
    )

with col2:
    days_range = st.slider("Дней до/после", 1, 30, 7)

# Фильтруем данные до и после события
from datetime import timedelta

# Приводим к timezone-aware если данные имеют timezone
event_datetime = pd.Timestamp(event_date)
if df['datetime'].dt.tz is not None:
    event_datetime = event_datetime.tz_localize(df['datetime'].dt.tz)

before_mask = (df['datetime'] >= event_datetime - timedelta(days=days_range)) & (df['datetime'] < event_datetime)
after_mask = (df['datetime'] >= event_datetime) & (df['datetime'] < event_datetime + timedelta(days=days_range))

before_df = df[before_mask]
after_df = df[after_mask]

if len(before_df) > 0 and len(after_df) > 0:
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**До события**")
        if 'sentiment' in before_df.columns:
            before_neg = (before_df['sentiment'] == 2).mean() * 100
            st.metric("Негатив", f"{before_neg:.1f}%")

    with col2:
        st.markdown("**После события**")
        if 'sentiment' in after_df.columns:
            after_neg = (after_df['sentiment'] == 2).mean() * 100
            st.metric("Негатив", f"{after_neg:.1f}%")

    with col3:
        st.markdown("**Изменение**")
        delta = after_neg - before_neg
        st.metric("Δ Негатив", f"{delta:+.1f}%", delta_color="inverse")
else:
    st.warning("Недостаточно данных для сравнения периодов")
