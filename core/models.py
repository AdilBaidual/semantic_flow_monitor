"""
ML модели: TF-IDF, Sentiment (LogReg), NMF (Topic Modeling)
"""
import os
import json
from datetime import datetime
from typing import List, Tuple, Dict, Optional
import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import NMF
from sklearn.metrics.pairwise import cosine_similarity

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    TFIDF_NGRAM_RANGE, TFIDF_MIN_DF, TFIDF_MAX_DF, TFIDF_MAX_FEATURES,
    NMF_K_MIN, NMF_K_MAX, NMF_MAX_ITER, NMF_RANDOM_STATE, NMF_TOP_WORDS,
    SENTIMENT_DATASET_PATH, SENTIMENT_LABELS,
    get_channel_tfidf_path, get_channel_sentiment_path,
    get_channel_nmf_path, get_channel_topics_path
)
from core.preprocessor import preprocess_batch, preprocess_text


class ChannelModels:
    """
    Контейнер ML моделей для одного канала
    Каждый канал имеет свои изолированные модели
    """

    def __init__(self, channel_name: str):
        self.channel_name = channel_name

        # Пути к файлам моделей
        self.tfidf_path = get_channel_tfidf_path(channel_name)
        self.sentiment_path = get_channel_sentiment_path(channel_name)
        self.nmf_path = get_channel_nmf_path(channel_name)
        self.topics_path = get_channel_topics_path(channel_name)

        # Модели (загружаются лениво)
        self._tfidf: Optional[TfidfVectorizer] = None
        self._sentiment: Optional[LogisticRegression] = None
        self._nmf: Optional[NMF] = None
        self._topics_info: Optional[Dict] = None

        # Метаданные для переобучения
        self.last_nmf_train_date: Optional[datetime] = None
        self.nmf_k: int = 10  # Текущее число тем

    # =========================================================================
    # ЗАГРУЗКА / СОХРАНЕНИЕ МОДЕЛЕЙ
    # =========================================================================

    def load_all(self) -> bool:
        """Загрузка всех моделей с диска"""
        try:
            if os.path.exists(self.tfidf_path):
                self._tfidf = joblib.load(self.tfidf_path)
            if os.path.exists(self.sentiment_path):
                self._sentiment = joblib.load(self.sentiment_path)
            if os.path.exists(self.nmf_path):
                self._nmf = joblib.load(self.nmf_path)
            if os.path.exists(self.topics_path):
                with open(self.topics_path, 'r', encoding='utf-8') as f:
                    self._topics_info = json.load(f)
                    if 'last_train_date' in self._topics_info:
                        self.last_nmf_train_date = datetime.fromisoformat(
                            self._topics_info['last_train_date']
                        )
                    self.nmf_k = len(self._topics_info.get('topics', []))
            return True
        except Exception as e:
            print(f"❌ Ошибка загрузки моделей: {e}")
            return False

    def save_all(self):
        """Сохранение всех моделей на диск"""
        os.makedirs(os.path.dirname(self.tfidf_path), exist_ok=True)

        if self._tfidf:
            joblib.dump(self._tfidf, self.tfidf_path)
        if self._sentiment:
            joblib.dump(self._sentiment, self.sentiment_path)
        if self._nmf:
            joblib.dump(self._nmf, self.nmf_path)
        if self._topics_info:
            with open(self.topics_path, 'w', encoding='utf-8') as f:
                json.dump(self._topics_info, f, ensure_ascii=False, indent=2)

    def models_exist(self) -> bool:
        """Проверка существования всех моделей"""
        return all([
            os.path.exists(self.tfidf_path),
            os.path.exists(self.sentiment_path),
            os.path.exists(self.nmf_path)
        ])

    # =========================================================================
    # ОБУЧЕНИЕ МОДЕЛЕЙ (при создании канала)
    # =========================================================================

    def train_all(self, texts: List[str], clean_texts: List[str] = None):
        """
        Обучение всех моделей на начальных данных канала

        Args:
            texts: Оригинальные тексты сообщений
            clean_texts: Предобработанные тексты (если уже есть)
        """
        if clean_texts is None:
            clean_texts = preprocess_batch(texts)

        # Фильтруем пустые
        valid_indices = [i for i, t in enumerate(clean_texts) if t.strip()]
        clean_texts = [clean_texts[i] for i in valid_indices]

        if len(clean_texts) < 10:
            raise ValueError("Недостаточно данных для обучения (нужно минимум 10 текстов)")

        print(f"📊 Обучение моделей на {len(clean_texts)} текстах...")

        # 1. TF-IDF
        self._train_tfidf(clean_texts)

        # 2. Sentiment (на общем датасете)
        self._train_sentiment()

        # 3. NMF (на данных канала)
        self._train_nmf(clean_texts)

        # Сохраняем
        self.save_all()
        print("✅ Все модели обучены и сохранены")

    def _train_tfidf(self, clean_texts: List[str]):
        """Обучение TF-IDF векторизатора"""
        print("  → TF-IDF...")

        self._tfidf = TfidfVectorizer(
            ngram_range=TFIDF_NGRAM_RANGE,
            min_df=min(TFIDF_MIN_DF, max(1, len(clean_texts) // 10)),
            max_df=TFIDF_MAX_DF,
            max_features=TFIDF_MAX_FEATURES
        )
        self._tfidf.fit(clean_texts)

        vocab_size = len(self._tfidf.vocabulary_)
        print(f"     Словарь: {vocab_size} слов")

    def _train_sentiment(self):
        """Обучение Sentiment модели на общем датасете"""
        print("  → Sentiment (LogReg)...")

        if not os.path.exists(SENTIMENT_DATASET_PATH):
            raise FileNotFoundError(
                f"Датасет не найден: {SENTIMENT_DATASET_PATH}"
            )

        # Загружаем датасет
        df = pd.read_csv(SENTIMENT_DATASET_PATH)

        # Предобработка
        df['clean_text'] = df['text'].apply(preprocess_text)
        df = df[df['clean_text'].str.len() > 0]

        # TF-IDF трансформация (используем уже обученный)
        X = self._tfidf.transform(df['clean_text'])
        y = df['label']

        # Обучение
        self._sentiment = LogisticRegression(
            solver='lbfgs',
            max_iter=1000,
            class_weight='balanced',
            random_state=42
        )
        self._sentiment.fit(X, y)

        print(f"     Обучено на {len(df)} примерах")

    def _train_nmf(self, clean_texts: List[str]):
        """Обучение NMF с автоподбором числа тем"""
        print("  → NMF (Topic Modeling)...")

        # TF-IDF матрица
        tfidf_matrix = self._tfidf.transform(clean_texts)

        # Подбор оптимального k
        best_k = self._find_optimal_k(tfidf_matrix)
        self.nmf_k = best_k

        # Обучение NMF
        self._nmf = NMF(
            n_components=best_k,
            init='nndsvda',
            max_iter=NMF_MAX_ITER,
            random_state=NMF_RANDOM_STATE
        )
        self._nmf.fit(tfidf_matrix)

        # Извлекаем топ-слова для каждой темы
        self._topics_info = self._extract_topics_info()
        self.last_nmf_train_date = datetime.now()

        print(f"     Найдено {best_k} тем")

    def _find_optimal_k(self, tfidf_matrix) -> int:
        """Подбор оптимального числа тем k"""
        n_samples = tfidf_matrix.shape[0]

        # Ограничиваем диапазон k
        k_min = min(NMF_K_MIN, n_samples // 10)
        k_max = min(NMF_K_MAX, n_samples // 5)
        k_min = max(2, k_min)
        k_max = max(k_min + 1, k_max)

        best_k = k_min
        best_score = -1

        for k in range(k_min, k_max + 1):
            try:
                nmf = NMF(
                    n_components=k,
                    init='nndsvda',
                    max_iter=100,  # Быстрая проверка
                    random_state=NMF_RANDOM_STATE
                )
                W = nmf.fit_transform(tfidf_matrix)

                # Метрика: reconstruction error (меньше = лучше)
                # + штраф за слишком много тем
                reconstruction_err = nmf.reconstruction_err_
                score = -reconstruction_err - 0.01 * k  # Штраф за сложность

                if score > best_score:
                    best_score = score
                    best_k = k

            except Exception:
                continue

        return best_k

    def _extract_topics_info(self) -> Dict:
        """Извлечение информации о темах (топ-слова)"""
        feature_names = self._tfidf.get_feature_names_out()
        topics = []

        for topic_idx, topic_weights in enumerate(self._nmf.components_):
            top_indices = topic_weights.argsort()[:-NMF_TOP_WORDS-1:-1]
            top_words = [feature_names[i] for i in top_indices]

            topics.append({
                "id": topic_idx,
                "top_words": top_words,
                "label": f"Тема {topic_idx + 1}: {', '.join(top_words[:3])}"
            })

        return {
            "topics": topics,
            "last_train_date": datetime.now().isoformat(),
            "n_topics": len(topics)
        }

    # =========================================================================
    # ПРЕДСКАЗАНИЕ
    # =========================================================================

    def predict(self, texts: List[str]) -> Dict:
        """
        Предсказание тональности и тем для текстов

        Returns:
            {
                "sentiment": [0, 1, 2, ...],
                "sentiment_probs": [[p0, p1, p2], ...],
                "topic_ids": [0, 1, 2, ...],
                "topic_probs": [[p0, p1, ...], ...],
                "max_topic_probs": [0.8, 0.5, ...]
            }
        """
        if not texts:
            return self._empty_predictions()

        # Предобработка
        clean_texts = preprocess_batch(texts)

        # TF-IDF
        tfidf_matrix = self._tfidf.transform(clean_texts)

        # Sentiment
        sentiment_labels = self._sentiment.predict(tfidf_matrix)
        sentiment_probs = self._sentiment.predict_proba(tfidf_matrix)

        # Topics
        topic_probs = self._nmf.transform(tfidf_matrix)
        topic_ids = topic_probs.argmax(axis=1)
        max_topic_probs = topic_probs.max(axis=1)

        return {
            "clean_texts": clean_texts,
            "sentiment": sentiment_labels.tolist(),
            "sentiment_probs": sentiment_probs.tolist(),
            "topic_ids": topic_ids.tolist(),
            "topic_probs": topic_probs.tolist(),
            "max_topic_probs": max_topic_probs.tolist()
        }

    def _empty_predictions(self) -> Dict:
        """Пустой результат"""
        return {
            "clean_texts": [],
            "sentiment": [],
            "sentiment_probs": [],
            "topic_ids": [],
            "topic_probs": [],
            "max_topic_probs": []
        }

    # =========================================================================
    # ПЕРЕОБУЧЕНИЕ NMF
    # =========================================================================

    def retrain_nmf(self, clean_texts: List[str]):
        """
        Переобучение NMF на новых данных

        Args:
            clean_texts: Все предобработанные тексты канала
        """
        if len(clean_texts) < 50:
            print("⚠️ Недостаточно данных для переобучения NMF")
            return

        print(f"🔄 Переобучение NMF для {self.channel_name}...")

        # Сохраняем старые компоненты для маппинга
        old_components = self._nmf.components_.copy() if self._nmf else None

        # Переобучаем
        self._train_nmf(clean_texts)

        # Маппинг старых тем на новые
        if old_components is not None:
            self._map_topics(old_components, self._nmf.components_)

        # Сохраняем
        joblib.dump(self._nmf, self.nmf_path)
        with open(self.topics_path, 'w', encoding='utf-8') as f:
            json.dump(self._topics_info, f, ensure_ascii=False, indent=2)

        print(f"✅ NMF переобучен: {self.nmf_k} тем")

    def _map_topics(self, old_H: np.ndarray, new_H: np.ndarray):
        """Маппинг старых тем на новые по косинусному сходству"""
        similarity = cosine_similarity(old_H, new_H)

        # Жадный маппинг (для простоты)
        mapping = {}
        for old_idx in range(len(old_H)):
            new_idx = similarity[old_idx].argmax()
            mapping[old_idx] = int(new_idx)

        self._topics_info['topic_mapping'] = mapping

    # =========================================================================
    # МЕТРИКИ ДЛЯ ТРИГГЕРОВ ПЕРЕОБУЧЕНИЯ
    # =========================================================================

    def get_vocabulary(self) -> set:
        """Получение словаря TF-IDF"""
        if self._tfidf:
            return set(self._tfidf.vocabulary_.keys())
        return set()

    def get_topics_info(self) -> Dict:
        """Получение информации о темах"""
        return self._topics_info or {}

    def get_topic_label(self, topic_id: int) -> str:
        """Получение метки темы по ID"""
        if self._topics_info and 'topics' in self._topics_info:
            topics = self._topics_info['topics']
            if 0 <= topic_id < len(topics):
                return topics[topic_id].get('label', f'Тема {topic_id}')
        return f'Тема {topic_id}'
