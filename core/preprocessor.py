"""
Предобработка текста: очистка, лемматизация
Использует библиотеки: clean-text, nltk, pymorphy3, razdel
"""
from typing import List
from cleantext import clean
import pymorphy3
from razdel import tokenize
import nltk

# Загрузка стоп-слов при первом импорте
try:
    from nltk.corpus import stopwords
    STOP_WORDS = set(stopwords.words('russian'))
except LookupError:
    nltk.download('stopwords', quiet=True)
    from nltk.corpus import stopwords
    STOP_WORDS = set(stopwords.words('russian'))

# Морфологический анализатор
morph = pymorphy3.MorphAnalyzer()


def clean_text(text: str) -> str:
    """
    Очистка текста с помощью clean-text

    Удаляет: URL, email, телефоны, эмодзи, пунктуацию, числа
    """
    if not text:
        return ""

    cleaned = clean(
        text,
        lower=True,
        to_ascii=False,  # НЕ транслитерировать кириллицу!
        no_urls=True,
        no_emails=True,
        no_phone_numbers=True,
        no_numbers=True,
        no_digits=True,
        no_currency_symbols=True,
        no_punct=True,
        no_emoji=True,
        replace_with_url="",
        replace_with_email="",
        replace_with_phone_number="",
        replace_with_number="",
        replace_with_digit="",
        replace_with_currency_symbol="",
        replace_with_punct="",
        lang="ru"
    )

    return cleaned.strip()


def lemmatize(text: str) -> str:
    """
    Лемматизация текста (приведение к начальной форме)
    """
    if not text:
        return ""

    tokens = [token.text for token in tokenize(text)]
    lemmas = []

    for token in tokens:
        if len(token) < 2:
            continue
        if token in STOP_WORDS:
            continue

        parsed = morph.parse(token)
        if parsed:
            lemma = parsed[0].normal_form
            if lemma not in STOP_WORDS and len(lemma) >= 2:
                lemmas.append(lemma)

    return ' '.join(lemmas)


def preprocess_text(text: str) -> str:
    """
    Полная предобработка: очистка + лемматизация
    """
    cleaned = clean_text(text)
    lemmatized = lemmatize(cleaned)
    return lemmatized


def preprocess_batch(texts: List[str]) -> List[str]:
    """
    Батчевая предобработка списка текстов
    """
    return [preprocess_text(text) for text in texts]


def get_word_count(text: str) -> int:
    """Количество слов в тексте"""
    if not text:
        return 0
    return len(text.split())


def calculate_oov_ratio(texts: List[str], vocabulary: set) -> float:
    """
    Расчёт доли OOV (Out-of-Vocabulary) слов
    """
    if not texts or not vocabulary:
        return 0.0

    total_words = 0
    oov_words = 0

    for text in texts:
        words = text.split()
        total_words += len(words)
        oov_words += sum(1 for w in words if w not in vocabulary)

    if total_words == 0:
        return 0.0

    return oov_words / total_words
