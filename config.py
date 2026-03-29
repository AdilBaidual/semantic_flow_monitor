import os
from dotenv import load_dotenv

load_dotenv()

PROCESS_INTERVAL_SECONDS = 60
INITIAL_MESSAGES_LIMIT = 1000

TG_API_ID = int(os.getenv("TG_API_ID", "0"))
TG_API_HASH = os.getenv("TG_API_HASH", "")
TG_SESSION_NAME = "semantic_monitor"

TG_REQUEST_DELAY = 1.0

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHANNELS_DIR = os.path.join(BASE_DIR, "channels")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
TRAINING_DATA_DIR = os.path.join(BASE_DIR, "training_data")

SENTIMENT_DATASET_PATH = os.path.join(TRAINING_DATA_DIR, "sentiment_dataset.csv")
MONITORS_STATE_FILE = os.path.join(BASE_DIR, "monitors_state.json")

def get_channel_dir(channel_name: str) -> str:
    return os.path.join(CHANNELS_DIR, channel_name)

def get_channel_data_path(channel_name: str) -> str:
    return os.path.join(get_channel_dir(channel_name), "data.csv")

def get_channel_tfidf_path(channel_name: str) -> str:
    return os.path.join(get_channel_dir(channel_name), "tfidf.pkl")

def get_channel_sentiment_path(channel_name: str) -> str:
    return os.path.join(get_channel_dir(channel_name), "sentiment.pkl")

def get_channel_nmf_path(channel_name: str) -> str:
    return os.path.join(get_channel_dir(channel_name), "nmf.pkl")

def get_channel_topics_path(channel_name: str) -> str:
    return os.path.join(get_channel_dir(channel_name), "topics.json")

def get_channel_state_path(channel_name: str) -> str:
    return os.path.join(get_channel_dir(channel_name), "state.json")

TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 3
TFIDF_MAX_DF = 0.9
TFIDF_MAX_FEATURES = 10000

NMF_K_MIN = 5
NMF_K_MAX = 15
NMF_MAX_ITER = 300
NMF_RANDOM_STATE = 42
NMF_TOP_WORDS = 10

NMF_RETRAIN_DAYS = 14
NMF_LOW_CONFIDENCE_THRESHOLD = 0.12
NMF_LOW_CONFIDENCE_RATIO = 0.20
NMF_OOV_THRESHOLD = 0.15

SENTIMENT_LABELS = {
    0: "Neutral",
    1: "Positive",
    2: "Negative"
}

TIME_WINDOW_DAY = "D"
TIME_WINDOW_WEEK = "W"
DEFAULT_TIME_WINDOW = TIME_WINDOW_WEEK

TOP_POSTS_DEFAULT = 10
CHART_HEIGHT = 400
