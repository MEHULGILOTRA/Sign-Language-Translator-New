import os as _os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent

DATA_DIR      = PROJECT_ROOT / "data"
LANDMARKS_DIR = PROJECT_ROOT / "landmarks"
MODELS_DIR    = PROJECT_ROOT / "models"
LOGS_DIR      = PROJECT_ROOT / "logs"

ALPHA_LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NUMBER_LABELS = [str(i) for i in range(10)]
WORD_LABELS = [
    "Hello", "ThankYou", "Please", "Sorry", "Yes",
    "No", "ILoveYou", "Good", "Bad", "Help",
    "More", "Stop", "Eat", "Drink", "Where",
]
ALL_LABELS = ALPHA_LABELS + NUMBER_LABELS + WORD_LABELS  # 51

ASL_ALPHABET_ZIP_URL = (
    "https://github.com/grassknoted/Modified-ASL-Dataset/archive/refs/heads/master.zip"
)
WLASL_JSON_URL = (
    "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"
)
SIGN_GESTURE_ZIP_URL = (
    "https://github.com/ardamavi/Sign-Language-Digits-Dataset/archive/refs/heads/master.zip"
)

SAMPLES_PER_CLASS = 300
MIN_SAMPLES       = 50

# 2 hands tracked for annotation; classification uses the primary hand only
MP_MAX_NUM_HANDS            = 2
MP_MIN_DETECTION_CONFIDENCE = 0.7
MP_MIN_TRACKING_CONFIDENCE  = 0.5

NOISE_AUGMENTATION_COPIES = 3
NOISE_STD                 = 0.005

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42

RF_N_ESTIMATORS = 300
SVM_C           = 10.0

RF_MODEL_PATH            = MODELS_DIR / "rf_classifier.pkl"
LABEL_ENCODER_PATH       = MODELS_DIR / "label_encoder.pkl"
SCALER_PATH              = MODELS_DIR / "scaler.pkl"
MODEL_METADATA_PATH      = MODELS_DIR / "model_metadata.json"
HAND_LANDMARKER_PATH     = MODELS_DIR / "hand_landmarker.task"
HAND_LANDMARKER_URL      = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

CONFIDENCE_THRESHOLD = 0.60
SMOOTHING_WINDOW     = 5

TTS_DEBOUNCE_SECONDS = 2.0
TTS_RATE             = 150

API_HOST   = "0.0.0.0"
API_PORT   = 8000
WS_MAX_FPS = 10

WORD_BOUNDARY_SECONDS = 1.5

API_KEY: str = _os.environ.get("API_KEY", "")

AUDIO_EXPORT_DIR = PROJECT_ROOT / "exports"
