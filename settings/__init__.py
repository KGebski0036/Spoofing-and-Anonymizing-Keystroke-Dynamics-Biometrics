from pathlib import Path
import json

__all__ = [
    'PROJECT_ROOT', 'VERIFICATION_DIR', 'KEYSTROKE_DATA_DIR', 'ATTACK_DIR', 'ATTACK_SETUP_DIR', 'ATTACK_HARDWARE_DIR',
    'ATTACK_PI_SITE_DIR', 'ATTACK_RESULTS_DIR', 'EMBEDDING_DATA_DIR', 'EVALUATION_DATA_PATH',
    'VALIDATION_DATA_PATH', 'BOOTSTRAP_SAMPLES', 'CONFIDENCE_LEVEL',
    'META_PATH', 'ENCODER_PATH', 'CENTROID_PATH', 'ATTACK_CONFIG_PATH', 'RANDOM_SEED',
    'MAX_SECTION_LEN', 'MIN_SECTION_KEYSTROKES', 'MIN_SECTIONS', 'TRAIN_USERS', 'EVAL_USERS',
    'EPOCHS', 'KEY_VOCAB_SIZE', 'KEY_EMBEDDING_DIM', 'COSINE_SCALE', 'COSINE_MARGIN', 'BATCH_SIZE',
    'VALIDATION_SECTIONS_PER_USER', 'ENROLLMENT_SIZE', 'EMBEDDING_DIM', 'ENROLL_SIZES_TO_TEST',
    'EVAL_REPEATS', 'TARGET_USERS_COUNT', 'CALIBRATION_POOL_SIZE', 'CALIBRATION_USERS',
    'EXCLUDED_USERS', 'TRIALS_PER_PHRASE', 'PHRASES', 'HOST_PORT', 'SOCKET_TIMEOUT', 'SSH_TIMEOUT',
    'START_TIMEOUT', 'TRIAL_TIMEOUT', 'CAPTURE_DRAIN_SECONDS', 'HID_PATH', 'EMPTY_REPORT',
    'VERIFIER_SCRIPT', 'CENTROID_SCRIPT', 'PROFILE_SCRIPT', 'EVALUATE_ONLINE_SCRIPT'
]

# 1. Global path settings
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Directory Structure
VERIFICATION_DIR = PROJECT_ROOT / '2_verification_model'
KEYSTROKE_DATA_DIR = VERIFICATION_DIR / "raw_data"
ATTACK_DIR = PROJECT_ROOT / '3_spoofing_attack'
ATTACK_SETUP_DIR = ATTACK_DIR / '1_setup_and_enrollment'
ATTACK_HARDWARE_DIR = ATTACK_DIR / '2_hardware_attack'
ATTACK_PI_SITE_DIR = ATTACK_DIR / 'raspberry_site'
ATTACK_RESULTS_DIR = PROJECT_ROOT / 'spoofing_results'
EMBEDDING_DATA_DIR = VERIFICATION_DIR / 'embedding_data'

# Shared Data Files
# Validation users tune the model; the hold-out test users are used only for final reporting and the attack.
VALIDATION_DATA_PATH = EMBEDDING_DATA_DIR / 'eval_val.npz'
EVALUATION_DATA_PATH = EMBEDDING_DATA_DIR / 'eval_test.npz'
META_PATH = EMBEDDING_DATA_DIR / 'meta.joblib'
ENCODER_PATH = EMBEDDING_DATA_DIR / 'typing_encoder.keras'
CENTROID_PATH = ATTACK_RESULTS_DIR / 'biometric_centroid_0.npy'
ATTACK_CONFIG_PATH = ATTACK_DIR / 'attack_config.json'

# 2. Model and data preparation
RANDOM_SEED = 42

MAX_SECTION_LEN = 80
MIN_SECTION_KEYSTROKES = 10
MIN_SECTIONS = 10

TRAIN_USERS = 20_000
EVAL_USERS = 80

# Training Hyperparameters
EPOCHS = 40
KEY_VOCAB_SIZE = 257
KEY_EMBEDDING_DIM = 16
COSINE_SCALE = 30.0
COSINE_MARGIN = 0.1
BATCH_SIZE = 256
VALIDATION_SECTIONS_PER_USER = 2

# Verification Config
ENROLLMENT_SIZE = 8
EMBEDDING_DIM = 128
ENROLL_SIZES_TO_TEST = (1, 3, 5, 8)
EVAL_REPEATS = 20
BOOTSTRAP_SAMPLES = 200
CONFIDENCE_LEVEL = 0.95


# 3. Spoofing attack settings
TARGET_USERS_COUNT = 10
CALIBRATION_POOL_SIZE = 40

# User Segregation
CALIBRATION_USERS = list(range(1, CALIBRATION_POOL_SIZE + 1))
EXCLUDED_USERS = {0, *CALIBRATION_USERS}

# Attack Matrix
TRIALS_PER_PHRASE = 4
PHRASES = [
    'the careful researcher reads each sentence and records the timing of every key before the next experiment begins',
    'a quiet morning provides enough time to compare different writing patterns across several independent trials',
]

# Network & Server
HOST_PORT = 65432
SOCKET_TIMEOUT = 120
SSH_TIMEOUT = 30

START_TIMEOUT = 120
TRIAL_TIMEOUT = 300
CAPTURE_DRAIN_SECONDS = 0.2

HID_PATH = Path('/dev/hidg0')
EMPTY_REPORT = bytes(8)

VERIFIER_SCRIPT = ATTACK_HARDWARE_DIR / 'start_verification_server.py'
CENTROID_SCRIPT = ATTACK_SETUP_DIR / 'generate_centroid_for_user.py'
PROFILE_SCRIPT = ATTACK_SETUP_DIR / 'generate_profile.py'
EVALUATE_ONLINE_SCRIPT = ATTACK_DIR / '3_diagnostic_and_analitic' / 'evaluate_online.py'

# 4. Sweep override settings
OVERRIDE_FILE = PROJECT_ROOT / 'sweep_override.json'
if OVERRIDE_FILE.exists():
    try:
        with OVERRIDE_FILE.open('r', encoding='utf-8') as _f:
            globals().update(json.load(_f))
    except Exception:
        pass