from pathlib import Path
import os
import json
import math
from shared_logic.hid.reports import EMPTY_REPORT

__all__ = [
    'CODE_ROOT', 'PROJECT_ROOT', 'VERIFICATION_DIR', 'KEYSTROKE_DATA_DIR', 'ATTACK_DIR', 'ATTACK_SETUP_DIR', 'ATTACK_HARDWARE_DIR',
    'ATTACK_PI_SITE_DIR', 'ATTACK_RESULTS_DIR', 'PUF_DIR', 'PUF_RESULTS_DIR', 'DEVICE_REGISTRY_PATH', 'BLIND_RELAY_SCRIPT',
    'EMBEDDING_DATA_DIR', 'MODEL_DIR', 'EVALUATION_DATA_PATH',
    'VALIDATION_DATA_PATH', 'BOOTSTRAP_SAMPLES', 'CONFIDENCE_LEVEL',
    'META_PATH', 'CENTROID_PATH', 'RANDOM_SEED',
    'MAX_SECTION_LEN', 'MIN_SECTION_KEYSTROKES', 'MIN_SECTIONS', 'TRAIN_USERS', 'EVAL_USERS',
    'EPOCHS', 'KEY_VOCAB_SIZE', 'KEY_EMBEDDING_DIM', 'COSINE_SCALE', 'COSINE_MARGIN', 'BATCH_SIZE',
    'VALIDATION_SECTIONS_PER_USER', 'ENROLLMENT_SIZE', 'EMBEDDING_DIM', 'ENROLL_SIZES_TO_TEST',
    'EVAL_REPEATS', 'TARGET_USERS_COUNT', 'CALIBRATION_POOL_SIZE', 'CALIBRATION_USERS',
    'EXCLUDED_USERS', 'TRIALS_PER_PHRASE', 'PHRASES', 'HOST_PORT', 'SOCKET_TIMEOUT', 'SSH_TIMEOUT',
    'START_TIMEOUT', 'TRIAL_TIMEOUT', 'CAPTURE_DRAIN_SECONDS', 'HID_PATH', 'EMPTY_REPORT',
    'VERIFIER_SCRIPT', 'CENTROID_SCRIPT', 'PROFILE_SCRIPT', 'EVALUATE_ONLINE_SCRIPT',
    'OVERRIDE_FILE', 'REGISTRY_FILE', 'MASTER_RESULTS_CSV', 'TRAIN_DATA_PATH', 'ANALYSIS_RESULTS_DIR', 'PI_REPO_DIR',
    'OFFLINE_RESULTS_DIR', 'PUF_CHARACTERIZATION_DIR'
]

# 1. Global path settings
CODE_ROOT = next(
    (parent for parent in Path(__file__).resolve().parents
     if (parent / 'pyproject.toml').is_file() or (parent / '.git').exists()),
    Path(__file__).resolve().parent.parent,
)


def _environment_path(name, default, base):
    value = os.environ.get(f'KDB_{name}')
    if value is None:
        return default
    if not value.strip() or '\x00' in value:
        raise ValueError(f'KDB_{name} must be a non-empty path.')
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


PROJECT_ROOT = _environment_path('PROJECT_ROOT', CODE_ROOT, CODE_ROOT)

# Directory Structure
VERIFICATION_DIR = _environment_path('VERIFICATION_DIR', PROJECT_ROOT / 'verification_model', PROJECT_ROOT)
KEYSTROKE_DATA_DIR = _environment_path('KEYSTROKE_DATA_DIR', PROJECT_ROOT / 'data' / 'raw_aalto', PROJECT_ROOT)
ATTACK_DIR = _environment_path('ATTACK_DIR', PROJECT_ROOT / 'spoofing_evaluation', PROJECT_ROOT)
ATTACK_SETUP_DIR = _environment_path('ATTACK_SETUP_DIR', ATTACK_DIR, PROJECT_ROOT)
ATTACK_HARDWARE_DIR = _environment_path('ATTACK_HARDWARE_DIR', PROJECT_ROOT / 'experiments', PROJECT_ROOT)
ATTACK_PI_SITE_DIR = _environment_path('ATTACK_PI_SITE_DIR', PROJECT_ROOT / 'hardware' / 'raspberry_pi' / 'hil_injector', PROJECT_ROOT)
ATTACK_RESULTS_DIR = _environment_path('ATTACK_RESULTS_DIR', PROJECT_ROOT / 'results' / 'hil_campaigns', PROJECT_ROOT)
PUF_DIR = _environment_path('PUF_DIR', PROJECT_ROOT / 'timing_protection', PROJECT_ROOT)
PUF_RESULTS_DIR = _environment_path('PUF_RESULTS_DIR', PROJECT_ROOT / 'results' / 'private' / 'live_traces', PROJECT_ROOT)
DEVICE_REGISTRY_PATH = _environment_path('DEVICE_REGISTRY_PATH', PROJECT_ROOT / 'results' / 'private' / 'device_registry.json', PROJECT_ROOT)
EMBEDDING_DATA_DIR = _environment_path('EMBEDDING_DATA_DIR', PROJECT_ROOT / 'data' / 'processed_tensors', PROJECT_ROOT)
MODEL_DIR = _environment_path('MODEL_DIR', PROJECT_ROOT / 'results' / 'models', PROJECT_ROOT)
ANALYSIS_RESULTS_DIR = _environment_path('ANALYSIS_RESULTS_DIR', PROJECT_ROOT / 'results' / 'analysis_stage1', PROJECT_ROOT)
OFFLINE_RESULTS_DIR = _environment_path('OFFLINE_RESULTS_DIR', PROJECT_ROOT / 'results' / 'offline_5000u', PROJECT_ROOT)
PUF_CHARACTERIZATION_DIR = _environment_path('PUF_CHARACTERIZATION_DIR', PROJECT_ROOT / 'results' / 'puf_characterization', PROJECT_ROOT)
PI_REPO_DIR = os.environ.get('KDB_PI_REPO_DIR', '/home/pi/Spoofing-and-Anonymizing-Keystroke-Dynamics-Biometrics')

# Shared Data Files
# Validation users tune the model; the hold-out test users are used only for final reporting and the attack.
TRAIN_DATA_PATH = _environment_path('TRAIN_DATA_PATH', EMBEDDING_DATA_DIR / 'train.npz', PROJECT_ROOT)
VALIDATION_DATA_PATH = _environment_path('VALIDATION_DATA_PATH', EMBEDDING_DATA_DIR / 'eval_val.npz', PROJECT_ROOT)
EVALUATION_DATA_PATH = _environment_path('EVALUATION_DATA_PATH', EMBEDDING_DATA_DIR / 'eval_test.npz', PROJECT_ROOT)
META_PATH = _environment_path('META_PATH', EMBEDDING_DATA_DIR / 'meta.joblib', PROJECT_ROOT)
CENTROID_PATH = _environment_path('CENTROID_PATH', PROJECT_ROOT / 'results' / 'enrolled_templates' / 'centroid_u0.npy', PROJECT_ROOT)
OVERRIDE_FILE = _environment_path('OVERRIDE_FILE', PROJECT_ROOT / 'results' / 'private' / 'sweep_override.json', PROJECT_ROOT)
REGISTRY_FILE = _environment_path('REGISTRY_FILE', MODEL_DIR / 'sweep_registry.json', PROJECT_ROOT)
MASTER_RESULTS_CSV = _environment_path('MASTER_RESULTS_CSV', MODEL_DIR / 'sweep_master_results.csv', PROJECT_ROOT)

# 2. Model and data preparation
RANDOM_SEED = 42

MAX_SECTION_LEN = 100
MIN_SECTION_KEYSTROKES = 10
MIN_SECTIONS = 10

TRAIN_USERS = 20_000
EVAL_USERS = 400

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
TARGET_USERS_COUNT = 20
CALIBRATION_POOL_SIZE = 40

# User Segregation
CALIBRATION_USERS = list(range(1, CALIBRATION_POOL_SIZE + 1))
EXCLUDED_USERS = {0, *CALIBRATION_USERS}

# Attack Matrix
TRIALS_PER_PHRASE = 3
PHRASES = [
    'the careful researcher reads each sentence and records the timing of every key before the next experiment begins',
    'a quiet morning provides enough time to compare different writing patterns across several independent trials',
]

# Network & Server
HOST_PORT = 65432
SOCKET_TIMEOUT = 300
SSH_TIMEOUT = 30

START_TIMEOUT = 120
TRIAL_TIMEOUT = 300
CAPTURE_DRAIN_SECONDS = 0.2

HID_PATH = _environment_path('HID_PATH', Path('/dev/hidg0'), PROJECT_ROOT)

VERIFIER_SCRIPT = _environment_path('VERIFIER_SCRIPT', VERIFICATION_DIR / 'verification_server.py', PROJECT_ROOT)
CENTROID_SCRIPT = _environment_path('CENTROID_SCRIPT', VERIFICATION_DIR / 'enroll_user.py', PROJECT_ROOT)
PROFILE_SCRIPT = _environment_path('PROFILE_SCRIPT', ATTACK_SETUP_DIR / 'build_attacker_profile.py', PROJECT_ROOT)
EVALUATE_ONLINE_SCRIPT = _environment_path(
    'EVALUATE_ONLINE_SCRIPT', ATTACK_DIR / 'evaluate_hil_traces.py', PROJECT_ROOT
)
BLIND_RELAY_SCRIPT = _environment_path('BLIND_RELAY_SCRIPT', PUF_DIR / 'blind_relay_client.py', PROJECT_ROOT)

# 4. Sweep override settings
if OVERRIDE_FILE.exists():
    with OVERRIDE_FILE.open('r', encoding='utf-8') as _f:
        _override = json.load(_f)
    _allowed = {'MAX_SECTION_LEN', 'MIN_SECTION_KEYSTROKES', 'TRAIN_USERS', 'EVAL_USERS', 'EPOCHS',
                'EMBEDDING_DIM', 'COSINE_SCALE', 'COSINE_MARGIN'}
    if not isinstance(_override, dict) or set(_override) - _allowed:
        raise ValueError(f'Invalid sweep override keys in {OVERRIDE_FILE}; allowed: {sorted(_allowed)}.')
    for _name, _value in _override.items():
        if _name in {'COSINE_SCALE', 'COSINE_MARGIN'}:
            if type(_value) not in (int, float) or not math.isfinite(_value) or _value < 0:
                raise ValueError(f'Invalid value for {_name} in {OVERRIDE_FILE}: {_value!r}.')
            if _name == 'COSINE_SCALE' and _value == 0:
                raise ValueError(f'COSINE_SCALE must be positive in {OVERRIDE_FILE}.')
        elif type(_value) is not int or _value <= 0:
            raise ValueError(f'Invalid value for {_name} in {OVERRIDE_FILE}: {_value!r}.')
    globals().update(_override)