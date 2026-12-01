import argparse
import hashlib
import csv
import itertools
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from config import (
    EMBEDDING_DATA_DIR, MODEL_DIR, ANALYSIS_RESULTS_DIR, MASTER_RESULTS_CSV, OVERRIDE_FILE,
    REGISTRY_FILE, VERIFICATION_DIR,
)
from shared_logic.biometrics.model_metadata import model_metadata_path


PARAM_GRID = {
    'MAX_SECTION_LEN': [60, 80, 100],
    'MIN_SECTION_KEYSTROKES': [10],
    'TRAIN_USERS': [30_000],
    'EVAL_USERS': [400],
    'EPOCHS': [40],
    'EMBEDDING_DIM': [64, 128, 256],
    'COSINE_SCALE': [15.0],
    'COSINE_MARGIN': [0.1],
}


def build_combinations(grid):
    keys, values = zip(*grid.items())
    return [dict(zip(keys, values)) for values in itertools.product(*values)]


def hash_config(config):
    config_str = json.dumps(config, sort_keys=True)
    return hashlib.md5(config_str.encode()).hexdigest()[:12]


def load_registry():
    if REGISTRY_FILE.exists():
        with REGISTRY_FILE.open('r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def save_registry(registry):
    with REGISTRY_FILE.open('w', encoding='utf-8') as f:
        json.dump(registry, f, indent=2)


def validate_master_csv(headers):
    if MASTER_RESULTS_CSV.exists():
        with MASTER_RESULTS_CSV.open('r', newline='', encoding='utf-8') as f:
            if next(csv.reader(f), None) != headers:
                raise ValueError(f'Incompatible results header in {MASTER_RESULTS_CSV}; choose a separate CSV.')


def update_master_csv(config_id, config, results):
    rows = [{'config_id': config_id, **config, **result} for result in results]
    if not rows:
        raise ValueError('No sweep results were produced.')
    headers = list(rows[0])
    if any(set(row) != set(headers) for row in rows):
        raise ValueError('Sweep result rows have inconsistent fields.')
    validate_master_csv(headers)
    file_exists = MASTER_RESULTS_CSV.exists()
    with MASTER_RESULTS_CSV.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def run_subprocess(script_path, *arguments):
    process = subprocess.run([sys.executable, '-u', str(script_path), *map(str, arguments)])
    if process.returncode != 0:
        raise RuntimeError(f"Script {script_path.name} failed with exit code {process.returncode}")


def main():
    combinations = build_combinations(PARAM_GRID)
    total_models = len(combinations)
    registry = load_registry()
    if MASTER_RESULTS_CSV.exists() and combinations:
        with MASTER_RESULTS_CSV.open('r', newline='', encoding='utf-8') as file:
            headers = next(csv.reader(file), [])
        expected_prefix = ['config_id', *combinations[0]]
        if headers[:len(expected_prefix)] != expected_prefix:
            raise ValueError(f'Incompatible results header in {MASTER_RESULTS_CSV}; choose a separate CSV.')
    
    print(f"INITIALIZING SWEEP: {total_models} configurations detected.", flush=True)
    
    EMBEDDING_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OVERRIDE_FILE.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
    MASTER_RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OVERRIDE_FILE.open('x', encoding='utf-8') as file:
        json.dump({}, file)
    failures = []
    try:
        for idx, config in enumerate(combinations, start=1):
            config_id = hash_config(config)
            progress = (idx / total_models) * 100
            
            if config_id in registry and registry[config_id].get('status') == 'completed':
                required = [
                    MODEL_DIR / f'encoder_{config_id}.keras',
                    MODEL_DIR / f'meta_{config_id}.joblib',
                    MODEL_DIR / f'config_{config_id}.json',
                ]
                missing = [str(path) for path in required if not path.is_file()]
                if missing:
                    raise FileNotFoundError(f'Completed configuration {config_id} is missing: {missing}')
                print(f"[{progress:5.1f}%] SKIPPING {config_id}: Already completed.", flush=True)
                continue
                
            print(f"[{progress:5.1f}%] BUILDING {config_id}: {config}", flush=True)
            
            with OVERRIDE_FILE.open('w', encoding='utf-8') as f:
                json.dump(config, f)
                
            start_time = time.time()
            try:
                data_dir = MODEL_DIR
                archived_paths = [
                    data_dir / f'{prefix}_{config_id}.{extension}'
                    for prefix, extension in (
                        ('encoder', 'keras'), ('meta', 'joblib'),
                        ('config', 'json'), ('curves', 'json'),
                    )
                ]
                if any(path.exists() for path in archived_paths):
                    raise FileExistsError(f'Archived artifacts for {config_id} already exist; inspect them before retrying.')
                run_subprocess(VERIFICATION_DIR / 'step1_prepare_dataset.py')
                with tempfile.TemporaryDirectory(prefix='sweep-model-', dir=data_dir) as temporary_dir:
                    model_src = Path(temporary_dir) / f'encoder_{config_id}.keras'
                    run_subprocess(VERIFICATION_DIR / 'step2_train_model.py', '--output', model_src)

                    results_path = ANALYSIS_RESULTS_DIR / 'open_set_results.json'
                    with results_path.open('r', encoding='utf-8') as f:
                        results = json.load(f)
                    if not results:
                        raise ValueError('No sweep results were produced.')
                    validate_master_csv(list({'config_id': config_id, **config, **results[0]}))

                    meta_src = model_metadata_path(model_src)
                    if not model_src.is_file() or not meta_src.is_file():
                        raise FileNotFoundError('Training did not produce both an encoder and its metadata.')
                    meta_src.replace(data_dir / f'meta_{config_id}.joblib')
                    model_src.replace(data_dir / f'encoder_{config_id}.keras')
                with (data_dir / f'config_{config_id}.json').open('w', encoding='utf-8') as f:
                    json.dump(config, f, indent=2)
                curves_src = ANALYSIS_RESULTS_DIR / 'open_set_curves.json'
                if curves_src.exists():
                    curves_src.replace(data_dir / f'curves_{config_id}.json')
                update_master_csv(config_id, config, results)
                registry[config_id] = {'status': 'completed', 'duration': time.time() - start_time, 'config': config}
                save_registry(registry)
                    
            except Exception as e:
                print(f"\nERROR running config {config_id}: {e}", flush=True)
                failures.append(config_id)
                registry[config_id] = {'status': 'failed', 'error': str(e)}
                save_registry(registry)
                
    except KeyboardInterrupt:
        print("\nSWEEP INTERRUPTED. Progress saved to registry.", flush=True)
    finally:
        if OVERRIDE_FILE.exists():
            OVERRIDE_FILE.unlink()
        print("Sweep script exited.", flush=True)
    if failures:
        raise RuntimeError(f"Sweep failed for configurations: {', '.join(failures)}")


if __name__ == '__main__':
    argparse.ArgumentParser(description='Run the verification model hyperparameter sweep.').parse_args()
    main()