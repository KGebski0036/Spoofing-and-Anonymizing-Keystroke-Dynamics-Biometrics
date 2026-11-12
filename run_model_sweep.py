import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from settings import (
    EMBEDDING_DATA_DIR, ENCODER_PATH, MASTER_RESULTS_CSV, OVERRIDE_FILE,
    REGISTRY_FILE, VERIFICATION_DIR,
)
from shared_logic.model_metadata import model_metadata_path


# Definicja przestrzeni hiperparametrów
PARAM_GRID = {
    'MAX_SECTION_LEN': [60, 80, 100],
    'MIN_SECTION_KEYSTROKES': [10],
    'TRAIN_USERS': [5_000, 15_000, 30_000],
    'EPOCHS': [30, 40],
    'EMBEDDING_DIM': [64, 128, 256],
    'COSINE_SCALE': [15.0, 30.0],
    'COSINE_MARGIN': [0.1, 0.2]
}


def build_combinations(grid):
    keys, values = zip(*grid.items())
    return [dict(zip(keys, v)) for v in itertools.product(*values)]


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


def update_master_csv(config_id, config, results):
    file_exists = MASTER_RESULTS_CSV.exists()
    
    flat_rows = []
    for res in results:
        flat = {'config_id': config_id, **config, **res}
        flat_rows.append(flat)
        
    if not flat_rows:
        return

    headers = list(flat_rows[0].keys())
    
    with MASTER_RESULTS_CSV.open('a', encoding='utf-8') as f:
        if not file_exists:
            f.write(','.join(headers) + '\n')
        for row in flat_rows:
            f.write(','.join(str(row.get(h, '')) for h in headers) + '\n')


def run_subprocess(script_path):
    process = subprocess.run([sys.executable, '-u', str(script_path)])
    if process.returncode != 0:
        raise RuntimeError(f"Script {script_path.name} failed with exit code {process.returncode}")


def main():
    combinations = build_combinations(PARAM_GRID)
    total_models = len(combinations)
    registry = load_registry()
    
    print(f"INITIALIZING SWEEP: {total_models} configurations detected.", flush=True)
    
    with OVERRIDE_FILE.open('x', encoding='utf-8') as file:
        json.dump({}, file)
    try:
        for idx, config in enumerate(combinations, start=1):
            config_id = hash_config(config)
            progress = (idx / total_models) * 100
            
            if config_id in registry and registry[config_id].get('status') == 'completed':
                model_meta = EMBEDDING_DATA_DIR / f'meta_{config_id}.joblib'
                if not model_meta.is_file():
                    print(f"[{progress:5.1f}%] WARNING {config_id}: completed legacy model has no model-specific metadata.", flush=True)
                print(f"[{progress:5.1f}%] SKIPPING {config_id}: Already completed.", flush=True)
                continue
                
            print(f"[{progress:5.1f}%] BUILDING {config_id}: {config}", flush=True)
            
            with OVERRIDE_FILE.open('w', encoding='utf-8') as f:
                json.dump(config, f)
                
            start_time = time.time()
            try:
                run_subprocess(VERIFICATION_DIR / '1_prepare_embedding_data.py')
                run_subprocess(VERIFICATION_DIR / '2_train_embedding.py')
                
                results_path = EMBEDDING_DATA_DIR / 'open_set_results.json'
                with results_path.open('r', encoding='utf-8') as f:
                    results = json.load(f)
                    
                # Zapisanie udanego modelu i krzywych pod unikalną nazwą dla późniejszego wyboru
                data_dir = EMBEDDING_DATA_DIR
                model_src = ENCODER_PATH
                meta_src = model_metadata_path(model_src)
                if not model_src.is_file() or not meta_src.is_file():
                    raise FileNotFoundError('Training did not produce both an encoder and its metadata.')
                meta_src.replace(data_dir / f'meta_{config_id}.joblib')
                model_src.replace(data_dir / f'encoder_{config_id}.keras')
                with (data_dir / f'config_{config_id}.json').open('w', encoding='utf-8') as f:
                    json.dump(config, f, indent=2)
                curves_src = data_dir / 'open_set_curves.json'
                if curves_src.exists():
                    curves_src.replace(data_dir / f'curves_{config_id}.json')
                update_master_csv(config_id, config, results)
                registry[config_id] = {'status': 'completed', 'duration': time.time() - start_time, 'config': config}
                save_registry(registry)
                    
            except Exception as e:
                print(f"\nERROR running config {config_id}: {e}", flush=True)
                registry[config_id] = {'status': 'failed', 'error': str(e)}
                save_registry(registry)
                
    except KeyboardInterrupt:
        print("\nSWEEP INTERRUPTED. Progress saved to registry.", flush=True)
    finally:
        if OVERRIDE_FILE.exists():
            OVERRIDE_FILE.unlink()
        print("Sweep script exited.", flush=True)


if __name__ == '__main__':
    main()