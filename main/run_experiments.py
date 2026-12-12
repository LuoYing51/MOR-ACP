"""Public entry points. All calibration routes use signed scores."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
from importlib import import_module

ROOT = Path(__file__).resolve().parent
PACKAGE = 'mor_acp'
SIGNED = PACKAGE + '.shaci'
# Dispatch commands to their own training, calibration, ablation or reporting configurations.
# Both ablation commands share the engine; YAML selects the calibration subset.
ROUTES = {
    'point-forecast': ('pipelines.point_forecast.run_all', None),
    'restore-intervals': ('pipelines.calibration.restore_intervals', None),
    'shaci': (SIGNED + '.run_all', 'shaci.yaml'),
    'module-ablation': (SIGNED + '.module_ablation.run_all', 'module_ablation.yaml'),
    'calibration-ablation': (
        SIGNED + '.module_ablation.run_all',
        'calibration_ablation.yaml',
    ),
    'sensitivity': (SIGNED + '.sensitivity.run', 'sensitivity.yaml'),
    'check-inputs': (SIGNED + '.check_inputs', 'shaci.yaml'),
    'aggregate-full': (SIGNED + '.aggregate_results', 'shaci.yaml'),
    'aggregate-ablation': (
        SIGNED + '.module_ablation.aggregate_results',
        'module_ablation.yaml',
    ),
    'report': (SIGNED + '.module_ablation.results_report.run_report', None),
}
ALIASES = {
    'stage2': 'mor-mqr',
    'full': 'shaci',
    'ablation': 'module-ablation',
    'internal-ablation': 'calibration-ablation',
}


def train_stage2(arguments):
    # Train only MOR-MQR; calibration has its own signed launcher.

    config = import_module(PACKAGE + '.config')
    runner = import_module(PACKAGE + '.runner')
    parser = argparse.ArgumentParser(
        description='Train MOR-MQR; then use SHACI for signed calibration.'
    )
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/mor_mqr.yaml')
    parser.add_argument('--datasets', default='LA,Solar,Electricity')
    parser.add_argument('--variants', default='full')
    parser.add_argument('--seeds', default='42,52,62,72,82')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(arguments)
    # Validate requested experiment combinations before either execution or dry-run.
    cfg = config.load_config(args.config)
    datasets = [s.strip() for s in args.datasets.split(',')]
    variants = [s.strip() for s in args.variants.split(',')]
    seeds = [int(s.strip()) for s in args.seeds.split(',')]
    if (
        len(set(datasets)) != len(datasets)
        or len(set(variants)) != len(variants)
        or len(set(seeds)) != len(seeds)
        or not set(datasets) <= set(config.DATASETS)
        or not set(variants) <= set(config.STAGE2_VARIANTS)
        or not set(seeds) <= set(cfg['seeds'])
    ):
        parser.error('Select registered datasets, Stage2 variants and seeds.')
    for dataset in datasets:
        for variant in variants:
            for seed in seeds:
                command = runner.stage2_command(cfg, dataset, variant, seed)
                print(subprocess.list2cmdline(command), flush=True)
                # Train only when execution is requested and no matching completed artifact exists.
                if not args.dry_run and not runner.stage2_complete(
                    cfg, dataset, variant, seed
                ):
                    environment = os.environ.copy()
                    environment['PYTHONHASHSEED'] = str(seed)
                    environment['PYTHONUNBUFFERED'] = '1'
                    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['mor-mqr', *ROUTES, *ALIASES])
    # Parse only the task here so each module receives its own --help/options.
    if len(sys.argv) < 2 or sys.argv[1] in ('--help', '-h'):
        parser.parse_args()
        return
    args = parser.parse_args(sys.argv[1:2])
    rest = sys.argv[2:]
    task = ALIASES.get(args.task, args.task)
    if task == 'mor-mqr':
        train_stage2(rest)
        return
    module, config = ROUTES[task]
    command = [sys.executable, '-m', module]
    if config is not None and not any(
        s == '--config' or s.startswith('--config=') for s in rest
    ):
        command += ['--config', str(ROOT / 'configs' / config)]
    subprocess.run(command + rest, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
