"""Check syntax, local imports, dynamic entry points and Hydra resources."""
from pathlib import Path
import ast
import importlib.util
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LOCAL = {'mor_acp', 'baselines', 'pipelines', 'lib', 'tests'}


def main():
    errors = []
    python_files = sorted(ROOT.rglob('*.py'))
    modules = {p.relative_to(ROOT).with_suffix('').as_posix().replace('/', '.').removesuffix('.__init__'): p
               for p in python_files}
    for path in python_files:
        relative = path.relative_to(ROOT)
        try:
            tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(relative))
        except SyntaxError as exc:
            errors.append(f'{relative}: {exc}')
            continue
        package = list(relative.parts[:-1])
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                prefix = '.'.join(package[:len(package) - node.level + 1]) if node.level else ''
                names = ['.'.join(part for part in (prefix, node.module) if part)]
            else:
                continue
            for name in names:
                if name.split('.')[0] in LOCAL and name not in modules and not (ROOT / name.replace('.', '/')).is_dir():
                    errors.append(f'{relative}: missing local import {name}')
    yaml_files = sorted((ROOT / 'config').rglob('*.yaml')) + sorted((ROOT / 'configs').glob('*.yaml'))
    for path in yaml_files:
        try:
            content = path.read_text(encoding='utf-8-sig')
            data = yaml.safe_load(content)
            if '/data/LY/' in content or 'HG_COREL_ACI' in content:
                errors.append(f'{path.relative_to(ROOT)}: private research path')
            for item in (data or {}).get('defaults', []):
                if item == '_self_':
                    continue
                candidates = [path.parent / f'{key}/{value}.yaml' for key, value in item.items()] if isinstance(item, dict) else [path.parent / (item + '.yaml')]
                for candidate in candidates:
                    if not candidate.is_file():
                        errors.append(f'{path.relative_to(ROOT)}: missing Hydra resource {candidate.name}')
        except (ValueError, yaml.YAMLError) as exc:
            errors.append(f'{path.relative_to(ROOT)}: {exc}')
    from run_experiments import ROUTES
    from mor_acp.train_mor_mqr import DATASET_CONFIGS, CONFIG_DIR
    from mor_acp.shaci.calibrate import _implementation_name
    entries = {value[0] for value in ROUTES.values()}
    entries.update(_implementation_name(dataset, no_hg=no_hg)
                   for dataset in DATASET_CONFIGS for no_hg in (False, True))
    for name in sorted(entries):
        if importlib.util.find_spec(name) is None:
            errors.append(f'Missing dynamic entry point {name}')
    for _, name in DATASET_CONFIGS.values():
        if not (CONFIG_DIR / (name + '.yaml')).is_file():
            errors.append(f'Missing training configuration {name}')
    for name in ('la', 'solar', 'elec'):
        if not (ROOT / 'config' / f'global_splits_{name}_time_safe_reviewed_no_tune.npz').is_file():
            errors.append(f'Missing reviewed split for {name}')
    print(f'Checked {len(python_files)} Python files, {len(yaml_files)} YAML files and {len(entries)} dynamic entry points.')
    for error in errors:
        print(error)
    print('PASS' if not errors else 'FAIL')
    return 0 if not errors else 1


if __name__ == '__main__':
    raise SystemExit(main())
