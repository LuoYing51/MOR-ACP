"""Shared data, training and calibration primitives."""
from pathlib import Path

import yaml

_root = Path(__file__).resolve().parents[1]
with (_root / 'configs' / 'paths.yaml').open(encoding='utf-8') as _handle:
    config = yaml.safe_load(_handle)
for _key in ('config_dir', 'data_dir', 'logs_dir', 'residuals_dir'):
    _path = Path(config[_key]).expanduser()
    config[_key] = str(_path if _path.is_absolute() else _root / _path)
