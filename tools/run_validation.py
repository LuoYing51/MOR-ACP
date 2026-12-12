"""Run all checked-in numerical and protocol tests without writing reports."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    modules = sorted(
        path.relative_to(ROOT).with_suffix('').as_posix().replace('/', '.')
        for folder in ('mor_acp', 'pipelines', 'tests')
        for path in (ROOT / folder).rglob('test_*.py')
    )
    suite = unittest.defaultTestLoader.loadTestsFromNames(modules)
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
