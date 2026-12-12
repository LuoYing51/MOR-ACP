"""Pure numerical helpers shared by the Stage-1 scale audit tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


QUANTILES = (0.0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1.0)


class StreamingNumericSummary:
    """Exact moments/extrema plus bounded deterministic samples for quantiles."""

    def __init__(self, sample_per_chunk: int = 4096):
        self.sample_per_chunk = int(sample_per_chunk)
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.minimum = np.inf
        self.maximum = -np.inf
        self.zeros = 0
        self.negatives = 0
        self.samples = []

    def update(self, values, mask=None) -> None:
        array = np.asarray(values, dtype=np.float64)
        selected = np.isfinite(array)
        if mask is not None:
            selected &= np.asarray(mask, dtype=bool).reshape(array.shape)
        flat = array[selected]
        if not flat.size:
            return
        batch_count = int(flat.size)
        batch_mean = float(flat.mean())
        batch_m2 = float(np.square(flat - batch_mean).sum())
        delta = batch_mean - self.mean
        combined = self.count + batch_count
        self.mean += delta * batch_count / combined
        self.m2 += batch_m2 + delta * delta * self.count * batch_count / combined
        self.count = combined
        self.minimum = min(self.minimum, float(flat.min()))
        self.maximum = max(self.maximum, float(flat.max()))
        self.zeros += int(np.count_nonzero(flat == 0))
        self.negatives += int(np.count_nonzero(flat < 0))
        sample_size = min(batch_count, self.sample_per_chunk)
        positions = np.linspace(0, batch_count - 1, sample_size, dtype=np.int64)
        self.samples.append(flat[positions])

    def result(self) -> dict[str, Any]:
        if not self.count:
            return {"count": 0}
        sample = np.concatenate(self.samples) if self.samples else np.asarray([self.mean])
        quantiles = np.quantile(sample, QUANTILES)
        return {
            "count": int(self.count),
            "mean": float(self.mean),
            "std": float(np.sqrt(max(self.m2 / self.count, 0.0))),
            "min": float(self.minimum),
            "max": float(self.maximum),
            "quantiles": {
                f"q{100 * q:g}": float(value) for q, value in zip(QUANTILES, quantiles)
            },
            "quantiles_exact": bool(len(sample) == self.count),
            "quantile_sample_count": int(len(sample)),
            "zero_fraction": float(self.zeros / self.count),
            "negative_fraction": float(self.negatives / self.count),
        }


class StreamingComparison:
    """All-value allclose/error audit with bounded samples for error percentiles."""

    def __init__(self, rtol: float = 1.0e-5, atol: float = 1.0e-6,
                 sample_per_chunk: int = 4096):
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.sample_per_chunk = int(sample_per_chunk)
        self.shape_match = True
        self.count = 0
        self.error_sum = 0.0
        self.max_abs_error = 0.0
        self.max_relative_error = 0.0
        self.allclose = True
        self.nonfinite_requested_count = 0
        self.error_samples = []
        self.relative_samples = []

    def update(self, actual, expected, mask=None) -> None:
        actual = np.asarray(actual, dtype=np.float64)
        expected = np.asarray(expected, dtype=np.float64)
        if actual.shape != expected.shape:
            self.shape_match = False
            self.allclose = False
            return
        requested = np.ones(actual.shape, dtype=bool)
        if mask is not None:
            requested = np.asarray(mask, dtype=bool).reshape(actual.shape)
        finite = np.isfinite(actual) & np.isfinite(expected)
        invalid = requested & ~finite
        self.nonfinite_requested_count += int(invalid.sum())
        if invalid.any():
            self.allclose = False
        selected = requested & finite
        left, right = actual[selected], expected[selected]
        if not left.size:
            return
        error = np.abs(left - right)
        relative = error / np.maximum(np.abs(right), 1.0e-12)
        self.count += int(error.size)
        self.error_sum += float(error.sum())
        self.max_abs_error = max(self.max_abs_error, float(error.max()))
        self.max_relative_error = max(self.max_relative_error, float(relative.max()))
        self.allclose &= bool(np.allclose(left, right, rtol=self.rtol, atol=self.atol))
        size = min(len(error), self.sample_per_chunk)
        positions = np.linspace(0, len(error) - 1, size, dtype=np.int64)
        self.error_samples.append(error[positions])
        self.relative_samples.append(relative[positions])

    def result(self) -> dict[str, Any]:
        if not self.shape_match:
            return {"shape_match": False, "allclose": False}
        if not self.count:
            return {
                "shape_match": True,
                "checked_count": 0,
                "nonfinite_requested_count": int(self.nonfinite_requested_count),
                "allclose": False,
            }
        errors = np.concatenate(self.error_samples)
        relative = np.concatenate(self.relative_samples)
        return {
            "shape_match": True,
            "checked_count": int(self.count),
            "nonfinite_requested_count": int(self.nonfinite_requested_count),
            "allclose": bool(self.allclose),
            "max_abs_error": float(self.max_abs_error),
            "mean_abs_error": float(self.error_sum / self.count),
            "p99_abs_error": float(np.quantile(errors, 0.99)),
            "max_relative_error": float(self.max_relative_error),
            "p99_relative_error": float(np.quantile(relative, 0.99)),
            "percentiles_exact": bool(len(errors) == self.count),
            "percentile_sample_count": int(len(errors)),
        }


def chunk_slices(length: int, chunk_size: int = 128):
    for start in range(0, int(length), int(chunk_size)):
        yield start, min(start + int(chunk_size), int(length))


def scalar(value: Any) -> Any:
    array = np.asarray(value)
    return array.item() if array.size == 1 else array


def read_npz(path: str | Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        return {key: scalar(data[key]) for key in data.files}


def effective_zero_valid_mask(values, dataset_mask):
    """Compute a finite-zero override for mask comparison; this is not the Solar mask policy."""
    values = np.asarray(values)
    finite = np.isfinite(values)
    original = np.asarray(dataset_mask, dtype=bool).reshape(values.shape)
    zeros = finite & (values == 0)
    restored = zeros & ~original
    effective = (original | zeros) & finite
    return effective, {
        "finite_count": int(finite.sum()),
        "nonfinite_count": int((~finite).sum()),
        "zero_count": int(zeros.sum()),
        "dataset_mask_valid_count": int((original & finite).sum()),
        "effective_mask_valid_count": int(effective.sum()),
        "zero_restored_to_valid_count": int(restored.sum()),
        "masked_finite_nonzero_count": int((~original & finite & ~zeros).sum()),
    }


def numeric_summary(values, mask=None) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    selected = np.isfinite(array)
    if mask is not None:
        selected &= np.asarray(mask, dtype=bool).reshape(array.shape)
    flat = array[selected]
    if not flat.size:
        return {"count": 0}
    quantiles = np.quantile(flat, QUANTILES)
    return {
        "count": int(flat.size),
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "min": float(flat.min()),
        "max": float(flat.max()),
        "quantiles": {
            f"q{100 * q:g}": float(value) for q, value in zip(QUANTILES, quantiles)
        },
        "zero_fraction": float(np.mean(flat == 0)),
        "negative_fraction": float(np.mean(flat < 0)),
    }


def comparison_metrics(actual, expected, mask=None) -> dict[str, Any]:
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape:
        return {
            "shape_match": False,
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
            "allclose": False,
        }
    requested = np.ones(actual.shape, dtype=bool)
    if mask is not None:
        requested = np.asarray(mask, dtype=bool).reshape(actual.shape)
    finite = np.isfinite(actual) & np.isfinite(expected)
    invalid = requested & ~finite
    selected = requested & finite
    if not selected.any():
        return {
            "shape_match": True,
            "checked_count": 0,
            "nonfinite_requested_count": int(invalid.sum()),
            "allclose": False,
        }
    error = np.abs(actual[selected] - expected[selected])
    denominator = np.maximum(np.abs(expected[selected]), 1.0e-12)
    relative = error / denominator
    return {
        "shape_match": True,
        "checked_count": int(selected.sum()),
        "nonfinite_requested_count": int(invalid.sum()),
        "allclose": bool(
            not invalid.any()
            and np.allclose(actual[selected], expected[selected], rtol=1e-5, atol=1e-6)
        ),
        "max_abs_error": float(error.max()),
        "mean_abs_error": float(error.mean()),
        "p99_abs_error": float(np.quantile(error, 0.99)),
        "max_relative_error": float(relative.max()),
        "p99_relative_error": float(np.quantile(relative, 0.99)),
    }


def affine_fit(source, transformed, mask=None) -> dict[str, Any]:
    """Fit transformed ~= slope * source + intercept and report R-squared."""
    source = np.asarray(source, dtype=np.float64)
    transformed = np.asarray(transformed, dtype=np.float64)
    if source.shape != transformed.shape:
        return {"shape_match": False}
    selected = np.isfinite(source) & np.isfinite(transformed)
    if mask is not None:
        selected &= np.asarray(mask, dtype=bool).reshape(source.shape)
    x, y = source[selected], transformed[selected]
    if x.size < 2 or np.var(x) <= 1.0e-24:
        return {"shape_match": True, "count": int(x.size), "identifiable": False}
    design = np.column_stack([x, np.ones_like(x)])
    slope, intercept = np.linalg.lstsq(design, y, rcond=None)[0]
    fitted = slope * x + intercept
    ss_res = float(np.square(y - fitted).sum())
    ss_tot = float(np.square(y - y.mean()).sum())
    r_squared = 1.0 if ss_tot <= 1.0e-24 and ss_res <= 1.0e-24 else 1.0 - ss_res / ss_tot
    return {
        "shape_match": True,
        "count": int(x.size),
        "identifiable": True,
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r_squared),
        "max_abs_fit_error": float(np.max(np.abs(y - fitted))),
    }


def summarize_fit_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    usable = [item for item in records if item.get("identifiable")]
    if not usable:
        return {"count": 0}
    slopes = np.asarray([item["slope"] for item in usable], dtype=np.float64)
    intercepts = np.asarray([item["intercept"] for item in usable], dtype=np.float64)
    r_squared = np.asarray([item["r_squared"] for item in usable], dtype=np.float64)
    return {
        "count": int(len(usable)),
        "slope_min": float(slopes.min()),
        "slope_median": float(np.median(slopes)),
        "slope_max": float(slopes.max()),
        "intercept_min": float(intercepts.min()),
        "intercept_median": float(np.median(intercepts)),
        "intercept_max": float(intercepts.max()),
        "r_squared_min": float(r_squared.min()),
        "r_squared_median": float(np.median(r_squared)),
    }
