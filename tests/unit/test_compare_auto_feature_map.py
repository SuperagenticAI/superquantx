"""Regression tests: compare_to_classical with QuantumSVM feature_map='auto'."""

import numpy as np
import pytest
from sklearn.datasets import make_moons

import superquantx as sqx
from superquantx.backends.base_backend import FEATURE_MAPS
from superquantx.benchmarks import KernelDiagnostics, compare_to_classical


@pytest.fixture(scope="module")
def moons():
    return make_moons(n_samples=40, noise=0.2, random_state=0)


def test_auto_feature_map_with_default_bandwidth_tuning(moons):
    X, y = moons
    qsvm = sqx.QuantumSVM(backend="simulator", feature_map="auto")
    r = compare_to_classical(X, y, qsvm, cv=3, seed=1)
    assert len(r.scores) == 4
    assert all(np.isfinite(s.accuracy_mean) for s in r.scores)
    d = r.kernel_diagnostics
    assert isinstance(d, KernelDiagnostics)
    assert d.feature_map in FEATURE_MAPS
    assert d.feature_map == qsvm.selected_feature_map_
    assert "kernel diagnostics" in r.table()


def test_auto_feature_map_without_bandwidth_tuning(moons):
    X, y = moons
    qsvm = sqx.QuantumSVM(backend="simulator", feature_map="auto")
    r = compare_to_classical(X, y, qsvm, cv=3, seed=1, bandwidth_grid=None)
    d = r.kernel_diagnostics
    assert isinstance(d, KernelDiagnostics)
    assert d.feature_map in FEATURE_MAPS


def test_none_feature_map_with_bandwidth_tuning(moons):
    X, y = moons
    r = compare_to_classical(
        X, y, sqx.QuantumSVM(backend="simulator", feature_map=None), cv=3, seed=1
    )
    assert isinstance(r.kernel_diagnostics, KernelDiagnostics)


def test_alias_feature_map_matches_manual_name(moons):
    X, y = moons
    alias = compare_to_classical(
        X, y, sqx.QuantumSVM(backend="simulator", feature_map="zz"), cv=3, seed=1
    )
    manual = compare_to_classical(
        X, y, sqx.QuantumSVM(backend="simulator", feature_map="ZZFeatureMap"), cv=3, seed=1
    )
    assert alias.kernel_diagnostics is not None
    assert alias.kernel_diagnostics.feature_map == "ZZFeatureMap"
    assert alias.quantum.fold_accuracies == pytest.approx(manual.quantum.fold_accuracies)
    assert alias.kernel_diagnostics.off_diagonal_mean == pytest.approx(
        manual.kernel_diagnostics.off_diagonal_mean
    )


def test_auto_feature_map_multiclass():
    from sklearn.datasets import load_iris

    X, y = load_iris(return_X_y=True)
    r = compare_to_classical(
        X[::2], y[::2], sqx.QuantumSVM(backend="simulator", feature_map="auto"), cv=3
    )
    assert r.kernel_diagnostics is not None
    assert r.kernel_diagnostics.n_classes == 3
