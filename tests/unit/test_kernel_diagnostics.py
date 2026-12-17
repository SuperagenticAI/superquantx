"""Tests for kernel concentration and kernel-target alignment diagnostics."""

import numpy as np
import pytest
from sklearn.datasets import make_moons
from sklearn.neighbors import KNeighborsClassifier

import superquantx as sqx
from superquantx.benchmarks import (
    KernelDiagnostics,
    compare_to_classical,
    kernel_diagnostics,
)


def _block_kernel(y, same=1.0, diff=0.1):
    y = np.asarray(y)
    return np.where(y[:, None] == y[None, :], same, diff).astype(float)


def test_binary_alignment_matches_formula():
    rng = np.random.default_rng(0)
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    K = rng.uniform(0, 1, (8, 8))
    K = (K + K.T) / 2
    np.fill_diagonal(K, 1.0)
    yb = np.where(y == 0, -1.0, 1.0)
    T = np.outer(yb, yb)
    expected = np.sum(K * T) / (np.linalg.norm(K) * np.linalg.norm(T))
    d = kernel_diagnostics(K, y, n_qubits=3)
    assert isinstance(d, KernelDiagnostics)
    assert d.kernel_target_alignment == pytest.approx(expected)
    assert d.n_classes == 2
    assert "binary" in d.target_matrix


def test_binary_string_labels():
    y = np.array(["b", "a", "b", "a", "a", "b"])
    K = _block_kernel(y)
    d = kernel_diagnostics(K, y, n_qubits=2)
    assert d.kernel_target_alignment > 0.5


def test_perfect_alignment_and_label_kernel():
    y = np.array([-1, 1, -1, 1, 1, -1])
    T = np.outer(y, y).astype(float)
    d = kernel_diagnostics(T, y, n_qubits=2)
    assert d.kernel_target_alignment == pytest.approx(1.0)


def test_multiclass_centred_one_hot_target():
    rng = np.random.default_rng(1)
    y = np.array([0, 1, 2, 0, 1, 2, 2, 0, 1])
    K = rng.uniform(0, 1, (9, 9))
    K = (K + K.T) / 2
    Y = np.eye(3)[y] - 1 / 3
    T = Y @ Y.T
    expected = np.sum(K * T) / (np.linalg.norm(K) * np.linalg.norm(T))
    d = kernel_diagnostics(K, y, n_qubits=4)
    assert d.n_classes == 3
    assert d.kernel_target_alignment == pytest.approx(expected)
    assert "multiclass" in d.target_matrix


def test_multiclass_block_kernel_is_aligned():
    y = np.repeat([0, 1, 2], 5)
    d = kernel_diagnostics(_block_kernel(y), y, n_qubits=3)
    assert d.kernel_target_alignment > 0.6


def test_centred_one_hot_agrees_with_binary_formula():
    y = np.array([0, 1, 1, 0, 1, 0])
    K = _block_kernel(y, same=0.9, diff=0.3)
    binary = kernel_diagnostics(K, y, 2).kernel_target_alignment
    Y = np.eye(2)[y] - 0.5
    T = Y @ Y.T
    manual = np.sum(K * T) / (np.linalg.norm(K) * np.linalg.norm(T))
    assert binary == pytest.approx(manual)


def test_off_diagonal_statistics_exclude_diagonal():
    K = np.array([[1.0, 0.2, 0.4], [0.2, 1.0, 0.6], [0.4, 0.6, 1.0]])
    d = kernel_diagnostics(K, [0, 1, 0], 2)
    off = np.array([0.2, 0.4, 0.2, 0.6, 0.4, 0.6])
    assert d.off_diagonal_mean == pytest.approx(off.mean())
    assert d.off_diagonal_std == pytest.approx(off.std())


def test_concentrated_kernel_near_haar_floor():
    n, q = 12, 8
    rng = np.random.default_rng(2)
    K = 2.0 ** (-q) + rng.normal(0, 1e-4, (n, n))
    K = (K + K.T) / 2
    np.fill_diagonal(K, 1.0)
    d = kernel_diagnostics(K, np.arange(n) % 2, q)
    assert d.expected_random_baseline == pytest.approx(2.0 ** -8)
    assert d.concentration_ratio == pytest.approx(1.0, abs=0.05)
    assert d.is_concentrated
    assert d.note.startswith("concentrated")


def test_identity_kernel_is_concentrated():
    n = 10
    d = kernel_diagnostics(np.eye(n), np.arange(n) % 2, n_qubits=4)
    assert d.off_diagonal_mean == 0.0
    assert d.concentration_ratio == 0.0
    assert d.is_concentrated


def test_well_separated_kernel_is_not_concentrated():
    y = np.array([0, 0, 0, 1, 1, 1])
    K = _block_kernel(y, same=0.95, diff=0.5)
    d = kernel_diagnostics(K, y, n_qubits=2)
    assert d.concentration_ratio > 2.0
    assert not d.is_concentrated
    assert d.kernel_target_alignment > 0.2


def test_threshold_is_configurable():
    y = np.array([0, 0, 1, 1])
    K = _block_kernel(y, same=0.8, diff=0.6)
    assert not kernel_diagnostics(K, y, 2).is_concentrated
    assert kernel_diagnostics(K, y, 2, concentration_threshold=10).is_concentrated


@pytest.mark.parametrize(
    "K, y, q",
    [
        (np.ones((3, 2)), [0, 1, 0], 2),
        (np.eye(3), [0, 1], 2),
        (np.eye(3), [0, 0, 0], 2),
        (np.eye(3), [0, 1, 0], 0),
        (np.eye(1), [0], 2),
    ],
)
def test_invalid_inputs(K, y, q):
    with pytest.raises(ValueError):
        kernel_diagnostics(K, y, q)


def test_to_dict_and_summary():
    d = kernel_diagnostics(_block_kernel([0, 1, 0, 1]), [0, 1, 0, 1], 2, bandwidth=0.5)
    dd = d.to_dict()
    assert dd["reference"] == "arXiv:2611.32942"
    line = d.summary_line()
    assert "kernel-target alignment" in line and "bandwidth=0.5" in line
    assert "\u2014" not in line


@pytest.fixture(scope="module")
def moons():
    return make_moons(n_samples=40, noise=0.2, random_state=0)


def test_compare_to_classical_attaches_diagnostics(moons):
    X, y = moons
    r = compare_to_classical(
        X, y, sqx.QuantumSVM(backend="simulator"), cv=4, seed=1,
        bandwidth_grid=(0.1, 1.0), C_grid=(1.0, 100.0), rbf_gamma_grid=(0.1, 1.0),
    )
    d = r.kernel_diagnostics
    assert isinstance(d, KernelDiagnostics)
    assert d.n_qubits == X.shape[1]
    assert d.n_samples == len(X)
    chosen = [p["bandwidth"] for p in r.quantum.best_params]
    assert d.bandwidth in chosen
    assert "kernel diagnostics" in r.table()
    assert r.to_dict()["kernel_diagnostics"]["n_qubits"] == X.shape[1]


def test_compare_to_classical_multiclass_diagnostics():
    from sklearn.datasets import load_iris

    X, y = load_iris(return_X_y=True)
    r = compare_to_classical(X[::2], y[::2], sqx.QuantumSVM(backend="simulator"), cv=3)
    assert r.kernel_diagnostics is not None
    assert r.kernel_diagnostics.n_classes == 3
    assert "multiclass" in r.kernel_diagnostics.target_matrix


def test_compare_to_classical_untuned_path(moons):
    X, y = moons
    r = compare_to_classical(
        X, y, sqx.QuantumSVM(backend="simulator", gamma=0.5), cv=3, bandwidth_grid=None
    )
    assert r.kernel_diagnostics is not None
    assert r.kernel_diagnostics.bandwidth == 1.0


def test_diagnostics_failure_does_not_break_comparison(moons, monkeypatch):
    X, y = moons

    def boom(*a, **k):
        raise RuntimeError("kernel failed")

    from superquantx.backends.simulator_backend import SimulatorBackend

    monkeypatch.setattr(SimulatorBackend, "compute_kernel_matrix", boom, raising=False)
    # The comparison itself needs the kernel, so call the helper directly.
    from superquantx.benchmarks import _comparison_kernel_diagnostics

    assert _comparison_kernel_diagnostics(sqx.QuantumSVM(backend="simulator"), X, y, 1.0) is None


def test_compare_to_classical_non_kernel_model_unchanged(moons):
    X, y = moons
    r = compare_to_classical(X, y, KNeighborsClassifier(), cv=3)
    assert r.kernel_diagnostics is None
    assert "kernel diagnostics" not in r.table()
    assert r.to_dict()["kernel_diagnostics"] is None


def test_diagnostics_can_be_disabled(moons):
    X, y = moons
    r = compare_to_classical(X, y, sqx.QuantumSVM(backend="simulator"), cv=3, diagnostics=False)
    assert r.kernel_diagnostics is None
    assert "kernel diagnostics" not in r.table()


def test_exported_names():
    from superquantx import benchmarks

    assert "kernel_diagnostics" in benchmarks.__all__
    assert "KernelDiagnostics" in benchmarks.__all__
