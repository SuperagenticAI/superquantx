"""Honest classical baselines for quantum classifiers.

``compare_to_classical`` runs a quantum classifier, a tuned RBF SVM and a tuned
logistic regression on exactly the same stratified cross-validation folds, with
preprocessing fitted inside each fold, and reports mean and standard deviation of
the test accuracy together with wall time.

The protocol follows the controls recommended by Bhalgami (2026), "Empirical
Evaluation of Quantum Kernel Methods for Classification: A Comparative Study with
Classical Kernels", arXiv:2610.42029:

* the quantum kernel bandwidth is tuned on a grid of the same size as the RBF
  ``gamma`` grid, so neither side is handicapped;
* the scaler is fitted on the training fold only and the quantum kernel is
  recomputed inside every fold;
* the hardware cost of the fidelity kernel is reported in circuit evaluations
  (``n_train * (n_train - 1) / 2 + n_test * n_train`` per fold and grid point),
  because simulator wall time says nothing about QPU cost.

That paper finds tuned quantum kernels statistically indistinguishable from a
tuned RBF SVM on four standard datasets. Expect the same here: on classical data
the honest default is a tie or a classical win. All quantum results in this
package are classically simulated.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


__all__ = [
    "ModelScore",
    "ComparisonResult",
    "compare_to_classical",
    "corrected_paired_ttest",
    "KernelDiagnostics",
    "kernel_diagnostics",
]

ARXIV_REFERENCE = "arXiv:2610.42029"

DEFAULT_C_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0)
DEFAULT_RBF_GAMMA_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
DEFAULT_BANDWIDTH_GRID = (0.05, 0.1, 0.25, 0.5, 1.0)
DEFAULT_LOGREG_C_GRID = (0.01, 0.1, 1.0, 10.0)


@dataclass
class ModelScore:
    """Cross-validated score for one model."""

    name: str
    accuracy_mean: float
    accuracy_std: float
    fold_accuracies: list[float]
    wall_time_s: float
    grid_size: int
    best_params: list[dict[str, Any]] = field(default_factory=list)
    hardware_circuits: int | None = None
    is_quantum: bool | None = False  # None marks the untuned quantum reference row


@dataclass
class ComparisonResult:
    """Result of :func:`compare_to_classical`."""

    scores: list[ModelScore]
    n_samples: int
    n_features: int
    cv: int
    seed: int
    p_value_vs_best_classical: float | None = None
    delta_vs_best_classical: float | None = None
    reference: str = ARXIV_REFERENCE
    kernel_diagnostics: KernelDiagnostics | None = None

    @property
    def quantum(self) -> ModelScore:
        return next(s for s in self.scores if s.is_quantum is True)

    @property
    def best_classical(self) -> ModelScore:
        classical = [s for s in self.scores if s.is_quantum is False]
        return max(classical, key=lambda s: s.accuracy_mean)

    @property
    def verdict(self) -> str:
        """Plain-language verdict at the 5% level (corrected resampled t-test)."""
        if self.p_value_vs_best_classical is None or np.isnan(self.p_value_vs_best_classical):
            return "not enough folds for a significance test"
        if self.p_value_vs_best_classical >= 0.05:
            return (f"no significant difference from {self.best_classical.name} "
                    f"(p={self.p_value_vs_best_classical:.2f})")
        better = "better" if self.delta_vs_best_classical > 0 else "worse"
        return (f"quantum is significantly {better} than {self.best_classical.name} "
                f"(p={self.p_value_vs_best_classical:.3f})")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["verdict"] = self.verdict
        return d

    def table(self) -> str:
        """Fixed-width text table, one row per model."""
        header = f"{'model':<34} {'accuracy':>16} {'wall time':>10} {'grid':>5} {'QPU circuits':>13}"
        lines = [header, "-" * len(header)]
        for s in self.scores:
            acc = f"{s.accuracy_mean:.3f} +/- {s.accuracy_std:.3f}"
            circ = f"{s.hardware_circuits:,}" if s.hardware_circuits is not None else "-"
            lines.append(f"{s.name:<34} {acc:>16} {s.wall_time_s:>9.2f}s {s.grid_size:>5} {circ:>13}")
        lines.append("-" * len(header))
        lines.append(
            f"{self.n_samples} samples, {self.n_features} features, {self.cv}-fold stratified CV "
            f"(identical folds for every model), seed={self.seed}"
        )
        if self.delta_vs_best_classical is not None:
            lines.append(
                f"quantum minus best classical: {self.delta_vs_best_classical:+.3f}; {self.verdict}"
            )
        if self.kernel_diagnostics is not None:
            lines.append(self.kernel_diagnostics.summary_line())
        lines.append(f"Protocol: {self.reference}. Quantum kernels are classically simulated.")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.table()


CONCENTRATION_REFERENCE = "arXiv:2611.32942"

# Heuristic reporting threshold: a kernel whose mean off-diagonal entry is at
# most this many times the 2**(-n_qubits) Haar floor is flagged as concentrated.
DEFAULT_CONCENTRATION_THRESHOLD = 2.0


@dataclass
class KernelDiagnostics:
    """Kernel concentration and kernel-target alignment of a training kernel.

    See :func:`kernel_diagnostics` for the definitions.
    """

    n_samples: int
    n_qubits: int
    n_classes: int
    off_diagonal_mean: float
    off_diagonal_std: float
    expected_random_baseline: float
    concentration_ratio: float
    is_concentrated: bool
    concentration_threshold: float
    kernel_target_alignment: float
    target_matrix: str
    bandwidth: float | None = None
    feature_map: str | None = None
    note: str = ""
    reference: str = CONCENTRATION_REFERENCE

    def summary_line(self) -> str:
        """One-line summary for the comparison table."""
        state = "concentrated" if self.is_concentrated else "not concentrated"
        bw = f", bandwidth={self.bandwidth:g}" if self.bandwidth is not None else ""
        return (
            f"kernel diagnostics ({self.n_qubits} qubits{bw}): off-diagonal mean "
            f"{self.off_diagonal_mean:.4f} +/- {self.off_diagonal_std:.4f}, "
            f"concentration ratio {self.concentration_ratio:.2f}x the "
            f"2^-{self.n_qubits} floor ({self.expected_random_baseline:.4g}), {state}; "
            f"kernel-target alignment {self.kernel_target_alignment:.3f} "
            f"({self.reference})"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _target_matrix(y: np.ndarray) -> tuple[np.ndarray, str]:
    """Label Gram matrix used as the alignment target.

    Binary: labels mapped to -1/+1 (sorted class order), ``T = y y^T``.
    Multiclass: ``Y`` is the one-hot label matrix with columns centred over
    classes (``Y_ic = 1 - 1/C`` for the true class, ``-1/C`` otherwise), and
    ``T = Y Y^T``. For two classes the centred one-hot matrix is exactly half
    of the +/-1 target, so both definitions give the same alignment.
    """
    classes, codes = np.unique(y, return_inverse=True)
    n_classes = len(classes)
    if n_classes < 2:
        raise ValueError("kernel-target alignment needs at least two classes")
    if n_classes == 2:
        yb = np.where(codes == 0, -1.0, 1.0)
        return np.outer(yb, yb), "binary +/-1 labels: T = y y^T"
    one_hot = np.eye(n_classes)[codes] - 1.0 / n_classes
    return (
        one_hot @ one_hot.T,
        "multiclass centred one-hot labels: T = Y Y^T, Y_ic = [y_i = c] - 1/C",
    )


def kernel_diagnostics(
    K: np.ndarray,
    y: np.ndarray,
    n_qubits: int,
    *,
    concentration_threshold: float = DEFAULT_CONCENTRATION_THRESHOLD,
    bandwidth: float | None = None,
    feature_map: str | None = None,
) -> KernelDiagnostics:
    """Kernel concentration and kernel-target alignment of a training kernel.

    Following Saad, Toufah and Hafidi (2026), "Feature-map architecture, kernel
    concentration and benchmarking practice for quantum kernels on breast
    cancer data", https://arxiv.org/abs/2611.32942, which finds that the ratio
    of the mean kernel entry to the ``2**-n`` Haar floor and the training
    kernel-target alignment track quantum-kernel performance.

    Definitions, for a symmetric training kernel ``K`` (n x n):

    * ``off_diagonal_mean`` and ``off_diagonal_std`` (population std) of the
      entries ``K_ij`` with ``i != j``;
    * ``expected_random_baseline = 2**(-n_qubits)``, the typical fidelity of
      Haar-random states on ``n_qubits`` qubits;
    * ``concentration_ratio = off_diagonal_mean / expected_random_baseline``;
    * ``is_concentrated``: ``concentration_ratio <= concentration_threshold``
      (default 2.0, a reporting heuristic, not a theorem);
    * ``kernel_target_alignment``:
      ``<K, T>_F / (||K||_F ||T||_F)``, where ``T = y y^T`` for binary labels
      mapped to {-1, +1}, and ``T = Y Y^T`` with centred one-hot labels ``Y``
      for more than two classes (see :func:`_target_matrix`).

    Args:
        K: Square training kernel matrix.
        y: Labels of the training samples, same order as ``K``.
        n_qubits: Qubits of the encoding circuit (one per feature for the
            built-in feature maps).
        concentration_threshold: Ratio at or below which the kernel is flagged
            as concentrated.
        bandwidth: Optional bandwidth the kernel was computed with (recorded).
        feature_map: Optional feature map name (recorded).

    Returns:
        KernelDiagnostics.

    """
    K = np.asarray(K, dtype=float)
    y = np.asarray(y)
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError(f"K must be a square kernel matrix, got shape {K.shape}")
    n = K.shape[0]
    if len(y) != n:
        raise ValueError(f"y has {len(y)} labels but K is {n} x {n}")
    if n < 2:
        raise ValueError("kernel diagnostics need at least two samples")
    if int(n_qubits) < 1:
        raise ValueError("n_qubits must be at least 1")
    n_qubits = int(n_qubits)

    off = K[~np.eye(n, dtype=bool)]
    off_mean = float(np.mean(off))
    off_std = float(np.std(off))
    baseline = float(2.0 ** (-n_qubits))
    ratio = off_mean / baseline
    concentrated = bool(ratio <= concentration_threshold)

    T, target_desc = _target_matrix(y)
    denom = float(np.linalg.norm(K, "fro") * np.linalg.norm(T, "fro"))
    kta = float(np.sum(K * T) / denom) if denom > 0 else float("nan")

    if concentrated:
        note = (
            f"concentrated: mean off-diagonal entry is within "
            f"{concentration_threshold:g}x of the 2^-{n_qubits} Haar floor, so samples "
            "look nearly orthogonal and the kernel carries little structure"
        )
    else:
        note = (
            f"not concentrated: mean off-diagonal entry is {ratio:.2f}x the "
            f"2^-{n_qubits} Haar floor"
        )

    return KernelDiagnostics(
        n_samples=n,
        n_qubits=n_qubits,
        n_classes=int(len(np.unique(y))),
        off_diagonal_mean=off_mean,
        off_diagonal_std=off_std,
        expected_random_baseline=baseline,
        concentration_ratio=float(ratio),
        is_concentrated=concentrated,
        concentration_threshold=float(concentration_threshold),
        kernel_target_alignment=kta,
        target_matrix=target_desc,
        bandwidth=bandwidth,
        feature_map=None if feature_map is None else str(feature_map),
        note=note,
    )


def corrected_paired_ttest(a: np.ndarray, b: np.ndarray, n_train: int, n_test: int) -> float:
    """Two-sided p-value of the Nadeau and Bengio corrected resampled t-test.

    Plain paired t-tests over CV folds are over-confident because the training
    sets overlap; the correction inflates the variance by ``n_test / n_train``.
    """
    from scipy import stats

    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    k = len(d)
    if k < 2:
        return float("nan")
    var = np.var(d, ddof=1)
    if var == 0:
        return 1.0 if np.mean(d) == 0 else 0.0
    t = np.mean(d) / np.sqrt((1.0 / k + n_test / n_train) * var)
    return float(2 * stats.t.sf(abs(t), df=k - 1))


def _is_kernel_classifier(clf: Any) -> bool:
    backend = getattr(clf, "backend", None)
    return (
        backend is not None
        and hasattr(backend, "compute_kernel_matrix")
        and hasattr(clf, "feature_map")
        and getattr(clf, "quantum_kernel", None) is None
    )


def _resolved_feature_map(clf, X, y):
    """Feature map that the classifier itself would use in fit.

    QuantumSVM resolves feature_map="auto"/None and aliases such as "zz"
    in fit. The tuned comparison path builds kernels directly from the
    backend, so it must apply the same resolution instead of passing the
    raw argument (previously "auto" raised "Unknown feature map 'auto'").
    Classifiers without a resolver keep their feature_map unchanged.
    """
    resolve = getattr(clf, "_resolve_feature_map_name", None)
    if callable(resolve):
        return resolve(X, y)
    return clf.feature_map


def _quantum_kernel_fold(clf, X_tr, y_tr, X_te, bandwidths, C_grid, inner_cv, seed):
    """Tune bandwidth and C on the training fold with a precomputed quantum kernel."""
    scaler = StandardScaler().fit(X_tr)
    Xa, Xb = scaler.transform(X_tr), scaler.transform(X_te)
    n_tr = len(Xa)
    spec = clf.backend.create_feature_map(
        n_features=X_tr.shape[1],
        feature_map=_resolved_feature_map(clf, Xa, y_tr),
        reps=getattr(clf, "feature_map_reps", 2),
    )
    inner = StratifiedKFold(inner_cv, shuffle=True, random_state=seed)
    best = (-np.inf, None, None, None)
    for c in bandwidths:
        Z = np.vstack([Xa, Xb]) * c
        K = clf.backend.compute_kernel_matrix(Z, Z, feature_map=spec)
        K_tr, K_te = K[:n_tr, :n_tr], K[n_tr:, :n_tr]
        gs = GridSearchCV(SVC(kernel="precomputed"), {"C": list(C_grid)}, cv=inner)
        gs.fit(K_tr, y_tr)
        if gs.best_score_ > best[0]:
            best = (gs.best_score_, c, gs.best_estimator_, K_te)
    _, c, model, K_te = best
    circuits = len(bandwidths) * (n_tr * (n_tr - 1) // 2 + len(Xb) * n_tr)
    return model.predict(K_te), {"bandwidth": c, "C": model.C}, circuits


def _comparison_kernel_diagnostics(classifier, X, y, bandwidth):
    """Diagnostics of the training kernel that ``compare_to_classical`` evaluates.

    Returns ``None`` for models without a quantum kernel matrix, and never
    raises, so existing callers keep working.
    """
    backend = getattr(classifier, "backend", None)
    custom = getattr(classifier, "quantum_kernel", None)
    if custom is None and not (
        backend is not None
        and hasattr(backend, "compute_kernel_matrix")
        and hasattr(classifier, "feature_map")
    ):
        return None
    try:
        Xs = np.asarray(X, dtype=float)
        if getattr(classifier, "normalize_data", False):
            Xs = StandardScaler().fit_transform(Xs)
        if custom is None and getattr(classifier, "gamma", None) is not None:
            Xs = Xs * classifier.gamma
        Z = Xs * bandwidth
        if custom is not None:
            K = np.array([[custom(Z[i], Z[j]) for j in range(len(Z))] for i in range(len(Z))])
            fm = "custom"
        else:
            fm = _resolved_feature_map(classifier, Xs, y)
            spec = backend.create_feature_map(
                n_features=Xs.shape[1],
                feature_map=fm,
                reps=getattr(classifier, "feature_map_reps", 2),
            )
            K = backend.compute_kernel_matrix(Z, Z, feature_map=spec)
            fm = getattr(spec, "name", fm)
        return kernel_diagnostics(
            np.asarray(K, dtype=float), y, Xs.shape[1],
            bandwidth=float(bandwidth),
            feature_map=fm if isinstance(fm, str) else type(fm).__name__,
        )
    except Exception as exc:  # noqa: BLE001  (diagnostics are optional)
        import logging

        logging.getLogger(__name__).debug("kernel diagnostics skipped: %s", exc)
        return None


def compare_to_classical(
    X: np.ndarray,
    y: np.ndarray,
    classifier: Any,
    *,
    cv: int = 5,
    seed: int = 0,
    inner_cv: int = 3,
    bandwidth_grid: tuple[float, ...] | None = DEFAULT_BANDWIDTH_GRID,
    C_grid: tuple[float, ...] = DEFAULT_C_GRID,
    rbf_gamma_grid: tuple[float, ...] = DEFAULT_RBF_GAMMA_GRID,
    logreg_C_grid: tuple[float, ...] = DEFAULT_LOGREG_C_GRID,
    quantum_name: str | None = None,
    include_untuned: bool = True,
    diagnostics: bool = True,
) -> ComparisonResult:
    """Compare a quantum classifier against tuned classical baselines.

    Every model sees the same ``StratifiedKFold(cv, shuffle=True, random_state=seed)``
    splits. Baselines:

    * ``SVC(kernel="rbf")`` with ``GridSearchCV`` over ``C`` and ``gamma``;
    * ``LogisticRegression`` with ``GridSearchCV`` over ``C``.

    For a quantum kernel classifier (for example :class:`~superquantx.QuantumSVM`)
    the bandwidth and ``C`` are tuned on a grid of the same size as the RBF grid,
    using a precomputed fidelity kernel recomputed inside each fold. Pass
    ``bandwidth_grid=None`` to keep the classifier's own settings and just call
    ``fit``/``predict`` per fold (this is also what happens for any other
    estimator with ``fit`` and ``predict``). Note that skipping the bandwidth
    tuning handicaps the quantum model (arXiv:2610.42029, Sec. V.2).

    Args:
        X: Feature matrix, shape (n_samples, n_features).
        y: Labels.
        classifier: Quantum classifier instance, refit on every fold.
        cv: Number of outer folds.
        seed: Seed for the fold split.
        inner_cv: Folds for inner hyperparameter search.
        bandwidth_grid: Quantum bandwidths tried (features are multiplied by it).
        C_grid: SVM regularisation grid (quantum and RBF).
        rbf_gamma_grid: RBF ``gamma`` grid.
        logreg_C_grid: Logistic regression ``C`` grid.
        quantum_name: Row label for the quantum model.
        include_untuned: For quantum kernel classifiers, also report the same
            kernel with bandwidth 1 and C 1, to show what tuning is worth.
        diagnostics: For models that expose a quantum kernel matrix (for
            example :class:`~superquantx.QuantumSVM`), attach kernel
            concentration and kernel-target alignment diagnostics
            (:func:`kernel_diagnostics`, arXiv:2611.32942) to
            ``ComparisonResult.kernel_diagnostics`` and print them under the
            table. The kernel is computed on all samples, scaled as in the
            comparison, at the bandwidth most often selected across folds
            (or the classifier's own bandwidth when it is not tuned).

    Returns:
        ComparisonResult with per-model accuracy mean/std, wall time and a
        ``table()`` for printing.

    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    outer = StratifiedKFold(cv, shuffle=True, random_state=seed)
    folds = list(outer.split(X, y))

    tuned_kernel = bandwidth_grid is not None and _is_kernel_classifier(classifier)
    backend_name = getattr(getattr(classifier, "backend", None), "__class__", type(None)).__name__
    if quantum_name is None:
        quantum_name = f"{type(classifier).__name__} ({backend_name.replace('Backend', '')})"
        if tuned_kernel:
            quantum_name += ", tuned"

    def run(name, fit_predict, grid_size, is_quantum=False):
        accs, params, circuits = [], [], 0
        start = time.perf_counter()
        for tr, te in folds:
            pred, p, circ = fit_predict(X[tr], y[tr], X[te])
            accs.append(float(np.mean(pred == y[te])))
            params.append(p)
            circuits += circ or 0
        wall = time.perf_counter() - start
        return ModelScore(
            name=name,
            accuracy_mean=float(np.mean(accs)),
            accuracy_std=float(np.std(accs)),
            fold_accuracies=accs,
            wall_time_s=wall,
            grid_size=grid_size,
            best_params=params,
            hardware_circuits=circuits if is_quantum and circuits else None,
            is_quantum=is_quantum,
        )

    def quantum_fp(X_tr, y_tr, X_te):
        if tuned_kernel:
            return _quantum_kernel_fold(
                classifier, X_tr, y_tr, X_te, bandwidth_grid, C_grid, inner_cv, seed
            )
        classifier.fit(X_tr, y_tr)
        n_tr = len(X_tr)
        circ = n_tr * (n_tr - 1) // 2 + len(X_te) * n_tr if _is_kernel_classifier(classifier) else None
        return np.asarray(classifier.predict(X_te)), {}, circ

    inner = StratifiedKFold(inner_cv, shuffle=True, random_state=seed)

    def rbf_fp(X_tr, y_tr, X_te):
        gs = GridSearchCV(
            make_pipeline(StandardScaler(), SVC(kernel="rbf")),
            {"svc__C": list(C_grid), "svc__gamma": list(rbf_gamma_grid)},
            cv=inner,
        ).fit(X_tr, y_tr)
        return gs.predict(X_te), gs.best_params_, None

    def logreg_fp(X_tr, y_tr, X_te):
        gs = GridSearchCV(
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
            {"logisticregression__C": list(logreg_C_grid)},
            cv=inner,
        ).fit(X_tr, y_tr)
        return gs.predict(X_te), gs.best_params_, None

    def untuned_fp(X_tr, y_tr, X_te):
        return _quantum_kernel_fold(classifier, X_tr, y_tr, X_te, (1.0,), (1.0,), inner_cv, seed)

    q_grid = len(bandwidth_grid) * len(C_grid) if tuned_kernel else 1
    scores = [run(quantum_name, quantum_fp, q_grid, is_quantum=True)]
    if tuned_kernel and include_untuned:
        untuned = run(quantum_name.replace(", tuned", ", untuned"), untuned_fp, 1)
        untuned.hardware_circuits = None
        scores.append(untuned)
    scores += [
        run("SVC (RBF), tuned C and gamma", rbf_fp, len(C_grid) * len(rbf_gamma_grid)),
        run("Logistic regression, tuned C", logreg_fp, len(logreg_C_grid)),
    ]
    # The untuned quantum row is a reference, not a classical baseline.
    for sc in scores[1:]:
        if "untuned" in sc.name and sc.name.startswith(type(classifier).__name__):
            sc.is_quantum = None

    result = ComparisonResult(scores=scores, n_samples=len(X), n_features=X.shape[1], cv=cv, seed=seed)
    q, best = result.quantum, result.best_classical
    n_test = len(X) // cv
    result.delta_vs_best_classical = q.accuracy_mean - best.accuracy_mean
    result.p_value_vs_best_classical = corrected_paired_ttest(
        q.fold_accuracies, best.fold_accuracies, len(X) - n_test, n_test
    )
    if diagnostics:
        bandwidth = 1.0
        if tuned_kernel:
            chosen = [p["bandwidth"] for p in q.best_params if p and "bandwidth" in p]
            if chosen:
                bandwidth = float(max(set(chosen), key=chosen.count))
        result.kernel_diagnostics = _comparison_kernel_diagnostics(
            classifier, X, y, bandwidth
        )
    return result
