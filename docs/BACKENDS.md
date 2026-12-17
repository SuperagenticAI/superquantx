# Backend Overview

SuperQuantX 0.3.0 exposes one portable gate-model API across several frameworks,
plus a separate Ocean backend for annealing. Prefer the per-backend guides for
detail:

| Backend | Guide | Local default | Notes |
|---|---|---|---|
| Simulator | [simulator](backends/simulator.md) | always | Pure Python, fluent `circuit.h` API |
| PennyLane | [pennylane](backends/pennylane.md) | `default.qubit` | Best for variational / QML work |
| Qiskit | [qiskit](backends/qiskit.md) | Aer simulator | IBM Quantum needs credentials |
| Cirq | [cirq](backends/cirq.md) | local Cirq simulator | Google hardware needs credentials |
| Braket | [braket](backends/braket.md) | local Braket SV | AWS / IonQ / Rigetti need credentials |
| TKET | [tket](backends/tket.md) | Aer via pytket-qiskit | Quantinuum hardware needs credentials |
| Ocean | [ocean](backends/ocean.md) | simulated annealing | QUBO / Ising, not gate circuits |

## Backend Version Compatibility

Versions below were installed from PyPI and tested on 16 December 2026 with
the full unit and integration suite (Bell state, qubit order, expectation
values and fidelity kernels) on Python 3.11 and Python 3.12.

| Extra | Package | Tested version (Dec 2026) | Declared requirement |
|---|---|---|---|
| `pennylane` | `pennylane` | 0.45.1 | `>=0.45.0` |
| `pennylane` | `pennylane-lightning` | 0.45.0 | `>=0.45.0` |
| `qiskit` | `qiskit` | 2.6.3 | `>=2.6,<3` |
| `qiskit` | `qiskit-aer` | 0.18.4 | `>=0.18` |
| `qiskit` | `qiskit-ibm-runtime` | 0.52.1 | `>=0.50` |
| `cirq` | `cirq` | 1.7.0 (Python 3.11), 1.8.0 (Python 3.12+) | `>=1.7,<2` |
| `braket` | `amazon-braket-sdk` | 1.128.2 | `>=1.127.0` |
| `tket` | `pytket` | 2.18.6 | `>=2.18.0` |
| `tket` | `pytket-qiskit` | 0.79.0 | `>=0.78.0` |
| `ocean` | `dwave-ocean-sdk` | 9.6.0 | `>=9.0.0` |
| `ocean` | `dimod` | 0.12.24 | `>=0.12.22` |

Print the versions in your own environment with `superquantx -v version`.

!!! note "Cirq 1.8 and Python 3.11"
    Cirq 1.8 dropped Python 3.11 (it requires Python 3.12 or newer). On
    Python 3.11, pip and uv automatically resolve `cirq>=1.7,<2` to Cirq
    1.7.0, so `superquantx[cirq]` keeps working on both supported Python
    versions.

!!! note "PennyLane 2.0 is in beta"
    PennyLane 2.0 is currently in beta and ships as a separate `pennylane2`
    package (Python 3.12 or newer) that cannot share an environment with
    PennyLane Classic. SuperQuantX tracks PennyLane Classic 0.45.x for now.

## Portable Gate-Model Pattern

```python
import numpy as np
import superquantx as sqx

for name in ["simulator", "pennylane", "qiskit", "cirq", "braket", "tket"]:
    backend = sqx.get_backend(name)
    circuit = backend.create_circuit(2)
    circuit = backend.add_gate(circuit, "H", 0)
    circuit = backend.add_gate(circuit, "CNOT", [0, 1])
    circuit = backend.add_measurement(circuit)
    counts = backend.execute_circuit(circuit, shots=200)["counts"]
    print(name, counts)
```

## Selecting a Backend

```python
import superquantx as sqx

print(sqx.list_available_backends())
backend = sqx.get_backend("auto")          # first available gate-model backend
print(type(backend).__name__)
```

## Hardware Access

Hardware constructors accept credentials but are not exercised in CI.

!!! note "Requires credentials"
    IBM Quantum, AWS Braket QPUs, Quantinuum and D-Wave Leap all need accounts.
    Snippets below are API-checked only.

<!-- docs-check: skip -->
```python
import superquantx as sqx

# IBM Quantum (Qiskit Runtime)
ibm = sqx.QiskitBackend(device="ibm_brisbane", shots=1024)

# Amazon Braket QPU
braket = sqx.BraketBackend(
    device="arn:aws:braket:us-east-1::device/qpu/ionq/Forte-1",
    s3_folder=("my-braket-bucket", "runs"),
    shots=100,
)

# D-Wave Leap
ocean = sqx.OceanBackend(device="advantage", token="YOUR_DWAVE_LEAP_TOKEN")
```

There is no separate `quantinuum` backend name in 0.3.0; use `tket` locally.
Quantinuum cloud access needs `pytket-quantinuum`, which is not part of the
`superquantx[tket]` extra.

## Annealing (Ocean)

```python
import superquantx as sqx

backend = sqx.get_backend("ocean", device="simulator")
Q = {(0, 0): 1, (1, 1): -2, (0, 1): 1}
result = backend.solve_qubo(Q, num_reads=200)
print(result["samples"][0], result["energies"][0])
```

## Further Reading

- [User guide: backends](user-guide/backends.md)
- [API: backends](api/backends.md)
