"""Gate noise on the qubit circuits (density-matrix simulation).

Every gate is followed by a depolarizing channel on each wire it touches,
strength p1 for single-qubit gates and p2 for two-qubit gates; a symmetric
readout error eps maps <Z> -> (1 - 2 eps) <Z>.
"""

import pennylane as qml

from .circuits import _BODIES, encoding_coeffs


def noisy_circuit(arch, n_qubits, p1=0.0, p2=0.0):
    """``f(angles, weights)`` = <Z_0> with depolarizing noise after every gate."""
    body = _BODIES[arch]
    dev = qml.device("default.mixed", wires=n_qubits)

    @qml.qnode(dev, interface="jax")
    def circuit(angles, w):
        tape = qml.tape.make_qscript(body)(angles, w, n_qubits)
        for op in tape.operations:
            qml.apply(op)
            p = p1 if len(op.wires) == 1 else p2
            if p:
                for wire in op.wires:
                    qml.DepolarizingChannel(p, wires=wire)
        return qml.expval(qml.PauliZ(0))

    return circuit


def noisy_model(arch, n_qubits, n_layers=3, p1=0.0, p2=0.0, eps=0.0):
    """``qnn(t, weights)`` = <Z_0> under gate noise and readout error eps."""
    circuit = noisy_circuit(arch, n_qubits, p1, p2)
    coeffs = encoding_coeffs(arch, n_qubits, n_layers)

    def qnn(t, w):
        return (1 - 2 * eps) * circuit(coeffs * t, w)

    return qnn
