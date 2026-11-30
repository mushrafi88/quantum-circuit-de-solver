"""Circuit variants for the encoding and gate-choice studies.

One body throughout: L layers of [single-qubit rotations, entangler on a chain],
read out as <Z_0>.  A ``Variant`` changes one ingredient at a time:

  enc   angle       RY(c_w x) once, before the first layer   (Schuld et al. 2021)
        reupload    RY(c_w x) before every layer              (Perez-Salinas et al. 2020)
        cheb        RY(c_w 2 arccos x), x in [-0.95, 0.95]    (Kyriienko et al. 2021)
  coeffs  c_w per qubit: (1, -1, 1, -1) is the MS circuit of the project,
          (1, 2, 4, 8) the exponential encoding (Shin, Teo & Jeong 2023),
          (1, 2, 3, 4) with enc = cheb the Chebyshev tower.
  ent   xx (Molmer-Sorensen), cnot, cz, none
  rot   rot (RZ RY RZ), ry, rx

With enc = cheb the input must be the rescaled coordinate in [-pi/2, pi/2]
(``solve(..., rescale=True)``).  ``Variant("angle", (1, -1, 1, -1))`` with the
defaults is exactly the ``ms`` circuit.
"""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
import pennylane as qml


class Variant(NamedTuple):
    enc: str = "angle"
    coeffs: tuple = (1, -1, 1, -1)
    ent: str = "xx"
    rot: str = "rot"

    @property
    def n_rot(self):
        return 3 if self.rot == "rot" else 1


class Noisy(NamedTuple):
    """The ``ms`` circuit trained on a density-matrix simulator: depolarizing p2
    after two-qubit gates, p2/10 after one-qubit gates, readout error p2."""
    p2: float


def n_params(v, n_qubits, n_layers):
    """Weights the body actually uses (rotations + parameterized entanglers)."""
    return n_layers * (v.n_rot * n_qubits + (n_qubits - 1 if v.ent == "xx" else 0))


def init_weights(v, n_qubits, n_layers, seed):
    return np.random.default_rng(seed).uniform(-0.1, 0.1, (n_layers, 4 * n_qubits - 1))


def make_model(v, n_qubits, n_layers):
    assert len(v.coeffs) == n_qubits
    c = np.asarray(v.coeffs, float)
    dev = qml.device("default.qubit", wires=n_qubits)

    def angles(x):
        if v.enc == "cheb":
            return c * 2 * jnp.arccos(0.95 * x / (np.pi / 2))
        return c * x

    @qml.qnode(dev, interface="jax")
    def qnn(x, w):
        a = angles(x)
        for layer in range(n_layers):
            if layer == 0 or v.enc == "reupload":
                for q in range(n_qubits):
                    qml.RY(a[q], wires=q)
            for q in range(n_qubits):
                if v.rot == "rot":
                    qml.Rot(*w[layer, 3 * q:3 * q + 3], wires=q)
                elif v.rot == "ry":
                    qml.RY(w[layer, 3 * q], wires=q)
                else:
                    qml.RX(w[layer, 3 * q], wires=q)
            for e in range(n_qubits - 1):
                if v.ent == "xx":
                    qml.IsingXX(w[layer, 3 * n_qubits + e], wires=[e, e + 1])
                elif v.ent == "cnot":
                    qml.CNOT(wires=[e, e + 1])
                elif v.ent == "cz":
                    qml.CZ(wires=[e, e + 1])
        return qml.expval(qml.PauliZ(0))

    return qnn
