from __future__ import annotations

from itertools import combinations as comb
import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector

def interaction_supports(
    num_qubits: int, max_order: int,
) -> dict[int, tuple[tuple[int, ...], ...]]:
    """Return a fixed ordering of all interactions up to max_order."""
    if not 1 <= max_order <= num_qubits:
        raise ValueError(
            "max_order must be between 1 and num_qubits."
        )
    return {
        order: tuple(comb(range(num_qubits), order))
        for order in range(1, max_order + 1)
    }

def append_z_interaction(circuit: QuantumCircuit, support: tuple[int, ...], symbolic_angle) -> None:
    """Applies a Pauli-Z interaction layer modulated by a symbolic expression."""
    if len(support) == 0: 
        return
    if len(support) == 1:
        circuit.rz(2.0 * symbolic_angle, support[0])
        return
    if len(support) == 2:
        circuit.rzz(2.0 * symbolic_angle, support[0], support[1])
        return

    # Parity ladder cascade for high-order combinations (3-way and up)
    target = support[-1]
    controls = support[:-1]
    for control in controls: 
        circuit.cx(control, target)
    circuit.rz(2.0 * symbolic_angle, target)
    for control in reversed(controls): 
        circuit.cx(control, target)

def Phase_layer(circuit: QuantumCircuit, supports: tuple[tuple[int, ...], ...], symbolic_angles: ParameterVector) -> None:
    """Applies a layer of Pauli-Z interactions for all supports."""
    if len(supports) != len(symbolic_angles):
        raise ValueError(
        "Each interaction support needs one phase parameter."
        )
    
    for support, angle in zip(supports, symbolic_angles):
        append_z_interaction(circuit, support, angle)

def Walk_layer(ciruit: QuantumCircuit, time, num_qubits: int) -> None:
    """Applies a layer of Pauli-X interactions for all qubits."""
    for qubit in range(num_qubits):
        ciruit.rx(2.0 * time, qubit)


class QEMCircuit:
    def __init__(self, num_qubits=9, max_order=2, num_layers=4):
        if num_layers < 1:
            raise ValueError("num_layers must be positive.")

        self.num_qubits = num_qubits
        self.num_layers = num_layers

        # Flatten the supports into a single tuple of tuples.
        self.supports_by_order = interaction_supports(
            num_qubits, max_order
        )

        self.supports = tuple(
            support
            for order_supports in self.supports_by_order.values()
            for support in order_supports
        )

        self.theta = ParameterVector(
            "theta", len(self.supports)
        )
        self.walk_times = ParameterVector(
            "t", num_layers
        )

        # Explicit optimizer order: [theta..., t...]
        self.parameters = (
            tuple(self.theta) + tuple(self.walk_times)
        )
        self.num_parameters = len(self.parameters)

        # Build the symbolic circuit once.
        self.circuit = self._build()

    def _build(self):
        circuit = QuantumCircuit(
            self.num_qubits, name="QEM"
        )
        circuit.h(range(self.num_qubits))

        for layer in range(self.num_layers):
            Phase_layer(
                circuit, self.supports, self.theta
            )
            Walk_layer(
                circuit, self.walk_times[layer], self.num_qubits
            )

        return circuit

    def evaluate(self, values):
        values = np.asarray(values, dtype=float)

        if values.shape != (self.num_parameters,):
            raise ValueError(
                f"Expected a vector of length "
                f"{self.num_parameters}."
            )

        if not np.isfinite(values).all():
            raise ValueError(
                "Parameter values must be finite."
            )

        bindings = {
            parameter: float(value)
            for parameter, value in zip(
                self.parameters, values
            )
        }

        bound_circuit = self.circuit.assign_parameters(
            bindings, inplace=False
        )

        state = Statevector.from_instruction(
            bound_circuit
        )

        return {
            "circuit": bound_circuit,
            "parameters": bindings,
            "statevector": state,
            "probabilities": state.probabilities(),
        }
