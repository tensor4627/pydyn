"""Spin dynamics integration scheme for magnetic systems.
用于磁性系统的自旋动力学积分方案。

Reference: https://www.lammps.org/workshops/Aug17/pdf/tranchida.pdf
"""

import cupy as cp
from .base import Ensemble, Operator
from ...constants import Constants
from ...forces.properties import SPIN_TORQUES


def sib_transform(spins, omegas):
    """Semi-Implicit B (SIB) spin update step.
    半隐式B（SIB）自旋更新步骤。

    Reference: DOI: 10.1103/PhysRevB.99.224414
    n^p_i = n_i - (n_i + n^p_i) / 2 x (omegas_i)
    """
    A = 0.5 * omegas  # shape (n,3)
    detAi = 1.0 / (1.0 + cp.sum(A**2, axis=1, keepdims=True))  # shape (n, 1)
    a2 = spins - cp.cross(spins, A)  # predictor, shape (n,3)

    #################
    # TODO: which is faster?
    # A_dot_a2 = cp.sum(A * a2, axis=1, keepdims=True)
    # out = a2 + cp.cross(A, a2) + A * A_dot_a2
    # out *= detAi
    #################

    # Precompute repeated terms
    A0, A1, A2 = A[:, 0], A[:, 1], A[:, 2]
    a20, a21, a22 = a2[:, 0], a2[:, 1], a2[:, 2]

    out = cp.zeros_like(spins)
    out[:, 0] = a20 * (A0 * A0 + 1) + a21 * (A0 * A1 - A2) + a22 * (A0 * A2 + A1)
    out[:, 1] = a20 * (A1 * A0 + A2) + a21 * (A1 * A1 + 1) + a22 * (A1 * A2 - A0)
    out[:, 2] = a20 * (A2 * A0 - A1) + a21 * (A2 * A1 + A0) + a22 * (A2 * A2 + 1)
    out *= detAi
    return out


class SIBSpinOp(Operator):
    """Spin update operator using Landau-Lifshitz-Gilbert equation.
    使用Landau-Lifshitz-Gilbert方程的自旋更新算子。
    """
    required_properties = (SPIN_TORQUES,)
    required_extensions = ("spin",)
    modifies = ("spin.vector",)

    def __init__(
        self,
        force_evaluator,
        alpha_t: float = 0.1,
    ):
        self.force_evaluator = force_evaluator
        self.alpha_t = alpha_t
        llg_damping_norm = 1 + self.alpha_t**2
        e_to_omega = Constants.gamma / Constants.mu_B  # [(rad/ps) / eV]

        # deterministic spin precession
        self.drift_base = e_to_omega / llg_damping_norm  # no mu_i and dt

        # stochastic thermal noise
        self.noise_base = (
            cp.sqrt(2 * self.alpha_t * e_to_omega) / llg_damping_norm
        )  # no mu_i, kT, and dt

        self._noise_rng = None

    def checkpoint_config(self):
        return {"alpha_t": float(self.alpha_t)}

    def state_dict(self, state, conditions):
        from .._random_checkpoint import cuda_generator_state

        return {"rng": None if self._noise_rng is None
                else cuda_generator_state(self._noise_rng)}

    def load_state_dict(self, payload, state, conditions):
        from .._random_checkpoint import load_cuda_generator_state

        if set(payload) != {"rng"}:
            raise ValueError("Invalid SIB noise checkpoint")
        rng = None
        if payload["rng"] is not None:
            with state.spin.vector.device:
                rng = cp.random.default_rng(0)
                load_cuda_generator_state(rng, payload["rng"])
        self._noise_rng = rng

    def draw_noise(self, n_atoms):
        if self._noise_rng is None:
            noise = cp.random.randn(n_atoms, 3)
            self._noise_rng = cp.random.default_rng(int(cp.random.randint(2**31)))
            return noise
        return self._noise_rng.standard_normal((n_atoms, 3))

    def apply(self, state, context, dt):
        """Update spins using semi-implicit integrator with thermal noise.
        使用带热噪声的半隐式积分器更新自旋。
        sp_t - s_t = (sp_t + s_t) / 2 * omega
        s_t+1 - s_t = (s_t + s_t+1) / 2 * omega
        omega = dt * (B_eff + alpha * s x B_eff) + sqrt(dt) * noise
        """
        spin = state.get_extension("spin", required=True)
        kT = Constants.kB * context.target_temp
        self.drift_prefactor = self.drift_base * spin.inv_magnitude * dt
        self.noise_prefactor = self.noise_base * cp.sqrt(
            spin.inv_magnitude * kT * dt
        )

        noise = self.draw_noise(state.N)
        omega = self.calc_omega(state, context, noise)
        spins_predict = sib_transform(spin.vector, omega)
        state_p = state.copy()
        spin_p = state_p.get_extension("spin", required=True)
        spin_p.vector = (spins_predict + spin.vector) / 2
        omega = self.calc_omega(state_p, context, noise)
        spin.vector = sib_transform(spin.vector, omega)

    def calc_omega(self, state, context, noise):
        """Calculate effective magnetic field and precession frequency.
        计算有效磁场和进动频率。
        """
        results = self.force_evaluator.compute(
            state, context, properties=[SPIN_TORQUES]
        )
        spin = state.get_extension("spin", required=True)
        B_eff = results[SPIN_TORQUES]
        omega = (
            self.drift_prefactor[:, None]
            * (B_eff + cp.cross(spin.vector, B_eff) * self.alpha_t)
            + self.noise_prefactor[:, None] * noise
        )
        return omega


class SpinLLG(Ensemble):
    """Spin dynamics ensemble using Landau-Lifshitz-Gilbert equation.
    使用Landau-Lifshitz-Gilbert方程的自旋动力学系综。
    """

    def __init__(self, force_evaluator, alpha_t=0.1):
        self.force_evaluator = force_evaluator
        self.op_list = [
            (SIBSpinOp(force_evaluator, alpha_t), 1.0),
        ]


_COMPILER_ORIGINALS = {
    cls: (cls.apply, cls.modifies, cls.required_properties, cls.required_extensions, cls.planning_mode)
    for cls in (SIBSpinOp,)
}

_COMPILER_SIB_OMEGA = SIBSpinOp.calc_omega
_COMPILER_SIB_TRANSFORM = sib_transform
