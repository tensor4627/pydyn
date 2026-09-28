"""Nosé-Hoover chain thermostat and MTTK barostat operators.
Nosé-Hoover链温控器和MTTK气压调节器算子。

Implements:
- Nosé-Hoover chain thermostat for NVT control
- MTTK NPT barostat for simultaneous T and P control
"""

from .base import Ensemble, Operator
from numbers import Integral

import cupy as cp
from ..._validation import _validate_positive_real
from ...constants import Constants
from ...state import (
    CanonicalSpinExtension,
    MTTKBarostatExtension,
    NHThermostatExtension,
    TSPINNHThermostatExtension,
)
from .barostat_work import build_static_external_work, build_target_stress_tensor
from . import _chain_kernels


def _original_chain_methods(operator, *names):
    originals = _NATIVE_CHAIN_ORIGINALS.get(type(operator))
    return originals is not None and all(
        getattr(getattr(operator, name), '__func__', getattr(operator, name))
        is originals[name] for name in names)

"""
Nosé-Hoover chain update:
p_chain[j] ← exp(−ξ[j+1]) · (p_chain[j] + Δt·g_j) · exp(−ξ[j+1])

Thermostat (NVT):          Barostat (NPT):
eta, p_eta, Q              xi, p_xi, R
p (atomic momenta)         box_p (cell momenta)
sum(p^2/m)                 sum(box_p^2)/W
dof * kT (3NkT)            cell_dof * kT (9kT)
"""

FOURTH_ORDER_COEFFS = (
    1 / (2 - 2 ** (1 / 3)),
    -(2 ** (1 / 3)) / (2 - 2 ** (1 / 3)),
    1 / (2 - 2 ** (1 / 3)),
)

class MTTKNPTBarostatOp(Operator):
    """MTTK (Martyna-Tobias-Tuckerman-Klein) anisotropic barostat.
    MTTK各向异性气压调节器。
    """
    planning_mode = "read_then_write"
    required_extensions = ("mttk_barostat",)
    modifies = ("mttk_barostat",)

    def __init__(self, config, pchain=3, ploop=1):
        self.config = config
        self.pchain = pchain  # Nosé-Hoover chain length
        self.ploop = ploop  # number of subloops for 4th-order integrator

    def extend_state(self, state, context):
        """Extend state with barostat variables.
        用气压调节器变量扩展状态。
        state: requires
            - p: atomic momenta, (N,3)                         [amu*A/ps]
            - box: cell vectors, (3,3)                         [A]
            ------------------------------- extend:
            - xi: barostat chain positions, (pchain,)          [unitless]
            - p_xi: barostat chain momenta, (pchain,)          [eV*ps]
            - R: barostat chain masses, (pchain,)              [eV*ps^2]
            - box_p: active component momenta, (P,)            [eV*ps]
            - W: active component masses, (P,)                 [eV*ps^2]
            -------------------------------------------
        context: provides
            - target stress components in eV/Angstrom^3
            - kB
        """
        if state.has_extension("mttk_barostat"):
            barostat = state.get_extension("mttk_barostat", required=True)
            if (
                barostat.components != self.config.components
                or barostat.component_taus != self.config.component_taus
                or barostat.pressure_dof != self.config.pressure_dof
            ):
                raise ValueError(
                    "Existing barostat extension does not match "
                    "BarostatConfig"
                )
            if context.target_stress_is_static:
                expected_target = build_target_stress_tensor(
                    context.target_stress,
                    self.config.components,
                )
                if (
                    barostat.reference_target_stress is None
                    or not cp.allclose(
                        barostat.reference_target_stress,
                        expected_target,
                    )
                ):
                    raise ValueError(
                        "Existing barostat extension has incompatible "
                        "static target stress"
                    )
            elif barostat.reference_target_stress is not None:
                raise ValueError(
                    "Existing barostat extension has incompatible "
                    "scheduled target stress"
                )
            return

        self.config.validate(state, context)
        reference_temp = getattr(context, "reference_target_temp", None)
        kT = Constants.kB * (context.target_temp if reference_temp is None else reference_temp)
        component_taus = cp.asarray(self.config.component_taus, dtype=float)
        W = (state.N + 1) * kT * component_taus**2
        box_p = cp.zeros(len(self.config.components))
        R = cp.zeros(self.pchain + 1)  # barostat chain masses
        chain_tau = float(cp.min(component_taus))
        R[:-1] = kT * chain_tau**2
        R[-1] = 1.0  # dummy mass for last chain
        xi = cp.zeros(self.pchain + 1)  # barostat chain positions
        p_xi = cp.zeros(self.pchain + 1)  # barostat chain momenta
        work = None
        if context.target_stress_is_static:
            work = build_static_external_work(
                state.box,
                context.target_stress,
                self.config.components,
            )

        barostat = MTTKBarostatExtension(
            W=W,
            box_p=box_p,
            R=R,
            xi=xi,
            p_xi=p_xi,
            components=self.config.components,
            component_taus=self.config.component_taus,
            pressure_dof=self.config.pressure_dof,
            reference_box=work.reference_box if work is not None else None,
            reference_volume=work.reference_volume if work is not None else None,
            reference_target_stress=(
                work.target_stress if work is not None else None
            ),
            reference_hydrostatic_pressure=(
                work.hydrostatic_pressure if work is not None else None
            ),
            reference_deviatoric_sigma=(
                work.deviatoric_sigma if work is not None else None
            ),
        )
        state.register_extension(barostat)

    def apply(self, state, context, dt):
        """Apply barostat update with 4th-order integration.
        应用4阶积分的气压调节器更新。
        """
        # 4th-order loop
        for _ in range(self.ploop):
            for coeff in FOURTH_ORDER_COEFFS:
                dt_sub = coeff * dt / self.ploop
                self._integrate_step(state, context, dt_sub)

    def _integrate_step(self, state, context, dt):
        """Execute one sub-step of barostat integration.
        执行气压调节器积分的一个子步。
        """
        dt2 = dt / 2
        dt4 = dt / 4
        barostat = state.get_extension("mttk_barostat", required=True)

        # ---- backward half (reverse order) ----
        if (_original_chain_methods(self, '_integrate_step', '_integrate_p_xi_j')
                and _chain_kernels.compatible(barostat.xi, barostat.p_xi, barostat.R,
                                      barostat.box_p, barostat.W)
                and all(a.shape == (self.pchain + 1,) for a in
                        (barostat.xi, barostat.p_xi, barostat.R))
                and barostat.box_p.shape == barostat.W.shape
                and barostat.box_p.ndim == 1):
            _chain_kernels.barostat_step(barostat, self.pchain,
                                        Constants.kB * context.target_temp, dt)
            return
        for j in reversed(range(self.pchain)):
            self._integrate_p_xi_j(state, context, j, dt2, dt4)

        # ---- update xi ----
        barostat.xi += dt * barostat.p_xi / barostat.R

        # ---- scale momenta ----
        barostat.box_p *= cp.exp(-dt * barostat.p_xi[0] / barostat.R[0])

        # ---- forward half ----
        for j in range(self.pchain):
            self._integrate_p_xi_j(state, context, j, dt2, dt4)

    def _integrate_p_xi_j(self, state, context, j, dt2, dt4):
        """Integrate barostat chain momentum at position j.
        在位置j积分气压调节器链的动量。
        """
        barostat = state.get_extension("mttk_barostat", required=True)
        kT = Constants.kB * context.target_temp  # eV
        barostat.p_xi[j] *= cp.exp(
            -dt4 * barostat.p_xi[j + 1] / barostat.R[j + 1]
        )
        if j == 0:
            g_j = (
                cp.sum(barostat.box_p**2 / barostat.W)
                - barostat.pressure_dof * kT
            )
        else:
            g_j = (
                barostat.p_xi[j - 1] ** 2 / barostat.R[j - 1] - kT
            )
        barostat.p_xi[j] += dt2 * g_j
        barostat.p_xi[j] *= cp.exp(
            -dt4 * barostat.p_xi[j + 1] / barostat.R[j + 1]
        )


class _NoseHooverChainKernel(Operator):
    """Private shared recurrence for one thermostatted momentum domain."""

    thermostat_descriptor = None

    def __init__(self, t_tau, tchain=3, tloop=1):
        numeric_t_tau = _validate_positive_real(t_tau, "t_tau")
        if isinstance(tchain, bool) or not isinstance(tchain, Integral):
            raise TypeError("tchain must be a positive integer")
        if tchain <= 0:
            raise ValueError("tchain must be a positive integer")
        if isinstance(tloop, bool) or not isinstance(tloop, Integral):
            raise TypeError("tloop must be a positive integer")
        if tloop <= 0:
            raise ValueError("tloop must be a positive integer")
        self.t_tau = numeric_t_tau
        self.tchain = int(tchain)
        self.tloop = int(tloop)

    def extend_state(self, state, context):
        """Create or validate the chain state for the coupled domain."""
        self._validate_target_temperature(context)
        self._validate_domain(state)
        tdof = self._degrees_of_freedom(state, context)
        expected = self._make_extension(
            Q=None,
            eta=None,
            p_eta=None,
            context=context,
            dof=tdof,
        )
        if state.has_extension(self.thermostat_descriptor):
            thermostat = state.get_extension(
                self.thermostat_descriptor,
                required=True,
            )
            if not isinstance(thermostat, expected.__class__) or not (
                thermostat.configure_same_as(expected)
            ):
                raise ValueError(
                    "Existing thermostat extension does not match "
                    f"{self.__class__.__name__} configuration"
                )
            self._validate_chain_state(thermostat, context, tdof)
            return

        kT = Constants.kB * (getattr(context, "reference_target_temp", None)
                             if getattr(context, "reference_target_temp", None) is not None
                             else context.target_temp)

        Q = cp.zeros(self.tchain + 1)
        Q[0] = tdof * kT * self.t_tau**2
        Q[1:-1] = kT * self.t_tau**2
        Q[-1] = 1.0

        eta = cp.zeros(self.tchain + 1)
        p_eta = cp.zeros(self.tchain + 1)

        thermostat = self._make_extension(
            Q=Q,
            eta=eta,
            p_eta=p_eta,
            context=context,
            dof=tdof,
        )
        self._validate_chain_state(thermostat, context, tdof)
        state.register_extension(thermostat)

    def apply(self, state, context, dt):
        """Apply thermostat update with 4th-order integration.
        应用4阶积分的温控器更新。
        """
        self._validate_target_temperature(context)
        self._validate_runtime_domain(state)
        thermostat = state.get_extension(
            self.thermostat_descriptor,
            required=True,
        )
        tdof = self._degrees_of_freedom(state, context)
        expected = self._make_extension(
            Q=None,
            eta=None,
            p_eta=None,
            context=context,
            dof=tdof,
        )
        if not isinstance(thermostat, expected.__class__) or not (
            thermostat.configure_same_as(expected)
        ):
            raise ValueError(
                "Existing thermostat extension does not match "
                f"{self.__class__.__name__} configuration"
            )
        self._validate_chain_structure(thermostat)
        kT = Constants.kB * context.target_temp
        for _ in range(self.tloop):
            for coeff in FOURTH_ORDER_COEFFS:
                dt_sub = coeff * dt / self.tloop
                self._integrate_step(
                    state,
                    thermostat,
                    kT,
                    tdof,
                    dt_sub,
                )

    def _integrate_step(self, state, thermostat, kT, tdof, dt):
        """Execute one sub-step of thermostat integration.
        执行温控器积分的一个子步。
        """
        dt2 = dt / 2
        dt4 = dt / 4
        original = _original_chain_methods(self, '_integrate_step', '_integrate_p_eta_j',
                                           '_twice_kinetic_energy', '_scale_momenta')
        if type(self) is NoseHooverChainThermostatOp and original:
            factor = _chain_kernels.atomic_chain_step(
                state, thermostat, self.tchain, tdof, kT, dt, Constants.mv2_to_e)
            if factor is not None:
                self._scale_momenta(state, factor)
                return
        ke_current = self._twice_kinetic_energy(state)
        if original and _chain_kernels.compatible(thermostat.eta, thermostat.p_eta,
                                                 thermostat.Q, ke_current):
            factor = _chain_kernels.chain_step(thermostat, ke_current,
                                               self.tchain, tdof, kT, dt)
            self._scale_momenta(state, factor)
            return
        # ---- backward half ----
        for j in reversed(range(self.tchain)):
            self._integrate_p_eta_j(
                thermostat,
                kT,
                tdof,
                ke_current,
                j,
                dt2,
                dt4,
            )

        # ---- update eta ----
        thermostat.eta += dt * thermostat.p_eta / thermostat.Q

        # ---- scale coupled momenta, and so kinetic energy changed ----
        exp_factor = cp.exp(-dt * thermostat.p_eta[0] / thermostat.Q[0])
        ke_current *= exp_factor**2
        self._scale_momenta(state, exp_factor)

        # ---- forward half ----
        for j in range(self.tchain):
            self._integrate_p_eta_j(
                thermostat,
                kT,
                tdof,
                ke_current,
                j,
                dt2,
                dt4,
            )

    def _integrate_p_eta_j(
        self,
        thermostat,
        kT,
        tdof,
        ke_current,
        j,
        dt2,
        dt4,
    ):
        """Integrate thermostat chain momentum at position j.
        在位置j积分温控器链的动量。
        """
        thermostat.p_eta[j] *= cp.exp(
            -dt4 * thermostat.p_eta[j + 1] / thermostat.Q[j + 1]
        )
        # j=0: coupled momentum domain; j>0: previous chain level
        if j == 0:
            g_j = ke_current - tdof * kT
        else:
            g_j = (
                thermostat.p_eta[j - 1] ** 2 / thermostat.Q[j - 1] - kT
            )  # eV

        thermostat.p_eta[j] += dt2 * g_j  # eV*ps
        thermostat.p_eta[j] *= cp.exp(
            -dt4 * thermostat.p_eta[j + 1] / thermostat.Q[j + 1]
        )

    @staticmethod
    def _validate_target_temperature(context):
        return _validate_positive_real(context.target_temp, "target_temp")

    def _validate_chain_state(self, thermostat, context, dof):
        """Fully validate restart-chain arrays before creation or reuse."""
        arrays = self._validate_chain_structure(thermostat)
        for name, value in arrays.items():
            if not bool(cp.all(cp.isfinite(value))):
                raise ValueError(
                    f"Thermostat chain {name} must contain finite real values"
                )

        Q = arrays["Q"]
        if not bool(cp.all(Q > 0)):
            raise ValueError("Thermostat chain masses must be strictly positive")
        reference_temp = getattr(context, "reference_target_temp", None)
        kT_tau2 = Constants.kB * (context.target_temp if reference_temp is None else reference_temp) * self.t_tau**2
        expected_Q = cp.zeros(self.tchain + 1, dtype=Q.dtype)
        expected_Q[0] = dof * kT_tau2
        expected_Q[1:self.tchain] = kT_tau2
        expected_Q[-1] = 1.0
        if not bool(cp.allclose(Q, expected_Q, rtol=1e-12, atol=0.0)):
            raise ValueError(
                "Thermostat chain masses do not match its configuration"
            )
        if float(arrays["p_eta"][-1]) != 0.0 or float(arrays["eta"][-1]) != 0.0:
            raise ValueError(
                "Thermostat dummy chain eta and p_eta must remain zero"
            )

    def _validate_chain_structure(self, thermostat):
        """Validate chain metadata without reading device array contents."""
        expected_shape = (self.tchain + 1,)
        arrays = {}
        for name in ("Q", "eta", "p_eta"):
            value = getattr(thermostat, name, None)
            if not isinstance(value, cp.ndarray):
                raise TypeError(
                    f"Thermostat chain {name} must be a CuPy array"
                )
            if value.shape != expected_shape:
                raise ValueError(
                    f"Thermostat chain {name} must have shape {expected_shape}"
                )
            if not cp.issubdtype(value.dtype, cp.floating):
                raise TypeError(
                    f"Thermostat chain {name} must have floating dtype"
                )
            arrays[name] = value
        return arrays

    def _validate_domain(self, state):
        """Validate specialization-specific phase-space requirements."""

    def _validate_runtime_domain(self, state):
        """Validate cheap specialization invariants during integration."""

    def _degrees_of_freedom(self, state, context):
        raise NotImplementedError

    def _twice_kinetic_energy(self, state):
        raise NotImplementedError

    def _scale_momenta(self, state, factor):
        raise NotImplementedError

    def _make_extension(self, Q, eta, p_eta, context, dof):
        raise NotImplementedError


class NoseHooverChainThermostatOp(_NoseHooverChainKernel):
    """Nosé-Hoover chain thermostat for atomic momenta."""
    planning_mode = "read_then_write"

    thermostat_descriptor = "nh_thermostat"
    required_extensions = ("nh_thermostat",)
    modifies = ("p", "nh_thermostat")

    def _degrees_of_freedom(self, state, context):
        return context.particle_dof(state)

    def _twice_kinetic_energy(self, state):
        return cp.sum(state.p**2 / state.m[:, None]) * Constants.mv2_to_e

    def _scale_momenta(self, state, factor):
        state.p *= factor

    def _make_extension(self, Q, eta, p_eta, context, dof):
        return NHThermostatExtension(
            Q=Q,
            eta=eta,
            p_eta=p_eta,
            t_tau=self.t_tau,
            tchain=self.tchain,
            reference_target_temp=(getattr(context, "reference_target_temp", None)
                                   if getattr(context, "reference_target_temp", None) is not None else context.target_temp),
            particle_dof=dof,
        )


class TSPINNoseHooverChainThermostatOp(_NoseHooverChainKernel):
    """Nosé-Hoover chain thermostat for active canonical spin momenta."""
    planning_mode = "read_then_write"

    thermostat_descriptor = "tspin_nh_thermostat"
    required_extensions = ("spin", "tspin_nh_thermostat")
    modifies = ("spin.momenta", "tspin_nh_thermostat")

    def _validate_domain(self, state):
        spin = state.get_extension("spin")
        if not isinstance(spin, CanonicalSpinExtension):
            raise TypeError(
                "TSPINNoseHooverChainThermostatOp requires "
                "CanonicalSpinExtension"
            )
        spin.validate_atom_count(state.N)
        if spin.degrees_of_freedom <= 0:
            raise ValueError("TSPIN thermostat requires active spin sites")

    def _validate_runtime_domain(self, state):
        spin = state.get_extension("spin")
        if not isinstance(spin, CanonicalSpinExtension):
            raise TypeError(
                "TSPINNoseHooverChainThermostatOp requires "
                "CanonicalSpinExtension"
            )
        if (
            spin.spins is None
            or spin.momenta is None
            or spin.inertias is None
            or spin.active_mask is None
        ):
            raise ValueError("Canonical spin phase space is not populated")
        if spin.spins.shape != (state.N, 3):
            raise ValueError("spins must have shape (N, 3)")
        if spin.momenta.shape != (state.N, 3):
            raise ValueError("momenta must have shape (N, 3)")
        if spin.inertias.shape != (state.N,):
            raise ValueError("inertias must have shape (N,)")
        if spin.active_mask.dtype != cp.dtype(bool):
            raise TypeError("active_mask must have Boolean dtype")
        if spin.active_mask.shape != (state.N,):
            raise ValueError("active_mask must have shape (N,)")
        if spin.degrees_of_freedom <= 0:
            raise ValueError("TSPIN thermostat requires active spin sites")

    def _degrees_of_freedom(self, state, context):
        return state.get_extension("spin", required=True).degrees_of_freedom

    def _twice_kinetic_energy(self, state):
        spin = state.get_extension("spin", required=True)
        active = spin.active_mask
        return cp.sum(
            spin.momenta[active] ** 2 / spin.inertias[active, None]
        )

    def _scale_momenta(self, state, factor):
        state.get_extension("spin", required=True).scale_momenta(factor)

    def _make_extension(self, Q, eta, p_eta, context, dof):
        return TSPINNHThermostatExtension(
            Q=Q,
            eta=eta,
            p_eta=p_eta,
            t_tau=self.t_tau,
            tchain=self.tchain,
            reference_target_temp=(getattr(context, "reference_target_temp", None)
                                   if getattr(context, "reference_target_temp", None) is not None
                                   else context.target_temp),
            spin_dof=dof,
        )

# Capture original specialization methods when classes are defined, so prepared
# native dispatch cannot silently bypass later class/instance overrides.
_NATIVE_CHAIN_METHOD_NAMES = (
    'apply', '_integrate_step', '_integrate_p_eta_j', '_integrate_p_xi_j',
    '_twice_kinetic_energy', '_scale_momenta', '_degrees_of_freedom',
    '_make_extension', '_validate_target_temperature', '_validate_runtime_domain',
    '_validate_chain_structure',
)
_NATIVE_CHAIN_ORIGINALS = {
    cls: {name: getattr(cls, name, None) for name in _NATIVE_CHAIN_METHOD_NAMES}
    for cls in (NoseHooverChainThermostatOp, MTTKNPTBarostatOp, TSPINNoseHooverChainThermostatOp)
}


_COMPILER_ORIGINALS = {
    cls: (cls.apply, cls.modifies, cls.required_properties, cls.required_extensions, cls.planning_mode)
    for cls in (MTTKNPTBarostatOp, NoseHooverChainThermostatOp, TSPINNoseHooverChainThermostatOp)
}
