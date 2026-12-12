"""Simulation state representation.
模拟状态表示。

This module defines the State class and extension classes for storing
atomic positions, momenta, masses, and auxiliary properties like spins
and thermostat/barostat variables.
"""

from contextlib import nullcontext
import numpy as np
from typing import Optional, Dict, Any, Union
import cupy as cp
from .constants import Constants
from ase import Atoms, units


class State:
    """Complete simulation state for a molecular system.
    分子系统的完整模拟状态。

    Stores atomic positions, momenta, masses, cell parameters, and
    extensible components (spins, thermostat variables, barostat variables).
    All array data is stored on GPU using CuPy.

    Attributes:
        N: Number of atoms. / 原子数。
        r: Atomic positions in Angstroms, shape (N, 3).
            / 原子位置（埃），形状 (N, 3)。
        p: Atomic momenta in amu*Ang/ps, shape (N, 3).
            / 原子动量（amu*Ang/ps），形状 (N, 3)。
        m: Atomic masses in amu, shape (N,). / 原子质量（amu），形状 (N,)。
        box: Simulation cell vectors in Angstroms, shape (3, 3).
            / 模拟盒矢量（埃），形状 (3, 3)。
        atomic_number: Atomic numbers for each atom, shape (N,).
            / 每个原子的原子序数，形状 (N,)。
        pbc: Periodic boundary conditions, shape (3,).
            / 周期性边界条件，形状 (3,)。
        _extensions: Internal registry for tracking registered extensions.
            / 用于跟踪已注册扩展的内部注册表。
    """

    def __init__(
        self,
        r: Optional[cp.ndarray] = None,
        p: Optional[cp.ndarray] = None,
        m: Optional[cp.ndarray] = None,
        box: Optional[cp.ndarray] = None,
        atomic_number: Optional[cp.ndarray] = None,
        pbc: Optional[cp.ndarray] = None,
        extensions: Optional[list] = None,
    ) -> None:
        """Initialize a simulation state.
        初始化模拟状态。

        Args:
            r: Atomic positions in Angstroms. / 原子位置（埃）。
            p: Atomic momenta in amu*Ang/ps. / 原子动量（amu*Ang/ps）。
            m: Atomic masses in amu. / 原子质量（amu）。
            box: Simulation cell vectors (3x3 matrix). / 模拟盒矢量（3x3矩阵）。
            atomic_number: Atomic numbers. / 原子序数。
            pbc: Periodic boundary conditions. / 周期性边界条件。
            extensions: Optional list of Extension objects.
                / 扩展对象的可选列表。
        """
        self.N: int = len(r) if r is not None else 0
        self.r: Optional[cp.ndarray] = r
        self.p: Optional[cp.ndarray] = p
        self.m: Optional[cp.ndarray] = m
        self.box: Optional[cp.ndarray] = box
        self.atomic_number: Optional[cp.ndarray] = atomic_number
        self.pbc: Optional[cp.ndarray] = pbc
        self._extensions: Dict[str, Any] = {}
        if extensions is not None:
            for ext in extensions:
                self.register_extension(ext)

    def register_extension(self, extension: Any, name: Optional[str] = None) -> None:
        """Register an extension with validation.
        通过验证注册扩展。

        The extension name defaults to extension.descriptor. Registered
        extensions are also exposed as attributes for concise physics code.
        / 验证扩展并将其存储在扩展注册表中。
        扩展名称默认为 extension.descriptor，并同时作为属性暴露，
        方便物理代码简洁访问。

        Args:
            extension: Extension object to register. / 要注册的扩展对象。
            name: Optional custom extension name. / 可选的自定义扩展名称。

        Raises:
            ValueError: If extension is None, the name is invalid, or the name
                conflicts with a core attribute. Existing extensions may be replaced.
                / 扩展为空、名称无效或与核心属性冲突时抛出；允许替换已注册扩展。
        """
        if extension is None:
            raise ValueError("Extension cannot be None")
        if name is None:
            name = getattr(extension, "descriptor", None)
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                "Extension descriptor cannot be empty; expected a nonempty string name"
            )
        if name.startswith("_"):
            raise ValueError("Extension name cannot use a reserved private name")
        if name not in self._extensions and (
            name in vars(self)
            or any(name in cls.__dict__ for cls in type(self).__mro__)
        ):
            raise ValueError(f"Extension name '{name}' conflicts with a State attribute")
        setattr(self, name, extension)
        self._extensions[name] = extension

    def get_extension(self, name: str, required: bool = False) -> Any:
        """Get a registered extension by name.
        按名称获取已注册的扩展。

        Args:
            name: Identifier of the extension. / 扩展的标识符。
            required: Raise ValueError if missing instead of returning None.
                / 如果缺失则引发 ValueError，而不是返回 None。

        Returns:
            The registered extension object, or None if missing and optional.
            / 已注册的扩展对象；如果缺失且非必需，则返回 None。

        Raises:
            ValueError: If required is True and extension is not found.
                / 如果 required 为 True 且未找到扩展，则引发 ValueError。
        """
        if name not in self._extensions:
            if not required:
                return None
            raise ValueError(
                f"State requires extension '{name}'. "
                f"Available extensions: {list(self._extensions.keys())}"
            )
        return self._extensions[name]

    def has_extension(self, name: str) -> bool:
        """Check if an extension is registered.
        检查是否已注册扩展。

        Args:
            name: Identifier of the extension. / 扩展的标识符。

        Returns:
            True if extension is registered, False otherwise.
            / 如果已注册扩展则返回 True，否则返回 False。
        """
        return name in self._extensions

    def iter_extensions(self):
        """Iterate over registered extensions as (name, extension) pairs.
        以 (名称, extension) 对遍历已注册扩展。
        """
        return iter(self._extensions.items())

    def remove_extension(self, name: str) -> None:
        """Remove an extension from the state.
        从状态移除扩展。

        Args:
            name: Extension identifier. / 扩展标识符。
        """
        if name not in self._extensions:
            return
        del self._extensions[name]
        if name in vars(self):
            delattr(self, name)

    @property
    def kinetic_energy(self) -> float:
        """Compute total kinetic energy in eV.
        计算总动能（eV）。

        Returns:
            Kinetic energy: sum(0.5 * p_i^2 / m_i) in eV.
            / 动能：sum(0.5 * p_i^2 / m_i) 以 eV 为单位。
        """
        if self.p is None or self.m is None:
            return 0.0
        return 0.5 * cp.sum(self.p**2 / self.m[:, None]) * Constants.mv2_to_e

    @property
    def kinetic_virial(self) -> cp.ndarray:
        """Compute kinetic contribution to virial tensor in eV.
        计算动能对维里张量的贡献（eV）。

        Returns:
            3x3 kinetic virial tensor. / 3x3 动能维里张量。
        """
        if self.p is None or self.m is None:
            return cp.zeros((3, 3))
        return self.p.T @ (self.p / self.m[:, None]) * Constants.mv2_to_e

    @property
    def volume(self) -> Union[float, cp.ndarray]:
        """Compute simulation cell volume in Angstroms^3.
        计算模拟盒体积（立方埃）。

        Returns:
            Nonnegative cell volume as a zero-dimensional CuPy array, or 0.0
            when no cell is set. Backend cell restrictions still apply.
            / 非负盒体积（零维 CuPy 数组）；未设置盒时为 0.0。后端仍可限制盒类型。
        """
        if self.box is None:
            return 0.0
        return cp.abs(cp.linalg.det(self.box))

    def from_atoms(self, atoms: Atoms, *, momentum_units="ase") -> "State":
        """Load state from an ASE Atoms object.
        从 ASE Atoms 对象加载状态。

        Args:
            momentum_units: Convert ASE momenta to amu Angstrom/ps by default.
                Use "pydyn" for arrays already stored in these units.
            atoms: ASE Atoms object. / ASE Atoms 对象。

        Returns:
            Self for method chaining. / 自身以便方法链接。
        """
        if momentum_units not in ("ase", "pydyn"):
            raise ValueError("momentum_units must be ase or pydyn")
        self.N = len(atoms)
        self.r = cp.array(atoms.get_positions())
        momenta = atoms.get_momenta()
        self.p = cp.array(momenta * (1000.0 * units.fs) if momentum_units == "ase" else momenta)
        self.m = cp.array(atoms.get_masses())
        self.box = cp.array(atoms.get_cell())
        self.atomic_number = cp.array(atoms.get_atomic_numbers())
        self.pbc = atoms.get_pbc()
        for _, ext in self.iter_extensions():
            ext.from_atoms(atoms)
        return self

    def to_atoms(self) -> Atoms:
        """Convert state to an ASE Atoms object.
        将状态转换为 ASE Atoms 对象。

        Returns:
            ASE Atoms object. / ASE Atoms 对象。
        """
        atoms = Atoms(
            numbers=cp.asnumpy(self.atomic_number),
            positions=cp.asnumpy(self.r),
            masses=cp.asnumpy(self.m),
            cell=cp.asnumpy(self.box),
            pbc=cp.asnumpy(self.pbc) if self.pbc is not None else None,
        )
        for _, ext in self.iter_extensions():
            ext.to_atoms(atoms)
        return atoms

    def configure_same_as(self, state2: Optional["State"]) -> bool:
        """Check if this state has the same configuration as another state.
        检查此状态是否与另一状态具有相同的配置。

        Verifies atom count, positions, cell parameters, and all extensions
        match within numerical tolerance.
        / 验证原子数、位置、盒参数和所有扩展在数值容差范围内匹配。

        Args:
            state2: State to compare with. / 要比较的状态。

        Returns:
            True if configurations match. / 如果配置匹配则为真。
        """
        if state2 is None:
            return False
        if self.N != state2.N:
            return False
        if not self._array_equal(self.atomic_number, state2.atomic_number):
            return False
        if not self._array_equal(self.pbc, state2.pbc):
            return False
        if not cp.allclose(self.r, state2.r, atol=1e-7):
            return False
        if not cp.allclose(self.box, state2.box, atol=1e-7):
            return False
        if set(self._extensions) != set(state2._extensions):
            return False
        for ext_name, ext in self.iter_extensions():
            other = state2.get_extension(ext_name)
            if other is None:
                return False
            if not ext.configure_same_as(other):
                return False
        return True

    @staticmethod
    def _array_equal(left: Optional[Any], right: Optional[Any]) -> bool:
        """Compare optional array-like values exactly."""
        if left is None or right is None:
            return left is right
        return bool(cp.array_equal(cp.asarray(left), cp.asarray(right)))

    def copy(self) -> "State":
        """Create a deep copy of the state.
        创建状态的深层副本。

        Returns:
            New State object with copied arrays. / 包含已复制数组的新 State 对象。
        """
        new_state = self.__class__(
            r=self.r.copy() if self.r is not None else None,
            p=self.p.copy() if self.p is not None else None,
            m=self.m.copy() if self.m is not None else None,
            box=self.box.copy() if self.box is not None else None,
            atomic_number=(
                self.atomic_number.copy() if self.atomic_number is not None else None
            ),
            pbc=self.pbc.copy() if self.pbc is not None else None,
        )
        for ext_name, ext in self.iter_extensions():
            new_state.register_extension(ext.copy(), name=ext_name)
        return new_state


class Extension:
    """Base class for state extensions.
    状态扩展的基类。

    Extensions add auxiliary data to the simulation state, such as spin
    moments, thermostat variables, or barostat variables.
    / 扩展向模拟状态添加辅助数据，例如自旋矩、恒温器变量或恒压器变量。
    """

    descriptor: Optional[str] = None

    def from_atoms(self, atoms: Atoms) -> None:
        """Load extension data from ASE Atoms object.
        从 ASE Atoms 对象加载扩展数据。

        Args:
            atoms: ASE Atoms object. / ASE Atoms 对象。
        """
        ...

    def to_atoms(self, atoms: Atoms) -> None:
        """Store extension data in ASE Atoms object.
        在 ASE Atoms 对象中存储扩展数据。

        Args:
            atoms: ASE Atoms object to modify. / 要修改的 ASE Atoms 对象。
        """
        ...

    def copy(self) -> "Extension":
        """Create a copy of this extension.
        创建此扩展的副本。

        Returns:
            New Extension object. / 新扩展对象。
        """
        ...

    def configure_same_as(self, other: "Extension") -> bool:
        """Check if this extension has same configuration as another.
        检查此扩展是否与另一个扩展具有相同的配置。

        Args:
            other: Extension to compare with. / 要比较的扩展。

        Returns:
            True if configurations match. / 如果配置匹配则为真。
        """
        ...


class SpinExtension(Extension):
    """Extension for storing atomic spin moments.
    用于存储原子自旋矩的扩展。

    Stores spin moments as magnitude and direction vectors. Magnitude
    is stored separately to efficiently compute magnetic properties.
    / 将自旋矩存储为大小和方向向量。单独存储大小以有效计算磁性质。

    Attributes:
        magnitude: Spin magnitude for each atom, shape (N,).
            / 每个原子的自旋大小，形状 (N,)。
        vector: Spin direction (unit vectors), shape (N, 3).
            / 自旋方向（单位向量），形状 (N, 3)。
        inv_magnitude: Inverse magnitude for efficient calculations.
            / 用于有效计算的倒数大小。
    """

    descriptor: str = "spin"

    def __init__(self, spins: Optional[cp.ndarray] = None) -> None:
        """Initialize spin extension.
        初始化自旋扩展。

        Args:
            spins: Spin moment vectors in Bohr magnetons, shape (N, 3).
                / 自旋矩向量（Bohr 磁子），形状 (N, 3)。
        """
        self.magnitude: Optional[cp.ndarray] = None
        self.vector: Optional[cp.ndarray] = None
        self.inv_magnitude: Optional[cp.ndarray] = None
        self.spins = spins

    @property
    def spins(self) -> Optional[cp.ndarray]:
        """Get spin moment vectors.
        获取自旋矩向量。

        Returns:
            Spin moments in Bohr magnetons. / 自旋矩（Bohr 磁子）。
        """
        if self.vector is None or self.magnitude is None:
            return None
        return self.vector * self.magnitude[:, None]

    @spins.setter
    def spins(self, spins: Optional[cp.ndarray]) -> None:
        """Set spin moment vectors and decompose into magnitude and direction.
        设置自旋矩向量并分解为大小和方向。

        Args:
            spins: Spin moment vectors. / 自旋矩向量。

        Moments at or below 0.01 Bohr magnetons have zero direction and inverse
        magnitude; their input magnitudes are retained.
        / 不超过 0.01 Bohr 磁子的磁矩，其方向与倒数置零，保留输入大小。
        """
        if spins is not None:
            self.magnitude = cp.linalg.norm(spins, axis=1)
            self.inv_magnitude = cp.where(
                self.magnitude > 0.01, 1.0 / self.magnitude, 0.0
            )
            self.vector = spins * self.inv_magnitude[:, None]

    @property
    def magnetic_moment(self) -> Optional[cp.ndarray]:
        """Compute the dimensionless normalized magnetization vector.
        计算无量纲的归一化磁化矢量。

        Returns:
            sum(spins) / sum(magnitude), or a zero vector if total magnitude
            is zero. This is not a unit direction or a total moment in Bohr
            magnetons. Returns None for an unpopulated extension.
            / sum(spins) / sum(magnitude)，总大小为零时返回零矢量；
            不是单位方向，也不是以 Bohr 磁子为单位的总磁矩。未填充时返回 None。
        """
        if self.spins is None:
            return None
        total_magnitude = cp.sum(self.magnitude)
        return cp.sum(self.spins, axis=0) / cp.where(
            total_magnitude > 0, total_magnitude, 1.0
        )

    def from_atoms(self, atoms: Atoms) -> None:
        """Load spins from ASE Atoms.info['spin'].
        从 ASE Atoms.info['spin'] 加载自旋。

        Args:
            atoms: ASE Atoms object. / ASE Atoms 对象。
        """
        if "spin" not in atoms.info:
            raise ValueError("SpinExtension requires spin moments in atoms.info['spin']")
        self.spins = cp.array(atoms.info["spin"])

    def to_atoms(self, atoms: Atoms) -> None:
        """Store spins in ASE Atoms.info['spin'].
        在 ASE Atoms.info['spin'] 中存储自旋。

        Args:
            atoms: ASE Atoms object to modify. / 要修改的 ASE Atoms 对象。
        """
        atoms.info["spin"] = cp.asnumpy(self.spins)

    def configure_same_as(self, other: "SpinExtension") -> bool:
        """Check if spin configuration matches another extension.
        检查自旋配置是否与另一个扩展匹配。

        Args:
            other: Extension to compare with. / 要比较的扩展。

        Returns:
            True if spins are close. / 如果自旋接近则为真。
        """
        return cp.allclose(self.spins, other.spins, atol=1e-7)

    def state_dict(self, state, conditions):
        return _extension_state_dict(self)

    def load_state_dict(self, payload, state, conditions):
        _load_extension_state(self, payload, ())

    def copy(self) -> "SpinExtension":
        """Create a copy of this extension.
        创建此扩展的副本。

        Returns:
            New SpinExtension object. / 新 SpinExtension 对象。
        """
        if type(self) is SpinExtension:
            new = SpinExtension()
        else:
            # Preserve the constructor input used by existing subclasses.
            new = type(self)(spins=self.spins)
        # The stored arrays retain the exact nominal moments and midpoints.
        for name in ("magnitude", "vector", "inv_magnitude"):
            value = getattr(self, name)
            setattr(new, name, None if value is None else value.copy())
        return new

    def get_spin_temperature(
        self, state: State, context: Any, force_evaluator: Any
    ) -> float:
        """Compute effective spin temperature from torques.
        从扭矩计算有效自旋温度。

        Uses the relationship between magnetic torque and thermal energy.
        Includes safety check for zero denominator.
        / 使用磁扭矩和热能之间的关系。
        包括零分母的安全检查。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
            force_evaluator: ForceEvaluator with spin_torques provider.
                / 具有 spin_torques provider 的 ForceEvaluator。

        Returns:
            Effective spin temperature in Kelvin. / 有效自旋温度（开尔文）。
        """
        from .forces.properties import SPIN_TORQUES

        results = force_evaluator.compute(
            state, context, properties=[SPIN_TORQUES]
        )
        B_eff = results[SPIN_TORQUES]
        numerator = cp.sum(cp.linalg.norm(cp.cross(self.vector, B_eff), axis=1) ** 2)
        denominator = cp.sum(self.vector * B_eff)

        # Safe threshold to prevent division by zero
        # 安全阈值以防止除以零
        safe_threshold = 1e-12
        if cp.abs(denominator) < safe_threshold:
            return 0.0

        spin_temp = numerator / denominator / (2 * Constants.kB)
        return float(spin_temp)


class CanonicalSpinExtension(Extension):
    """Canonical Cartesian phase-space storage for atomic spins.

    Unlike :class:`SpinExtension`, this extension keeps the Cartesian spin
    coordinates directly and pairs them with canonical momenta and positive
    inertias.  It deliberately shares the ``spin`` descriptor so callers can
    opt into the new representation without changing State registration.
    """

    descriptor: str = "spin"

    def __init__(
        self,
        spins: Optional[cp.ndarray] = None,
        momenta: Optional[cp.ndarray] = None,
        inertias: Optional[cp.ndarray] = None,
        active_mask: Optional[cp.ndarray] = None,
    ) -> None:
        self.spins = None
        self.momenta = None
        self.inertias = None
        self.active_mask = None
        self._spin_dof = 0
        if spins is not None:
            self._set_phase_space(spins, momenta, inertias, active_mask)
        elif momenta is not None or inertias is not None or active_mask is not None:
            raise ValueError(
                "spins are required when momenta, inertias, or active_mask are set"
            )

    def _set_phase_space(
        self,
        spins: cp.ndarray,
        momenta: Optional[cp.ndarray],
        inertias: Optional[cp.ndarray],
        active_mask: Optional[cp.ndarray] = None,
    ) -> None:
        spin_array = cp.asarray(spins)
        if spin_array.ndim != 2 or spin_array.shape[1] != 3:
            raise ValueError("spins must have shape (N, 3)")
        if inertias is None:
            raise ValueError("inertias are required when spins are set")

        n_atoms = spin_array.shape[0]
        momentum_array = None if momenta is None else cp.asarray(momenta)
        inertia_array = cp.asarray(inertias)
        if active_mask is None:
            mask_array = cp.ones(n_atoms, dtype=bool)
        else:
            mask_array = cp.asarray(active_mask)
            if mask_array.dtype != cp.dtype(bool):
                raise TypeError("active_mask must have Boolean dtype")
            if mask_array.shape != (n_atoms,):
                raise ValueError("active_mask must have shape (N,)")
        input_arrays = [spin_array, inertia_array]
        if momentum_array is not None:
            input_arrays.append(momentum_array)
        if any(
            cp.issubdtype(array.dtype, cp.complexfloating)
            for array in input_arrays
        ):
            raise ValueError("canonical spin phase space must contain real values")
        real_dtype = cp.result_type(
            *(array.dtype for array in input_arrays),
            cp.float32,
        )

        self.spins = spin_array.astype(real_dtype, copy=True)
        self.momenta = (
            cp.zeros_like(self.spins)
            if momentum_array is None
            else momentum_array.astype(real_dtype, copy=True)
        )
        if inertia_array.ndim == 0:
            inertia_array = cp.full(n_atoms, inertia_array.item(), dtype=real_dtype)
        self.inertias = inertia_array.astype(real_dtype, copy=True)
        self.active_mask = mask_array.copy()
        self._validate_arrays(n_atoms)

    def _validate_arrays(self, n_atoms: int) -> None:
        """Validate shapes and numeric domains of canonical phase space."""
        if (
            self.spins is None
            or self.momenta is None
            or self.inertias is None
            or self.active_mask is None
        ):
            raise ValueError("Canonical spin phase space is not populated")
        if self.spins.shape != (n_atoms, 3):
            raise ValueError("spins must have shape (N, 3)")
        if self.momenta.shape != (n_atoms, 3):
            raise ValueError("momenta must have shape (N, 3)")
        if self.inertias.shape != (n_atoms,):
            raise ValueError("inertias must have shape (N,)")
        if self.active_mask.dtype != cp.dtype(bool):
            raise TypeError("active_mask must have Boolean dtype")
        if self.active_mask.shape != (n_atoms,):
            raise ValueError("active_mask must have shape (N,)")
        if not bool(cp.all(cp.isfinite(self.spins))):
            raise ValueError("spins must contain only finite values")
        if not bool(cp.all(cp.isfinite(self.momenta))):
            raise ValueError("momenta must contain only finite values")
        if not bool(cp.all(cp.isfinite(self.inertias))) or not bool(
            cp.all(self.inertias > 0)
        ):
            raise ValueError("inertias must be finite and strictly positive")
        inactive = ~self.active_mask
        if bool(cp.any(self.spins[inactive] != 0)) or bool(
            cp.any(self.momenta[inactive] != 0)
        ):
            raise ValueError(
                "Inactive spin sites must have exactly zero spins and momenta"
            )
        self._spin_dof = 3 * int(cp.count_nonzero(self.active_mask))

    @property
    def magnitude(self) -> Optional[cp.ndarray]:
        """Return the magnitude of each directly stored Cartesian spin."""
        if self.spins is None:
            return None
        return cp.linalg.norm(self.spins, axis=1)

    @property
    def vector(self) -> Optional[cp.ndarray]:
        """Return spin directions without modifying the stored coordinates."""
        if self.spins is None:
            return None
        direction = cp.zeros_like(self.spins)
        magnitude = self.magnitude
        nonzero = magnitude > 0
        direction[nonzero] = self.spins[nonzero] / magnitude[nonzero, None]
        return direction

    @property
    def kinetic_energy(self):
        """Return canonical spin kinetic energy without unit conversion."""
        if self.momenta is None or self.inertias is None:
            return 0.0
        active_momenta = self.momenta[self.active_mask]
        active_inertias = self.inertias[self.active_mask]
        return 0.5 * cp.sum(active_momenta**2 / active_inertias[:, None])

    @property
    def degrees_of_freedom(self) -> int:
        """Return the number of Cartesian canonical spin coordinates."""
        return self._spin_dof

    def scale_momenta(self, factor: float) -> None:
        """Scale the canonical spin momenta in place."""
        if self.momenta is not None:
            self.momenta[self.active_mask] *= factor

    def validate_atom_count(self, n_atoms: int) -> None:
        """Ensure populated phase space corresponds to ``n_atoms`` atoms."""
        if (
            self.spins is not None
            and self.spins.ndim > 0
            and self.spins.shape[0] != n_atoms
        ):
            raise ValueError(
                f"Canonical spin phase space expected {n_atoms} atoms, "
                f"got {self.spins.shape[0]}"
            )
        self._validate_arrays(n_atoms)

    def from_atoms(self, atoms: Atoms) -> None:
        """Load canonical spin phase space from ASE ``Atoms.info``."""
        keys = ("spin", "spin_momenta", "spin_inertias")
        if any(key not in atoms.info for key in keys):
            raise ValueError(
                "ASE Atoms.info requires canonical spin keys: " + ", ".join(keys)
            )
        self._set_phase_space(
            atoms.info["spin"],
            atoms.info["spin_momenta"],
            atoms.info["spin_inertias"],
            atoms.info.get("spin_active_mask"),
        )
        self.validate_atom_count(len(atoms))

    def to_atoms(self, atoms: Atoms) -> None:
        """Store canonical spin phase space in ASE ``Atoms.info``."""
        if self.spins is None:
            return
        atoms.info["spin"] = cp.asnumpy(self.spins)
        atoms.info["spin_momenta"] = cp.asnumpy(self.momenta)
        atoms.info["spin_inertias"] = cp.asnumpy(self.inertias)
        atoms.info["spin_active_mask"] = cp.asnumpy(self.active_mask)

    def state_dict(self, state, conditions):
        return _extension_state_dict(self)

    def load_state_dict(self, payload, state, conditions):
        _load_extension_state(self, payload, ('inertias', 'active_mask', '_spin_dof'))

    def copy(self) -> "CanonicalSpinExtension":
        """Return an independent canonical spin phase-space copy."""
        if self.spins is None:
            return self.__class__()
        return self.__class__(
            self.spins,
            self.momenta,
            self.inertias,
            self.active_mask,
        )

    def configure_same_as(self, other: "Extension") -> bool:
        """Check equality of Cartesian coordinates, momenta, and inertias."""
        return (
            isinstance(other, CanonicalSpinExtension)
            and self._same_array(self.spins, other.spins)
            and self._same_array(self.momenta, other.momenta)
            and self._same_array(self.inertias, other.inertias)
            and self._same_array(self.active_mask, other.active_mask)
        )

    @staticmethod
    def _same_array(left: Optional[cp.ndarray], right: Optional[cp.ndarray]) -> bool:
        if left is None or right is None:
            return left is right
        return bool(cp.array_equal(left, right))


class MTTKBarostatExtension(Extension):
    """Extension for MTTK (Martyna-Tobias-Tobias-Klein) barostat variables.
    MTTK（Martyna-Tobias-Tobias-Klein）恒压器变量的扩展。

    Stores variables needed for NPT ensemble dynamics including the
    cell strain rate (xi), cell momentum (p_xi), and related parameters.
    / 存储 NPT 系综动力学所需的变量，包括盒应变速率 (xi)、
    盒动量 (p_xi) 和相关参数。

    Attributes:
        W: Barostat mass parameter. / 恒压器质量参数。
        box_p: Box momentum conjugate to cell deformation.
            / 与盒变形共轭的盒动量。
        R: Current cell deformation matrix. / 当前盒变形矩阵。
        xi: Cell strain rate. / 盒应变速率。
        p_xi: Momentum conjugate to xi. / 与 xi 共轭的动量。
    """

    descriptor: str = "mttk_barostat"

    def __init__(
        self,
        W: Optional[cp.ndarray] = None,
        box_p: Optional[cp.ndarray] = None,
        R: Optional[cp.ndarray] = None,
        xi: Optional[cp.ndarray] = None,
        p_xi: Optional[cp.ndarray] = None,
        components=(),
        component_taus=(),
        pressure_dof: int = 0,
        reference_box: Optional[cp.ndarray] = None,
        reference_volume: Optional[cp.ndarray] = None,
        reference_target_stress: Optional[cp.ndarray] = None,
        reference_hydrostatic_pressure: Optional[float] = None,
        reference_deviatoric_sigma: Optional[cp.ndarray] = None,
    ) -> None:
        """Initialize MTTK barostat extension.
        初始化 MTTK 恒压器扩展。

        Args:
            W: Barostat mass. / 恒压器质量。
            box_p: Box momentum. / 盒动量。
            R: Cell deformation matrix. / 盒变形矩阵。
            xi: Cell strain rate. / 盒应变速率。
            p_xi: Momentum conjugate to xi. / 与 xi 共轭的动量。
        """
        self.W: Optional[cp.ndarray] = W
        self.box_p: Optional[cp.ndarray] = box_p
        self.R: Optional[cp.ndarray] = R
        self.xi: Optional[cp.ndarray] = xi
        self.p_xi: Optional[cp.ndarray] = p_xi
        self.components = tuple(components)
        self.component_taus = tuple(float(value) for value in component_taus)
        self.pressure_dof = int(pressure_dof)
        self.reference_box = reference_box
        self.reference_volume = reference_volume
        self.reference_target_stress = reference_target_stress
        self.reference_hydrostatic_pressure = reference_hydrostatic_pressure
        self.reference_deviatoric_sigma = reference_deviatoric_sigma

    def state_dict(self, state, conditions):
        """Own every chain/barostat variable and its reference metadata."""
        return _extension_state_dict(self)

    def load_state_dict(self, payload, state, conditions):
        """Validate configured layout before replacing dynamic variables."""
        _load_extension_state(self, payload, ('components', 'component_taus', 'pressure_dof'))

    def copy(self) -> "MTTKBarostatExtension":
        """Create a copy of this extension.
        创建此扩展的副本。

        Returns:
            New MTTKBarostatExtension object. / 新 MTTKBarostatExtension 对象。
        """
        new = self.__class__(
            W=self.W.copy() if hasattr(self.W, "copy") else self.W,
            box_p=self.box_p.copy() if self.box_p is not None else None,
            R=self.R.copy() if self.R is not None else None,
            xi=self.xi.copy() if self.xi is not None else None,
            p_xi=self.p_xi.copy() if self.p_xi is not None else None,
            components=self.components,
            component_taus=self.component_taus,
            pressure_dof=self.pressure_dof,
            reference_box=(
                self.reference_box.copy()
                if self.reference_box is not None
                else None
            ),
            reference_volume=(
                self.reference_volume.copy()
                if hasattr(self.reference_volume, "copy")
                else self.reference_volume
            ),
            reference_target_stress=(
                self.reference_target_stress.copy()
                if self.reference_target_stress is not None
                else None
            ),
            reference_hydrostatic_pressure=self.reference_hydrostatic_pressure,
            reference_deviatoric_sigma=(
                self.reference_deviatoric_sigma.copy()
                if self.reference_deviatoric_sigma is not None
                else None
            ),
        )
        return new

    def static_external_work(self):
        """Return static external-work data, or None for scheduled targets."""
        if self.reference_box is None:
            return None
        from .dynamics.ensembles.barostat_work import StaticExternalWork

        return StaticExternalWork(
            reference_box=self.reference_box,
            reference_volume=self.reference_volume,
            target_stress=self.reference_target_stress,
            hydrostatic_pressure=self.reference_hydrostatic_pressure,
            deviatoric_sigma=self.reference_deviatoric_sigma,
        )

    def configure_same_as(self, other: "MTTKBarostatExtension") -> bool:
        """Check if barostat configuration matches another extension.
        检查恒压器配置是否与另一个扩展匹配。

        For barostats, exact matching is not required as they equilibrate.
        / 对于恒压器，不需要精确匹配，因为它们会平衡。

        Args:
            other: Extension to compare with. / 要比较的扩展。

        Returns:
            Always True for barostat compatibility. / 对于恒压器兼容性始终为真。
        """
        return (
            self.components == other.components
            and self.component_taus == other.component_taus
            and self.pressure_dof == other.pressure_dof
            and self._optional_allclose(self.reference_box, other.reference_box)
            and self._optional_allclose(
                self.reference_volume,
                other.reference_volume,
            )
            and self._optional_allclose(
                self.reference_target_stress,
                other.reference_target_stress,
            )
            and self.reference_hydrostatic_pressure
            == other.reference_hydrostatic_pressure
            and self._optional_allclose(
                self.reference_deviatoric_sigma,
                other.reference_deviatoric_sigma,
            )
        )

    @staticmethod
    def _optional_allclose(left, right) -> bool:
        """Compare optional numeric arrays or scalars."""
        if left is None or right is None:
            return left is right
        return bool(cp.allclose(cp.asarray(left), cp.asarray(right)))


class NHThermostatExtension(Extension):
    """Extension for Nose-Hoover thermostat variables.
    Nose-Hoover 恒温器变量的扩展。

    Stores variables for the Nose-Hoover thermostat chain that maintains
    constant temperature in NVT simulations.
    / 存储 Nose-Hoover 恒温器链的变量，用于在 NVT 模拟中保持恒定温度。

    Attributes:
        Q: Thermostat mass parameters for chain, shape (M,).
            / 链的恒温器质量参数，形状 (M,)。
        eta: Thermostat position variables for chain, shape (M,).
            / 链的恒温器位置变量，形状 (M,)。
        p_eta: Thermostat momentum variables for chain, shape (M,).
            / 链的恒温器动量变量，形状 (M,)。
    """

    descriptor: str = "nh_thermostat"

    def __init__(
        self,
        Q: Optional[cp.ndarray] = None,
        eta: Optional[cp.ndarray] = None,
        p_eta: Optional[cp.ndarray] = None,
        t_tau: Optional[float] = None,
        tchain: Optional[int] = None,
        reference_target_temp: Optional[float] = None,
        particle_dof: Optional[int] = None,
    ) -> None:
        """Initialize Nose-Hoover thermostat extension.
        初始化 Nose-Hoover 恒温器扩展。

        Args:
            Q: Thermostat mass parameters. / 恒温器质量参数。
            eta: Thermostat position variables. / 恒温器位置变量。
            p_eta: Thermostat momentum variables. / 恒温器动量变量。
        """
        self.Q: Optional[cp.ndarray] = Q
        self.eta: Optional[cp.ndarray] = eta
        self.p_eta: Optional[cp.ndarray] = p_eta
        self.t_tau: Optional[float] = None if t_tau is None else float(t_tau)
        self.tchain: Optional[int] = None if tchain is None else int(tchain)
        self.reference_target_temp: Optional[float] = (
            None if reference_target_temp is None else float(reference_target_temp)
        )
        self.particle_dof: Optional[int] = (
            None if particle_dof is None else int(particle_dof)
        )

    def state_dict(self, state, conditions):
        """Own every chain/barostat variable and its reference metadata."""
        return _extension_state_dict(self)

    def load_state_dict(self, payload, state, conditions):
        """Validate configured layout before replacing dynamic variables."""
        _load_extension_state(self, payload, ('t_tau', 'tchain', 'reference_target_temp', 'particle_dof'))

    def copy(self) -> "NHThermostatExtension":
        """Create a copy of this extension.
        创建此扩展的副本。

        Returns:
            New NHThermostatExtension object. / 新 NHThermostatExtension 对象。
        """
        new = self.__class__(
            Q=self.Q.copy() if self.Q is not None else None,
            eta=self.eta.copy() if self.eta is not None else None,
            p_eta=self.p_eta.copy() if self.p_eta is not None else None,
            t_tau=self.t_tau,
            tchain=self.tchain,
            reference_target_temp=self.reference_target_temp,
            particle_dof=self.particle_dof,
        )
        return new

    def configure_same_as(self, other: "NHThermostatExtension") -> bool:
        """Check if thermostat configuration matches another extension.
        检查恒温器配置是否与另一个扩展匹配。

        Thermostat masses depend on target temperature, particle degrees of
        freedom, chain length, and coupling time, so these parameters must
        match before an existing extension can be reused.

        Args:
            other: Extension to compare with. / 要比较的扩展。

        Returns:
            True if the thermostat configuration metadata matches.
        """
        return (
            self.t_tau == other.t_tau
            and self.tchain == other.tchain
            and self.reference_target_temp == other.reference_target_temp
            and self.particle_dof == other.particle_dof
        )

    def get_thermostat_energy(self, state: State, context: Any) -> float:
        """Compute thermostat chain energy contribution.
        计算恒温器链能量贡献。

        Returns the energy-like contribution from thermostat variables
        according to Martyna, Tuckerman, Tobias, Klein (Mol Phys, 87, 1117).
        Thermostat chain energy = Sum(0.5*p_eta_k^2/Q_k) + L*k*T*eta_1
        + Sum(k*T*eta_k), where L = tdof (total degrees of freedom).
        / 根据 Martyna、Tuckerman、Tobias、Klein（Mol Phys、87、1117）
        返回恒温器变量的类能量贡献。恒温器链能量 = Sum(0.5*p_eta_k^2/Q_k)
        + L*k*T*eta_1 + Sum(k*T*eta_k)，其中 L = tdof（总自由度）。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context with target_temp.
                / 带有 target_temp 的模拟环境。

        Returns:
            Thermostat energy contribution in eV.
            / 恒温器能量贡献（eV）。
        """
        kT = Constants.kB * context.target_temp
        tdof = context.particle_dof(state)
        energy = (
            tdof * kT * self.eta[0]
            + kT * cp.sum(self.eta[1:])
            + cp.sum(0.5 * self.p_eta**2 / self.Q)
        )
        return float(energy)


class TSPINNHThermostatExtension(Extension):
    """Nosé--Hoover chain state coupled to canonical spin momenta."""

    descriptor: str = "tspin_nh_thermostat"

    def __init__(
        self,
        Q: Optional[cp.ndarray] = None,
        eta: Optional[cp.ndarray] = None,
        p_eta: Optional[cp.ndarray] = None,
        t_tau: Optional[float] = None,
        tchain: Optional[int] = None,
        reference_target_temp: Optional[float] = None,
        spin_dof: Optional[int] = None,
    ) -> None:
        self.Q = Q
        self.eta = eta
        self.p_eta = p_eta
        self.t_tau = None if t_tau is None else float(t_tau)
        self.tchain = None if tchain is None else int(tchain)
        self.reference_target_temp = (
            None if reference_target_temp is None else float(reference_target_temp)
        )
        self.spin_dof = None if spin_dof is None else int(spin_dof)

    def state_dict(self, state, conditions):
        return _extension_state_dict(self)

    def load_state_dict(self, payload, state, conditions):
        _load_extension_state(self, payload, ('t_tau', 'tchain', 'reference_target_temp', 'spin_dof'))

    def copy(self) -> "TSPINNHThermostatExtension":
        """Return an independent copy of chain state and configuration."""
        return self.__class__(
            Q=self.Q.copy() if self.Q is not None else None,
            eta=self.eta.copy() if self.eta is not None else None,
            p_eta=self.p_eta.copy() if self.p_eta is not None else None,
            t_tau=self.t_tau,
            tchain=self.tchain,
            reference_target_temp=self.reference_target_temp,
            spin_dof=self.spin_dof,
        )

    def configure_same_as(self, other: "Extension") -> bool:
        """Return whether another spin thermostat has compatible masses."""
        return (
            isinstance(other, TSPINNHThermostatExtension)
            and self.t_tau == other.t_tau
            and self.tchain == other.tchain
            and self.reference_target_temp == other.reference_target_temp
            and self.spin_dof == other.spin_dof
        )

    def get_thermostat_energy(self, state: State, context: Any) -> float:
        """Return the real-chain extended-energy contribution in eV."""
        kT = Constants.kB * context.target_temp
        real_chain = slice(0, self.tchain)
        energy = (
            self.spin_dof * kT * self.eta[0]
            + kT * cp.sum(self.eta[1:self.tchain])
            + cp.sum(
                0.5
                * self.p_eta[real_chain] ** 2
                / self.Q[real_chain]
            )
        )
        return float(energy)


def _extension_state_dict(extension):
    from .checkpoint import copy_payload
    return copy_payload(vars(extension))


def _load_extension_state(extension, payload, configuration):
    from .checkpoint import copy_payload
    from ._driver_checkpoint import require_match
    if not isinstance(payload, dict) or set(payload) != set(vars(extension)):
        raise ValueError("Extension checkpoint fields differ")
    owned = copy_payload(payload)
    for name in configuration:
        try:
            require_match(owned[name], copy_payload(getattr(extension, name)), f"extension.{name}")
        except ValueError as error:
            raise ValueError(f"Extension checkpoint configuration differs: {name}") from error
    for name, current in vars(extension).items():
        incoming = owned[name]
        if isinstance(current, (cp.ndarray, np.ndarray)):
            if not isinstance(incoming, np.ndarray) or (
                    incoming.shape != current.shape or incoming.dtype != current.dtype):
                raise ValueError(f"Extension checkpoint array layout differs: {name}")
            xp = np if isinstance(current, np.ndarray) else cp
            device = nullcontext() if xp is np else current.device
            with device:
                candidate = xp.asarray(incoming)
                if not bool(xp.isfinite(candidate).all()) or (name in ("Q", "W")
                        and not bool((candidate > 0).all())):
                    raise ValueError(f"Invalid extension checkpoint values: {name}")
                owned[name] = candidate
        elif (current is None) != (incoming is None):
            raise ValueError(f"Extension checkpoint optional field differs: {name}")
    vars(extension).update(owned)
