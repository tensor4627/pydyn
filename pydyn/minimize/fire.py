"""FIRE (Fast Inertial Relaxation Engine) structural optimizer.
FIRE（快速惯性弛豫引擎）结构优化器。

Reference: Bitzek et al., Phys. Rev. Lett. 97, 170201 (2006)
"""

import cupy as cp


class FIRE:
    """FIRE optimizer operating on flat DOF arrays.
    在平坦自由度数组上运行的 FIRE 优化器。

    FIRE does not know about states, force models, or contexts. A
    Minimization driver evaluates forces through a DOFAdapter and calls
    update(x, forces).
    / FIRE 不知道状态、力模型或环境。Minimization 驱动器通过
    DOFAdapter 评估力，然后调用 update(x, forces)。

    The internal velocity (self._v) is a fictitious velocity in DOF space
    with unit effective mass. For cell DOF and spin DOF this has no physical
    meaning beyond driving convergence.
    / 内部速度 (self._v) 是自由度空间中的虚拟速度，有效质量为单位质量。
    对于晶胞自由度和自旋自由度，这没有超出驱动收敛的物理意义。

    Example:
        # Relax atoms only
        # 仅弛豫原子
        dof = AtomDOF(state)
        opt = FIRE()
        min_driver = Minimization(dof, opt, force_evaluator, context)
        min_driver.run(max_steps=500, fmax=0.05)

        # Relax atoms + cell + spins
        # 弛豫原子、晶胞和自旋
        dof = CompositeDOF(state, [
            AtomDOF(state),
            CellDOF(state),
            SpinDOF(state),
        ])
        opt = FIRE()
    """

    def __init__(
        self,
        dt_start: float = 0.01,
        dt_max: float = 0.1,
        N_min: int = 5,
        f_inc: float = 1.1,
        f_dec: float = 0.5,
        alpha_start: float = 0.1,
        f_alpha: float = 0.99,
    ):
        """
        Args:
            dt_start: Initial timestep (fictitious time units).
                / 初始时间步（虚拟时间单位）。
            dt_max: Maximum allowed timestep. / 最大允许时间步。
            N_min: Steps with P > 0 before dt is increased.
                / P > 0 的步数超过此值后增大 dt。
            f_inc: Factor to increase dt. / 增大 dt 的因子。
            f_dec: Factor to decrease dt after P <= 0. / P <= 0 后减小 dt 的因子。
            alpha_start: Initial velocity mixing parameter.
                / 初始速度混合参数。
            f_alpha: Factor to decrease alpha. / 减小 alpha 的因子。
        """
        self.dt_start = dt_start
        self.dt = dt_start
        self.dt_max = dt_max
        self.N_min = N_min
        self.f_inc = f_inc
        self.f_dec = f_dec
        self.alpha = alpha_start
        self.alpha_start = alpha_start
        self.f_alpha = f_alpha

        self._N_pos: int = 0
        self._v: cp.ndarray = None

    def update(self, x: cp.ndarray, forces: cp.ndarray) -> cp.ndarray:
        """Return the next DOF vector from current positions and forces.
        根据当前位置和力返回下一步自由度向量。

        This is the pure optimizer operation: it does not know about force
        models, contexts, or state objects.
        / 这是纯优化器操作：它不知道力模型、环境或状态对象。
        """
        f = forces

        if self._v is None or self._v.shape != x.shape:
            self._v = cp.zeros_like(x)

        # --- velocity update (unit-mass semi-implicit Euler) ---
        self._v += self.dt * f

        # --- FIRE power and velocity mixing ---
        P = float(cp.dot(f, self._v))
        f_norm = float(cp.linalg.norm(f))
        v_norm = float(cp.linalg.norm(self._v))

        if f_norm > 0:
            # Mix velocity toward force direction
            # 将速度混合到力的方向
            self._v = (
                (1.0 - self.alpha) * self._v
                + self.alpha * (f / f_norm) * v_norm
            )

        # --- dt and alpha adaptation ---
        if P > 0:
            self._N_pos += 1
            if self._N_pos > self.N_min:
                self.dt = min(self.dt * self.f_inc, self.dt_max)
                self.alpha *= self.f_alpha
        else:
            self._N_pos = 0
            self._v = cp.zeros_like(self._v)
            self.dt *= self.f_dec
            self.alpha = self.alpha_start

        # --- position update ---
        return x + self.dt * self._v

    def reset(self) -> None:
        """Reset optimizer state (velocity, dt, alpha).
        重置优化器状态（速度、dt、alpha）。

        Call this if coordinates are externally modified between runs.
        / 如果坐标在运行之间被外部修改，请调用此方法。
        """
        if self._v is not None:
            self._v = cp.zeros_like(self._v)
        self._N_pos = 0
        self.alpha = self.alpha_start
