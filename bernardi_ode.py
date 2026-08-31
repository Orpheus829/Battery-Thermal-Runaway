"""
Bernardi lumped thermal model — physics baseline (Layer 3b).
mCp * dT/dt = I²R_int + I*T*(dU/dT) - h*A*(T - T_amb)

No learned parameters. Runs in real-time at inference.
R_int fitted from NASA PCoE healthy discharge curves.
"""

import numpy as np
from scipy.integrate import solve_ivp
from typing import Optional, Tuple


class BernardiODE:
    """
    Lumped single-cell thermal model.

    Parameters
    ----------
    mCp       : thermal mass [J/K]
    h_conv    : convection coefficient [W/(m²·K)]
    A_surf    : cell surface area [m²]
    R_int     : internal resistance [Ω] — fit from data
    dU_dT     : entropic heat coefficient [V/K] — typical LFP/NMC value
    T_ambient : ambient temperature [°C]
    """

    def __init__(
        self,
        mCp: float = 100.0,
        h_conv: float = 5.0,
        A_surf: float = 0.003,
        R_int: float = 0.05,
        dU_dT: float = -0.0002,
        T_ambient: float = 25.0,
    ):
        self.mCp = mCp
        self.h_conv = h_conv
        self.A_surf = A_surf
        self.R_int = R_int
        self.dU_dT = dU_dT
        self.T_ambient = T_ambient

    def _rhs(self, t: float, T: np.ndarray,
             I_interp, T_amb: float) -> np.ndarray:
        """RHS of the ODE: dT/dt"""
        T_val = T[0]
        I = float(I_interp(t))

        Q_joule = I**2 * self.R_int
        Q_entropic = I * T_val * self.dU_dT
        Q_conv = self.h_conv * self.A_surf * (T_val - T_amb)

        dTdt = (Q_joule + Q_entropic - Q_conv) / self.mCp
        return [dTdt]

    def simulate(
        self,
        time_s: np.ndarray,
        current_A: np.ndarray,
        T0: float = 25.0,
        T_ambient: Optional[float] = None,
    ) -> np.ndarray:
        """
        Simulate temperature trajectory given time and current arrays.

        Parameters
        ----------
        time_s    : time array [s], shape (T,)
        current_A : current array [A], shape (T,)
        T0        : initial temperature [°C]
        T_ambient : override ambient temperature

        Returns
        -------
        T_phys : simulated temperature [°C], shape (T,)
        """
        from scipy.interpolate import interp1d

        T_amb = T_ambient if T_ambient is not None else self.T_ambient

        # Interpolate current for ODE solver
        I_interp = interp1d(time_s, current_A, kind="linear",
                            bounds_error=False, fill_value=(current_A[0], current_A[-1]))

        sol = solve_ivp(
            fun=lambda t, T: self._rhs(t, T, I_interp, T_amb),
            t_span=(time_s[0], time_s[-1]),
            y0=[T0],
            t_eval=time_s,
            method="RK45",
            rtol=1e-4,
            atol=1e-6,
            max_step=(time_s[-1] - time_s[0]) / len(time_s) * 5,
        )

        if sol.success:
            return sol.y[0]
        else:
            # Fallback: return initial temperature array on solver failure
            print(f"[BernardiODE] solver failed: {sol.message}")
            return np.full_like(time_s, T0)

    def physics_residual(
        self,
        time_s: np.ndarray,
        T_pred: np.ndarray,
        current_A: np.ndarray,
        T_ambient: Optional[float] = None,
    ) -> np.ndarray:
        """
        Compute physics residual ε_phys = dT/dt_pred - dT/dt_phys.
        Used as the physics loss term in the PINN.

        Returns residual array, shape (T-1,)
        """
        T_amb = T_ambient if T_ambient is not None else self.T_ambient

        dt = np.diff(time_s)
        dT_dt_pred = np.diff(T_pred) / (dt + 1e-8)

        # Physics-predicted dT/dt at each step
        I = current_A[:-1]
        T_mid = (T_pred[:-1] + T_pred[1:]) / 2.0

        Q_joule = I**2 * self.R_int
        Q_entropic = I * T_mid * self.dU_dT
        Q_conv = self.h_conv * self.A_surf * (T_mid - T_amb)
        dT_dt_phys = (Q_joule + Q_entropic - Q_conv) / self.mCp

        return dT_dt_pred - dT_dt_phys

    def fit_r_int(self, r_int: float) -> "BernardiODE":
        """Update R_int from data fitting."""
        self.R_int = r_int
        print(f"[BernardiODE] R_int set to {r_int:.4f} Ω")
        return self

    def summary(self) -> str:
        return (f"BernardiODE(mCp={self.mCp}, h={self.h_conv}, "
                f"A={self.A_surf}, R_int={self.R_int:.4f}, "
                f"T_amb={self.T_ambient}°C)")
