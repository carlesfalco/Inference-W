import numpy as np
from scipy.integrate import solve_ivp

class agg_diff_1D_periodic: # solver of the nonlocal equation
    def __init__(self, L, N, dt, D, W_func, init_u, tmax):
        self.L = L
        self.N = N
        self.n = 2 * N
        self.dt = dt
        self.D = D
        self.W_func = W_func
        self.tmax = tmax

        self.printtime = 0.0

        self.dx = L / N
        self.x = np.linspace(-L + self.dx/2, L - self.dx/2, self.n)
        init_u = np.asarray(init_u, dtype=float)
        if init_u.shape[0] != self.n:
            raise ValueError(f"init_u must have length 2*N (={self.n} expected)")
        self.u0 = init_u.copy()

        # Build kernel samples so index 0 corresponds to x=0 (required for FFT conv)
        x_kernel = (np.arange(self.n) * self.dx)               # [0, dx, 2dx, ... , 2L-dx]
        x_kernel = np.where(x_kernel <= self.L, x_kernel, x_kernel - 2*self.L)
        self.W_grid = np.asarray(self.W_func(x_kernel), dtype=float)

        # Precompute FFT of kernel (no shift required because W_grid[0]==W(0))
        self.W_hat = np.fft.fft(self.W_grid)

        self.u_time = None
        self.t_time = None

    def _convolution(self, u):
        u_hat = np.fft.fft(u)
        conv = np.fft.ifft(self.W_hat * u_hat)
        return np.real(conv) * self.dx

    def _d1_periodic(self, f):
        return (np.roll(f, -1) - np.roll(f, 1)) / (2.0 * self.dx)

    def _d2_periodic(self, f):
        return (np.roll(f, -1) - 2.0 * f + np.roll(f, 1)) / (self.dx ** 2)

    def dpdt(self, t, u):
        if t - self.printtime > .1:
            print(t, end='\r')
            self.printtime = t

        diff_term = self.D * self._d2_periodic(u)
        Wu = self._convolution(u)
        dWu_dx = self._d1_periodic(Wu)
        flux_conv = u * dWu_dx
        conv_term = self._d1_periodic(flux_conv)
        return diff_term - conv_term

    def solve(self, method='RK45'):
        t_eval = np.arange(0.0, self.tmax + 1e-12, self.dt)
        sol = solve_ivp(fun=self.dpdt, t_span=(0.0, self.tmax), y0=self.u0,
                        method=method, t_eval=t_eval, vectorized=False)
        if not sol.success:
            raise RuntimeError("solve_ivp failed: " + str(sol.message))
        self.t_time = sol.t
        self.u_time = sol.y.T.copy()
        return self.t_time, self.u_time

