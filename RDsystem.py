import numpy as np
from scipy.integrate import solve_ivp

# Numba imports

from numba import njit, prange, float64, int64

# ------------------ Numba-compiled helper routines ------------------

@njit(float64[:](float64[:], float64[:], float64[:], float64[:]), nogil=True)
def thomas_numba(a, b, c, d):
    """
    Thomas algorithm (non-cyclic) in nopython mode.
    a: upper diag length n-1
    b: main diag length n
    c: lower diag length n-1
    d: rhs length n
    returns solution x length n
    """
    n = b.size
    # make copies
    ac = a.copy()
    bc = b.copy()
    cc = c.copy()
    dc = d.copy()

    # forward sweep
    for i in range(1, n):
        m = cc[i-1] / bc[i-1]
        bc[i] = bc[i] - m * ac[i-1]
        dc[i] = dc[i] - m * dc[i-1]

    # back substitution
    x = np.empty(n, dtype=np.float64)
    x[-1] = dc[-1] / bc[-1]
    for i in range(n-2, -1, -1):
        x[i] = (dc[i] - ac[i] * x[i+1]) / bc[i]
    return x

@njit(float64[:](float64[:], float64[:], float64[:], float64, float64, float64[:]), nogil=True)
def cyclic_tridiag_numba(a, b, c, wrap_up, wrap_low, rhs):
    """
    Solve cyclic tridiagonal system using modified Thomas + Sherman-Morrison style.
    a: upper diag (n-1), b: main (n), c: lower (n-1)
    wrap_up, wrap_low: corner coefficients (scalars)
    rhs: rhs length n
    """
    n = b.size
    # build b_tilde
    b_tilde = b.copy()
    b_tilde[0] = b_tilde[0] - wrap_up
    b_tilde[-1] = b_tilde[-1] - wrap_low

    x0 = thomas_numba(a, b_tilde, c, rhs)

    # r vector for second solve
    r = np.zeros(n, dtype=np.float64)
    r[0] = wrap_up
    r[-1] = wrap_low
    z = thomas_numba(a, b_tilde, c, r)

    denom = 1.0 + z[0] + z[-1]
    if abs(denom) < 1e-14:
        # fallback: raise; in numba we cannot raise informative Python errors easily
        # return x0 (best effort) to avoid crash; user should check conditioning.
        return x0

    factor = (x0[0] + x0[-1]) / denom
    x = x0 - factor * z
    return x

@njit(nogil=True, parallel=True)
def solve_all_vjs_numba(a_mat, b_mat, c_mat, wrap_up_arr, wrap_low_arr, rhs, V_out):
    """
    Solve M cyclic tridiagonal systems in parallel.
    a_mat: shape (M, n-1)
    b_mat: shape (M, n)
    c_mat: shape (M, n-1)
    wrap_up_arr, wrap_low_arr: shape (M,)
    rhs: shape (n,)  (same rhs for each j)
    V_out: preallocated output array shape (M, n)
    """
    M = a_mat.shape[0]
    for j in prange(M):
        a = a_mat[j]
        b = b_mat[j]
        c = c_mat[j]
        wu = wrap_up_arr[j]
        wl = wrap_low_arr[j]
        vj = cyclic_tridiag_numba(a, b, c, wu, wl, rhs)
        # store result
        for i in range(vj.size):
            V_out[j, i] = vj[i]


@njit(float64[:](float64[:], float64), nogil=True)
def d1_periodic_numba(f, dx):
    """
    First derivative (central), periodic indexing. returns array same length as f.
    d/dx f_i = (f_{i+1} - f_{i-1}) / (2 dx)
    """
    n = f.size
    out = np.empty(n, dtype=np.float64)
    # i = 0
    out[0] = (f[1] - f[n-1]) / (2.0 * dx)
    # interior
    for i in range(1, n-1):
        out[i] = (f[i+1] - f[i-1]) / (2.0 * dx)
    # i = n-1
    out[n-1] = (f[0] - f[n-2]) / (2.0 * dx)
    return out

@njit(float64[:](float64[:], float64), nogil=True)
def d2_periodic_numba(f, dx):
    """
    Second derivative (Laplacian) periodic.
    (f_{i+1} - 2 f_i + f_{i-1})/dx^2
    """
    n = f.size
    out = np.empty(n, dtype=np.float64)
    out[0] = (f[1] - 2.0 * f[0] + f[n-1]) / (dx*dx)
    for i in range(1, n-1):
        out[i] = (f[i+1] - 2.0 * f[i] + f[i-1]) / (dx*dx)
    out[n-1] = (f[0] - 2.0 * f[n-1] + f[n-2]) / (dx*dx)
    return out

@njit(nogil=True)
def compute_rhs_numba(u, dx, d_u, M, a_mat, b_mat, c_mat, wrap_up_arr, wrap_low_arr, alphas, V_out):
    """
    Complete RHS compute in nopython mode.
    - Solve all v_j into V_out (M x n)
    - Compute S = sum_j alpha_j * v_j
    - Compute Sx, flux, conv term, diffusion term
    - Return rhs array length n
    NOTE: V_out must be preallocated (M,n) and is overwritten.
    """
    n = u.size
    # Solve elliptic problems (parallelized inside)
    # rhs_el = -u
    rhs_el = np.empty(n, dtype=np.float64)
    for i in range(n):
        rhs_el[i] = -u[i]

    # call parallel solver (will fill V_out)
    solve_all_vjs_numba(a_mat, b_mat, c_mat, wrap_up_arr, wrap_low_arr, rhs_el, V_out)

    # compute S = sum_j alpha_j * V[j,:]
    S = np.zeros(n, dtype=np.float64)
    for j in range(M):
        aj = alphas[j]
        for i in range(n):
            S[i] += aj * V_out[j, i]

    # derivatives and fluxes
    Sx = d1_periodic_numba(S, dx)   # (W*u)_x equivalent
    flux_conv = np.empty(n, dtype=np.float64)
    for i in range(n):
        flux_conv[i] = u[i] * Sx[i]
    conv_term = d1_periodic_numba(flux_conv, dx)
    diff_term = d_u * d2_periodic_numba(u, dx)

    rhs = np.empty(n, dtype=np.float64)
    for i in range(n):
        rhs[i] = diff_term[i] - conv_term[i]
    return rhs

# ------------------ Python class wrapper that uses numba routines ------------------

class agg_diff_multi_1D_periodic:
    """
    Same API as your original class but accelerated with numba:
      - Uses compiled cyclic-tridiag solver
      - Solves M elliptic systems in parallel with prange
      - compute_rhs_numba does all heavy work in nopython mode

    Usage:
        model = agg_diff_multi_1D_numba(L, N, dt, d_u, alphas, d_js, init_u, tmax)
        t, u_time = model.solve()
    """

    def __init__(self, L, N, dt, d_u, alphas, d_js, init_u, tmax):
        self.L = float(L)
        self.N = int(N)
        self.n = 2 * self.N
        self.dt = float(dt)
        self.d_u = float(d_u)

        self.alphas = np.asarray(alphas, dtype=np.float64).copy()
        self.d_js = np.asarray(d_js, dtype=np.float64).copy()
        if self.alphas.shape[0] != self.d_js.shape[0]:
            raise ValueError("alphas and d_js must have same length (number of substances M).")
        self.M = self.alphas.shape[0]

        self.dx = self.L / self.N
        # cell-centered grid
        self.x = np.linspace(-self.L + self.dx/2, self.L - self.dx/2, self.n)

        init_u = np.asarray(init_u, dtype=np.float64).copy()
        if init_u.size != self.n:
            raise ValueError(f"init_u must have length {self.n}")
        self.u0 = init_u.copy()

        self.tmax = float(tmax)

        # Precompute tridiagonal arrays stacked into matrices for numba:
        # a_mat shape (M, n-1), b_mat (M, n), c_mat (M, n-1), wrap arrays length M
        a_mat = np.zeros((self.M, self.n - 1), dtype=np.float64)
        b_mat = np.zeros((self.M, self.n), dtype=np.float64)
        c_mat = np.zeros((self.M, self.n - 1), dtype=np.float64)
        wrap_up_arr = np.zeros(self.M, dtype=np.float64)
        wrap_low_arr = np.zeros(self.M, dtype=np.float64)

        for j in range(self.M):
            d_j = self.d_js[j]
            alpha = d_j / (self.dx ** 2)
            beta = -2.0 * d_j / (self.dx ** 2) - 1.0
            a_mat[j, :] = alpha
            c_mat[j, :] = alpha
            b_mat[j, :] = beta
            wrap_up_arr[j] = alpha
            wrap_low_arr[j] = alpha

        # store as attributes (ensure C-contiguous)
        self.a_mat = np.ascontiguousarray(a_mat)
        self.b_mat = np.ascontiguousarray(b_mat)
        self.c_mat = np.ascontiguousarray(c_mat)
        self.wrap_up_arr = np.ascontiguousarray(wrap_up_arr)
        self.wrap_low_arr = np.ascontiguousarray(wrap_low_arr)

        # preallocate V_out scratch array (M x n)
        self.V_out = np.zeros((self.M, self.n), dtype=np.float64)

        # make sure alphas is contiguous float64
        self.alphas = np.ascontiguousarray(self.alphas)

        # storage for solution after solve
        self.u_time = None
        self.t = None

    def dpdt(self, t, u_flat):
        """
        This is the function passed to solve_ivp. It calls the compiled rhs
        compute function. (We do not attempt to compile the whole callback,
        because solve_ivp expects a Python callable.)
        """
        # Ensure input is float64 contiguous array
        u = np.asarray(u_flat, dtype=np.float64)
        rhs = compute_rhs_numba(u, self.dx, self.d_u,
                                self.M,
                                self.a_mat, self.b_mat, self.c_mat,
                                self.wrap_up_arr, self.wrap_low_arr,
                                self.alphas,
                                self.V_out)
        return rhs

    def solve(self, method='RK23'):
        t_eval = np.arange(0.0, self.tmax + 1e-12, self.dt)
        sol = solve_ivp(fun=self.dpdt, t_span=(0.0, self.tmax), y0=self.u0, method=method, t_eval=t_eval)
        if not sol.success:
            raise RuntimeError("solve_ivp failed: " + str(sol.message))
        self.t = sol.t
        self.u_time = sol.y.T.copy()
        return self.t, self.u_time

    def mass_time(self):
        if getattr(self, 'u_time', None) is None:
            raise RuntimeError("No solution stored. Run solve() first.")
        return np.sum(self.u_time, axis=1) * self.dx