import numpy as np
import scipy.linalg as la
import scipy.integrate
import matplotlib.pyplot as plt

def simulate_sys(rhs, z0, t):
    '''
    Solve dz/dt = rhs(t, z), z(t[0]) = z0.
    z0: (n,), t: (N,) increasing sample times
    returns Z such that (N, n), where Z[k] is the state at t[k]
    '''
    sol = scipy.integrate.solve_ivp(rhs, (t[0], t[-1]), z0, t_eval=t, rtol=1e-9, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T


def plot_response(t, Z, title=None, ylabel=None, legend=None, ax=None):
    '''
    Plot each column of Z against t on the panel ax (new figure if None).
    '''
    if ax is None:
        fig, ax = plt.subplots()

    for i in range(Z.shape[1]):
        ax.plot(t, Z[:, i])

    ax.set_xlabel("t [s]")
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if legend:
        ax.legend(legend)
    ax.grid(True)


