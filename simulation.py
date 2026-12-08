import numpy as np
import scipy.linalg as la
import scipy.integrate
import matplotlib.pyplot as plt

X_LABELS = [r"$\theta$ [rad]", r"$Y$ [m]", r"$\dot{\theta}$ [rad/s]", r"$v_y$ [m/s]"]
EPS_LABELS = [r"$\varepsilon_\theta$ [rad]", r"$\varepsilon_Y$ [m]",
              r"$\varepsilon_{\dot{\theta}}$ [rad/s]", r"$\varepsilon_{v_y}$ [m/s]"]
U_LABELS = [r"$\delta_f$ [rad]", r"$\delta_r$ [rad]"]
E_LABELS = X_LABELS[:2]

X0_LIST = [[0, 0.1, 0, 0], [0.05, 0, 0, 0], [0, 0, 0.5, 0]]
X0_NAMES = [r"$Y(0)=0.1$ m", r"$\theta(0)=0.05$ rad", r"$\dot{\theta}(0)=0.5$ rad/s"]
X0_OFFSET = X0_LIST[0]

def simulate_linear(A, z0, t):
    '''Solve dz/dt = A z from z0, returns (N, n)'''
    return simulate_sys(lambda t, z: A @ z, z0, t)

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
    Plot each column of Z against t on the panel ax (new figure if none).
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


def plot_states(t, runs, labels, names=None, title=None):
    '''
    2x2 panel, one state per panel, every run overlaid.
    runs: list of (N, 4) arrays, labels: 4 panel labels, names: one per run
    '''
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for i, ax in enumerate(axes.flat):
        for Z in runs:
            plot_response(t, Z[:, [i]], ylabel=labels[i], ax=ax)
        if names:
            ax.legend(names)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_inputs(t, runs, labels, names=None, title=None):
    '''
    1x2 panel, one input per panel, every run overlaid.
    runs: list of (N, 2) arrays, labels: 2 panel labels, names: one per run
    '''
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    for i, ax in enumerate(axes):
        for U in runs:
            plot_response(t, U[:, [i]], ylabel=labels[i], ax=ax)
        if names:
            ax.legend(names)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


