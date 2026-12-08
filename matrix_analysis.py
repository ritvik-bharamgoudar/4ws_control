import sympy as sp
from collections import defaultdict
from model import s
import scipy.linalg as la
import numpy as np

def ctrb(A, B):
    '''
    build ctrb matrix from A,B
    '''
    n = A.shape[0]
    cols = [B]
    for k in range(1, n):
        cols.append(A @ cols[-1])     # next column = A * previous one
    return sp.Matrix.hstack(*cols)    # join cols

def pbh_test(A, B, tol=1e-6):
    '''
    PBH test for eigenvalues with Re >= 0. 
    For detectability: pass A.T, C.T
    '''
    n = A.shape[0]
    for lam in np.linalg.eigvals(A):
        if lam.real > -tol:
            M = np.hstack([lam * np.eye(n) - A, B])
            if np.linalg.matrix_rank(M, tol=tol) < n:
                return False
    return True

def tf(A,B,C,D):
    n = A.shape[0]
    M = (s*sp.eye(n) - A).LUsolve(B) 
    return C @ M + D 

def char_poly(A):
    '''det(sI - A)'''
    return sp.factor(A.charpoly(s).as_expr())

def poles(A):
    '''Roots of det(sI - A)'''
    return sp.roots(sp.numer(sp.together(char_poly(A))), s)

def transmission_zeros(A, B, C, D):
    """Square case (p = m): the system matrix is square, so rank < n+m
    exactly when its determinant is 0. Returns (det, list of zeros)."""
    n = A.shape[0]
    top = sp.Matrix.hstack(A - s*sp.eye(n), B)
    bottom = sp.Matrix.hstack(C, D)
    M = sp.Matrix.vstack(top, bottom)
    d = sp.cancel(M.det())          # polynomial in s
    if d == 0:
        return d, "every z (max rank < n+m)"
    return d, sp.solve(d, s)        # [] if d is a nonzero constant
'''
def rank_at(A, B, C, D, z0):
    """Rank of the system matrix at the single value s = z0."""
    return system_matrix(A, B, C, D).subs(s, z0).rank(simplify=True)
'''

def ric_lqr(A, B, Q, R):
    '''
    Stabilizing solution X of ARE
    and LQR gain F = -R^{-1} B^T X  with u = F x
    '''
    X = la.solve_continuous_are(A, B, Q, R)
    F = -la.solve(R, B.T @ X)
    return X, F


def solve_regulator(A1, B1, A2, A3, D2):
    '''
    X, U with A1*X - X*A2 + A3 + B1*U = 0 and D1*X + D2 = 0
    '''
    X_top = -D2                                            # theta, Y
    rate  = X_top[0] @ A2                                  # theta_dot
    v_y   = X_top[1] @ A2 - A1[1, 0] * X_top[0]            # A1[1, 0] is v_x
    X_bot = np.vstack([rate, v_y])
    X = np.vstack([X_top, X_bot])

    A_dyn, B_dyn, E = A1[2:, 2:], B1[2:], A3[2:]
    U = np.linalg.solve(B_dyn, X_bot @ A2 - A_dyn @ X_bot - E)
    return X, U