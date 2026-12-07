from collections import defaultdict
import sympy as sp
from matrix_analysis import ctrb
s = sp.symbols('s')
import control as ct
import numpy as np
import scipy.linalg as la

def split(A, B):
    '''
    split into controllable and uncontrollable parts
    state space x -> z = (z_co, z_uc)
    '''
    r = ctrb(A, B).rank()
    E = ctrb(A, B).columnspace()

    Emat = sp.Matrix.hstack(*E) # n x r, the e's from ctrb as columns
    V = Emat.T.nullspace() # all v such that e_i @ v = 0 - independent direction
    T_inv = sp.Matrix.hstack(*E, *V) # build T_inv matrix from co and uc cirections

    T = T_inv.inv()
    A_bar = T @ A @ T_inv
    B_bar = T @ B
    # split into blocks
    A_co, A_uc, B_co = A_bar[:r, :r], A_bar[r:, r:], B_bar[:r, :]
    return T, r, A_co, A_uc, B_co

def placeable_eigs(lam, A_uc, n):  
    '''
    check which placeable eigs left for A_co, B_co
    '''

    # if infeasible number of eigs passed
    if len(lam) != n:
        raise ValueError(f"Need exactly {n} eigenvalues, but got {len(lam)}!")

    for l in lam:
        if not sp.sympify(l).is_number or sp.sympify(l).has(sp.Float):
            raise ValueError(f"{l} must be an exact sympy friendly number - sp.I, sp.Rational, sp.sqrt etc)")

    # tally of each desired eig checked to include uncontrollable eigs
    desired = defaultdict(int)
    for l in lam:
        desired[l] += 1
    uc_eigs = A_uc.eigenvals()
    for l, num in uc_eigs.items():
        desired[l] -= num
        if desired[l] < 0:
            raise ValueError(f"Desired set must contain {uc_eigs}!")

    # remaining eigs in desired set can be placed
    desired_co = []
    for l, count in desired.items():
        desired_co += [l] * count
    return desired_co

def companion_form(A_co, B_co):
    '''           
    Build companion form matrices 
    z_co -> w (companion state)
    '''
    r = A_co.shape[0] # equivalent to rank of original A,B controllability matrix
    a = A_co.charpoly(s).all_coeffs()[::-1]  # controllable characteristic polynomial

    A_tilde = sp.zeros(r, r)
    for i in range(r - 1):
        A_tilde[i, i+1] = 1                 # 1's on superdiagonal
    for j in range(r):
        A_tilde[r-1, j] = -a[j]             # controllable coefficients on bottom row
    B_tilde = sp.zeros(r, 1)
    B_tilde[r-1, 0] = 1                     # 1 on last row

    W_co = ctrb(A_co, B_co)
    W_tilde = ctrb(A_tilde, B_tilde)
    T_tilde = W_tilde * W_co.inv()
    return T_tilde # transformation from Z_co -> w


def place_F_tilde(A_co, desired_co, r):      
    '''
    find desired gain in companion coordinates, w
    '''
    a = A_co.charpoly(s).all_coeffs()[::-1] # placeable coefficents
    desired_chp = sp.expand(sp.Mul(*[s - l for l in desired_co])) # desired coefficents
    alpha = sp.Poly(desired_chp, s).all_coeffs()[::-1] # alpha_0 ... alpha_n
    F_co_tilde = sp.Matrix([[a[i] - alpha[i] for i in range(r)]])
    return F_co_tilde


def make_cyclic(A, B):
    '''
    find F1 and a column i so that (A + B F1, b_i) is controllable, b_i = B[:, i]
    chain: x_{k+1} = A x_k + B u_k, each x_k independent of the earlier ones
    '''
    n, m = A.shape[0], B.shape[1]

    for i in range(m):                              # first nonzero column of B
        if B[:, i] != sp.zeros(n, 1):
            break

    #candidates = [sp.zeros(m, 1)] + [sp.eye(m)[:, j] for j in range(m)]   # u = 0, e1, ..., e_m

    col = i                                              # current column starts at b1
    x_chain, u_chain = [B[:, i]], []
    for k in range(n - 1):
        x_next = A @ x_chain[-1] + B[:, col]
        if sp.Matrix.hstack(*x_chain, x_next).rank() < len(x_chain) + 1:      # stalled
            for j in range(m):                           # new column of B outside the span so far
                if sp.Matrix.hstack(*x_chain, B[:, j]).rank() > len(x_chain):
                    col = j
                    break
            x_next = A @ x_chain[-1] + B[:, col]
        x_chain.append(x_next)
        u_chain.append(sp.eye(m)[:, col])              
    u_chain.append(sp.zeros(m, 1))                      

    X = sp.Matrix.hstack(*x_chain)                  # n x n
    U = sp.Matrix.hstack(*u_chain)                  # m x n
    F1 = U @ X.inv()                                # F1 x_k = u_k for every k
    return F1, i



def place_single(A, B, lambda_set):
    n = A.shape[0]
    T, r, A_co, A_uc, B_co = split(A, B)
    desired_co = placeable_eigs(lambda_set, A_uc, n)
    T_tilde = companion_form(A_co, B_co)
    F_co_tilde = place_F_tilde(A_co, desired_co, r)

    F_co = F_co_tilde @ T_tilde                      # back to z_co coords
    F_bar = F_co.row_join(sp.zeros(1, n - r))        # 0 feedback on uncontrollable part
    F = F_bar @ T                                    # back to x coords
    return F

def place_multi(A, B, lambda_set):
    m = B.shape[1]
    F1, i = make_cyclic(A, B)
    b = B[:, i]
    F2 = place_single(A + B @ F1, b, lambda_set)     # 1 x n
    e_i = sp.zeros(m, 1)
    e_i[i, 0] = 1
    return F1 + e_i @ F2                             # m x n


def ric_lqr_are(A, B, Q, R):
    """Stabilizing solution X of ARE
    and LQR gain F = -R^{-1} B^T X  with u = F x"""
    X = la.solve_continuous_are(A, B, Q, R)
    F = -la.solve(R, B.T @ X)
    return X, F