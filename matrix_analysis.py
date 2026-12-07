import sympy as sp
from collections import defaultdict
from symbols import s

def ctrb(A, B):
    '''
    build ctrb matrix from A,B
    '''
    n = A.shape[0]
    cols = [B]
    for k in range(1, n):
        cols.append(A @ cols[-1])     # next column = A * previous one
    return sp.Matrix.hstack(*cols)    # join cols

def pbh_test(A, B, lam):
    '''
    PBH test for a specified eigenvalue of A 
    '''
    n = A.shape[0]
    # build PBH matrix [[lambda * I - A]  [B]]
    pbh_matrix = sp.Matrix.hstack(lam * sp.eye(n) - A, B)
    # Return true if rank = n (ie. stabilisable or detectable)
    return pbh_matrix.rank(simplify=True) == n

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


