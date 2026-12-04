import sympy as sp
from collections import defaultdict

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
    pbh_matrix = sp.Matrix.hstack((lam * sp.eye(n) - A, B))
    # Return true if rank = n (ie. stabilisable or detectable)
    pbh_matrix.rank(simplify=True) == n


