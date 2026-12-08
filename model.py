
import sympy as sp
import numpy as np

m, I_z, a, b, C_f, C_r, v_x = sp.symbols('m I_z a b C_f C_r v_x', positive=True)
s = sp.symbols('s')  


PARAMS = {
    m: 700, # kg
    I_z: 280, # kg m^2
    a: 1, # m
    b: sp.Rational(2,5), # m
    C_f: 4000, # N/rad
    C_r: 8000, # N/rad
    v_x: sp.Rational(3,2), # m/s
}

def vehicle_model():
    '''symbolic A, B, C, D with 
       x = (theta, Y, theta_dot, v_y), 
       u = (delta_f, delta_r)'''
    A = sp.Matrix([
        [0,   0, 1, 0],
        [v_x, 0, 0, 1],
        [0,   0, -(a**2*C_f + b**2*C_r)/(I_z*v_x), -(a*C_f - b*C_r)/(I_z*v_x)],
        [0,   0, -v_x - (a*C_f - b*C_r)/(m*v_x),   -(C_f + C_r)/(m*v_x)]])
    B = sp.Matrix([
        [0, 0],
        [0, 0],
        [a*C_f/I_z, -b*C_r/I_z],
        [C_f/m,      C_r/m]])
    C = sp.Matrix([[1, 0, 0, 0],
                   [0, 1, 0, 0]])
    D = sp.zeros(2, 2)
    return A, B, C, D

def numeric(M, params=PARAMS):
    '''sympy matrix to float numpy array'''
    return np.array(M.subs(params).tolist(), dtype=float)