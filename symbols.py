
import sympy as sp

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