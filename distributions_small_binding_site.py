#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul 15 13:02:07 2025

@author: joshblythin-evans
"""

import numpy as np
from matplotlib import pyplot as plt
from scipy.optimize import root
import matplotlib

# Parameters (change as needed)
a_p = -3
a_m = -3
eta_pm = 0
N = 100

# Effective alpha params
def alpha_p(a_p, W, phi_T, pi10, pi11):
    return a_p - 1 - np.log(W - phi_T * (pi10 / (N + 1) + pi11 / (N + 2)))

def alpha_m(a_m, W, phi_T, pi01, pi11):
    return a_m - 1 - np.log(W - phi_T * (pi01 / (N + 1) + pi11 / (N + 2)))

# normalisiation constant
def norm_const(a_p, a_m, W, phi_T, pi10, pi01, pi11):
    al_p_val = alpha_p(a_p, W, phi_T, pi10, pi11)
    al_m_val = alpha_m(a_m, W, phi_T, pi01, pi11)

    Ainv = (1 + np.exp(- al_p_val ) +
            np.exp(- al_m_val) +
            np.exp(- al_p_val - al_m_val  - eta_pm / 2))
    return 1 / Ainv

# define implicit eqns to solve
def equations(pis, W, phi_T):
    pi00, pi01, pi10, pi11 = pis
    A = norm_const(a_p, a_m, W, phi_T, pi10, pi01, pi11)

    al_p_val = alpha_p(a_p, W, phi_T, pi10, pi11)
    al_m_val = alpha_m(a_m, W, phi_T, pi01, pi11)

    pi00_new = A
    pi10_new = A * np.exp(- al_p_val)
    pi01_new = A * np.exp(- al_m_val)
    pi11_new = A * np.exp(- al_p_val - al_m_val - eta_pm / 2)

    return [
        pi00 - pi00_new,
        pi01 - pi01_new,
        pi10 - pi10_new,
        pi11 - pi11_new,
        (pi00 + pi01 + pi10 + pi11) - 1
    ]

W_vals = np.linspace(0.00001, 0.5, 100)
phi_vals = np.linspace(0.01, 0.99, 100)
solutions = np.zeros((len(W_vals), len(phi_vals), 4))  

# Solver
for i, W in enumerate(W_vals):
    for j, phi_T in enumerate(phi_vals):
        init_guess = [0.001, 0.001, 0.001, 0.001]
        sol = root(equations, init_guess, args=(W, phi_T), method='lm', tol=1e-10)
        if sol.success:
            solutions[i, j, :] = sol.x
        else:
            solutions[i, j, :] = np.nan

# Extract  probabilites
pi00_sol = solutions[:, :, 0]
pi01_sol = solutions[:, :, 1]
pi10_sol = solutions[:, :, 2]
pi11_sol = solutions[:, :, 3]

# Compute mean and std deviation
mean_charge = pi10_sol - pi01_sol
variance = pi10_sol + pi01_sol - (mean_charge)**2
std_dev = np.sqrt(np.maximum(variance, 0))  

# Cphsyical constraint on solvent fractions phi_s = 1-2W-phi_P > 0
W_line = np.linspace(0.01, 0.49, 200)
phi_line = 1 - 2 * W_line
W_shade = np.linspace(0.01, 0.5, 500)
phi_shade = 1 - 2 * W_shade


