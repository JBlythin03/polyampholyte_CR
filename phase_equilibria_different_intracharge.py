#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 17 12:34:48 2025

@author: joshblythin-evans
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root_scalar

# Parameters
alpha_p = -6.5
alpha_m = -6.5
eta_pp = 0
eta_mm = 0
N = 100
Np = 20
Nm = 10
Ns = Np+Nm
Fp = Np/Ns
Fm = Nm/Ns


# effective alpha params
def alpha_p_t_fn(alpha_p, phi_T, W, Q_p):
    try:
        val = alpha_p - 1 - np.log(W - Q_p/N * phi_T)
        return val if np.isfinite(val) else np.nan
    except:
        return np.nan

def alpha_m_t_fn(alpha_m, phi_T, W, Q_m):
    try:
        val = alpha_m - 1 - np.log(W - Q_m/N * phi_T)
        return val if np.isfinite(val) else np.nan
    except:
        return np.nan

# implicit equations for probabilities
def p_equation(p, alpha_t_val, eta, F):
    try:
        exp_term = np.exp(-alpha_t_val - eta * p * F)
        return p - exp_term / (1 + exp_term)
    except:
        return np.inf

def solve_p(alpha_func, alpha_param, eta, phi_T, W, Nc, F):
    def to_solve(p):
        Q = Nc * p
        alpha_t_val = alpha_func(alpha_param, phi_T, W, Q)
        if np.isnan(alpha_t_val):
            return np.inf
        return p_equation(p, alpha_t_val, eta, F)

    try:
        result = root_scalar(
            to_solve,
            bracket=(1e-6, 1 - 1e-6),
            method='bisect'
        )
        if result.converged:
            return result.root
        else:
            return np.nan
    except Exception:
        return np.nan


phi_T_vals = np.linspace(0.01, 0.99, 100)
W_vals = np.linspace(0.01, 0.5, 100)
PHI_T, W = np.meshgrid(phi_T_vals, W_vals)


P_p = np.full_like(PHI_T, np.nan) # probabilities
P_m = np.full_like(PHI_T, np.nan)
Q_p = np.full_like(PHI_T, np.nan)  # mean pos charge
Q_m = np.full_like(PHI_T, np.nan) # mean neg charge (net charge Q = Q_p-Q_m)
S = np.full_like(PHI_T, np.nan)  # standard dev


for i in range(PHI_T.shape[0]):
    for j in range(PHI_T.shape[1]):
        phi_T_ij = PHI_T[i, j]
        W_ij = W[i, j]

        # Solve for p_p and p_m
        p_p = solve_p(alpha_p_t_fn, alpha_p, eta_pp, phi_T_ij, W_ij, Np, Fp)
        p_m = solve_p(alpha_m_t_fn, alpha_m, eta_mm, phi_T_ij, W_ij, Nm, Fm)

        P_p[i, j] = p_p
        P_m[i, j] = p_m

        Q_p[i, j] = Np * p_p if not np.isnan(p_p) else np.nan
        Q_m[i, j] = Nm * p_m if not np.isnan(p_m) else np.nan

        if not np.isnan(p_p) and not np.isnan(p_m):
            var_p = p_p * (1 - p_p) / (eta_pp * Fp * p_p * (1 - p_p) + 1)
            var_m = p_m * (1 - p_m) / (eta_mm * Fm * p_m * (1 - p_m) + 1)
            S[i, j] = np.sqrt(Np*var_p + Nm*var_m)

W_dashed_vals_plus = (Np / N) * phi_T_vals
W_dashed_vals_minus = (Nm / N) * phi_T_vals

# feasibility constraint phis_s = 1-2W-phi_P > 0
W_line = np.linspace(0.01, 0.49, 200)
phi_line = 1 - 2 * W_line

W_shade = np.linspace(0.01, 0.5, 500)
phi_shade = 1 - 2 * W_shade



