#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug 12 14:13:57 2025

@author: joshblythin-evans
"""
# Computes phase equilibria and charge dsitributions when saddle point 
# approximations dont hold
import numpy as np
from scipy.special import gammaln
from scipy.optimize import root
import matplotlib.pyplot as plt


# Parameters

params = dict(
    N_plus=20,
    N_minus=20,
    N = 70,
    alpha_plus=-6.5,
    alpha_minus=-6.5,
    eta_pp= 0,
    eta_mm= 0,
    eta_pm= 9

    
)
params['N_s'] = params['N_plus'] + params['N_minus']
params['N_denom'] = params['N']  

def log_binomial_coeff(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)

# effective free energy
def compute_u_grid(params):
    Np = params['N_plus']
    Nm = params['N_minus']
    zp = np.arange(Np + 1)
    zm = np.arange(Nm + 1)
    ZP, ZM = np.meshgrid(zp, zm, indexing='ij')
    a_p = params['alpha_plus']
    a_m = params['alpha_minus']
    e_pp = params['eta_pp']
    e_mm = params['eta_mm']
    e_pm = params['eta_pm']
    N_s = params['N_s']

    u = (a_p * ZP + a_m * ZM +
         (e_pp / (2.0 * N_s)) * ZP**2 +
         (e_mm / (2.0 * N_s)) * ZM**2 +
         (e_pm / N_s) * ZP * ZM -
         (log_binomial_coeff(Np, ZP) + log_binomial_coeff(Nm, ZM)))
    return ZP, ZM, u


ZP_grid, ZM_grid, u_grid = compute_u_grid(params)
N_denom = params.get('N_denom', params['N_s'])

# cimpute charge dist and moments
def compute_pi_and_stats(phi_plus, phi_minus):
    if phi_plus <= 0 or phi_minus <= 0:
        return None, None, None, None, None
    x = -u_grid + ZP_grid * np.log(phi_plus) + ZM_grid * np.log(phi_minus)
    x_max = np.max(x)
    ex = np.exp(x - x_max)
    A_inv = np.sum(ex) * np.exp(x_max)
    A = 1.0 / A_inv
    pi = A * np.exp(x)
    sum_pi = np.sum(pi)
    if sum_pi <= 0 or not np.isfinite(sum_pi):
        return None, None, None, None, None
    pi = pi / sum_pi
    Q_p = np.sum(ZP_grid * pi)
    Q_m = np.sum(ZM_grid * pi)
    Q_mean = Q_p - Q_m
    Q_std = np.sqrt(np.sum(pi * ((ZP_grid - ZM_grid) - Q_mean)**2))
    return pi, Q_p, Q_m, Q_mean, Q_std

def solve_phi_plus_minus(phi_T, W, phi_init=(0.1, 0.1), tol=1e-8):
    def residuals(phi):
        phi_plus, phi_minus = phi
        pi, Q_p, Q_m, _, _ = compute_pi_and_stats(phi_plus, phi_minus)
        if pi is None:
            return np.array([1e3, 1e3])
        r1 = phi_plus - (W - phi_T * Q_p / N_denom)
        r2 = phi_minus - (W - phi_T * Q_m / N_denom)
        return np.array([r1, r2])
    sol = root(residuals, x0=np.array(phi_init), method='hybr', tol=tol)
    if not sol.success:
        return None
    phi_plus_sol, phi_minus_sol = sol.x
    if phi_plus_sol <= 0 or phi_minus_sol <= 0:
        return None
    phi_s = 1.0 - phi_plus_sol - phi_minus_sol - phi_T
    if phi_s < 0:
        return None
    pi, Q_p, Q_m, Q_mean, Q_std = compute_pi_and_stats(phi_plus_sol, phi_minus_sol)
    if pi is None:
        return None
    return dict(phi_plus=phi_plus_sol, phi_minus=phi_minus_sol,
                pi=pi, Q_p=Q_p, Q_m=Q_m,
                Q_mean=Q_mean, Q_std=Q_std, phi_s=phi_s)


W_vals     = np.linspace(0.01, 0.5, 150)    # y-axis
phi_T_vals = np.linspace(0.01, 0.99, 150)   # x-axis

Q_mean_grid  = np.full((len(W_vals), len(phi_T_vals)), np.nan)
Q_std_grid   = np.full_like(Q_mean_grid, np.nan)
Q_p_grid     = np.full_like(Q_mean_grid, np.nan)
Q_m_grid     = np.full_like(Q_mean_grid, np.nan)
phi_guess_plus  = np.full_like(Q_mean_grid, np.nan)
phi_guess_minus = np.full_like(Q_mean_grid, np.nan)

# Object array for full pi distributions
pi_grid = np.empty((len(W_vals), len(phi_T_vals)), dtype=object)

for i, W in enumerate(W_vals):
    for j, phi_T in enumerate(phi_T_vals):
        if j > 0 and not np.isnan(phi_guess_plus[i, j-1]):
            init = (phi_guess_plus[i, j-1], phi_guess_minus[i, j-1])
        elif i > 0 and not np.isnan(phi_guess_plus[i-1, j]):
            init = (phi_guess_plus[i-1, j], phi_guess_minus[i-1, j])
        else:
            init = (max(1e-3, 0.5*W), max(1e-3, 0.5*W))
        sol = solve_phi_plus_minus(phi_T, W, phi_init=init)
        if sol is None:
            for guess in [(0.1*W, 0.9*W), (0.9*W, 0.1*W), (0.5, 0.5*W)]:
                sol = solve_phi_plus_minus(phi_T, W, phi_init=guess)
                if sol is not None:
                    break
        if sol is None:
            continue
        pi_grid[i, j] = sol['pi']  # store full distribution
        Q_mean_grid[i, j] = sol['Q_mean']
        Q_std_grid[i, j]  = sol['Q_std']
        Q_p_grid[i, j]    = sol['Q_p']
        Q_m_grid[i, j]    = sol['Q_m']
        phi_guess_plus[i, j]  = sol['phi_plus']
        phi_guess_minus[i, j] = sol['phi_minus']


# Compute charge distribution at mixture composition (phi_T_target, W_target)
phi_T_target = 0.5
W_target = 0.08

j_W = (np.abs(W_vals - W_target)).argmin()
i_phi_T = (np.abs(phi_T_vals - phi_T_target)).argmin()

pi_target = pi_grid[j_W, i_phi_T]
if pi_target is not None:
    Zp_vals = np.arange(params['N_plus'] + 1)
    Zm_vals = np.arange(params['N_minus'] + 1)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(pi_target, origin='lower', aspect='auto',
                   extent=[Zm_vals[0], Zm_vals[-1], Zp_vals[0], Zp_vals[-1]],
                   cmap='hot')
    ax.set_xlabel(r'$z_-$')
    ax.set_ylabel(r'$z_+$')
    ax.set_title(fr'$\pi(z_+, z_-)$ at $\phi_T={phi_T_vals[i_phi_T]:.3f}$, $W={W_vals[j_W]:.3f}$')
    fig.colorbar(im, ax=ax, label='Probability')
    plt.tight_layout()
    plt.show()
else:
    print("No solution found for chosen phi_T and W.")
    

Np = params['N_plus']
Nm = params['N_minus']
N = params['N']
    
# salt saturation curves
W_dashed_vals_plus = (Np / N) * phi_T_vals
W_dashed_vals_minus = (Nm / N) * phi_T_vals


# feasibilitty constraint
W_line = np.linspace(0.01, 0.49, 200)
phi_line = 1 - 2 * W_line

W_shade = np.linspace(0.01, 0.5, 500)
phi_shade = 1 - 2 * W_shade

Np = params['N_plus']
Nm = params['N_minus']
N  = params['N']



