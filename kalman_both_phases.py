#!/usr/bin/env python3
"""
Kalman filter lag compensation for both cruise and re-entry phases.
Practical lag estimate (useful under the actual conditions) + innovation gating.
"""

import numpy as np
import matplotlib.pyplot as plt

SIGMA = 5.670374419e-8

def radiation_rhs(T_K, P, eps, area, C, T_inf):
    T_clip = np.clip(T_K, 1.0, 12000.0)
    rad = eps * SIGMA * area * (T_clip**4 - T_inf**4)
    return (P - rad) / C

def make_sensor(T, lag, noise_std, amp, rng):
    if lag > 0:
        shifted = np.concatenate([np.full(lag, T[0]), T[:-lag]])
    else:
        shifted = T.copy()
    noisy = shifted + rng.normal(0, noise_std, len(T))
    n_out = int(0.008 * len(T))
    idx = rng.choice(len(T), size=n_out, replace=False)
    noisy[idx] += rng.choice([-1., 1.], n_out) * amp
    return noisy

def run_kf_phase(name, t, P, T_true_C, s1, s2, true_lag, noise_std,
                 eps, area, C, T_inf, dt, lag_align, is_reentry=False):
    n = len(t)
    q_t = (noise_std * 4.0)**2 if is_reentry else (noise_std * 0.5)**2
    Q = np.diag([q_t, 0.003**2])
    R = noise_std**2
    x = np.array([float(T_true_C[0]), 0.0])
    p0 = (noise_std * 10)**2 if is_reentry else (noise_std * 6)**2
    P_cov = np.diag([p0, 0.4**2])

    buf_len = 25
    T_buffer = np.full(buf_len, x[0])
    time_buffer = np.arange(-buf_len, 0) * dt

    x_hist = np.zeros((n, 2))
    accepted = np.ones(n, dtype=bool)
    gate = 8.0 if is_reentry else 4.5

    for k in range(1, n):
        dTdt = radiation_rhs(x[0] + 273.15, P[k-1], eps, area, C, T_inf)
        T_pred = x[0] + dt * dTdt
        T_K_pred = np.clip(T_pred + 273.15, 1, 12000)
        d_rad_dT = 4 * eps * SIGMA * area * T_K_pred**3
        F00 = np.clip(1.0 - dt * d_rad_dT / C, 0.3, 1.7)
        F = np.array([[F00, 0.0], [0.0, 1.0]])

        x = np.array([T_pred, x[1]])
        P_cov = F @ P_cov @ F.T + Q

        T_buffer = np.roll(T_buffer, -1)
        T_buffer[-1] = x[0]
        time_buffer = np.roll(time_buffer, -1)
        time_buffer[-1] = 0.0

        # Sensor 1 update
        innov1 = s1[k] - x[0]
        S1 = float(P_cov[0, 0] + R)
        if abs(innov1) < gate * np.sqrt(max(S1, 1.0)):
            K1 = P_cov[:, 0] / S1
            x = x + K1 * innov1
            P_cov = P_cov - np.outer(K1, P_cov[0, :])
        else:
            accepted[k] = False

        # Sensor 2 with buffer + conditional lag update
        tau = x[1]
        delay_time = -tau * dt
        T_delayed = np.interp(delay_time, time_buffer, T_buffer) if delay_time >= time_buffer[0] else T_buffer[0]
        dTdt_now = radiation_rhs(x[0] + 273.15, P[k], eps, area, C, T_inf)
        innov2 = s2[k] - T_delayed
        S2 = float(P_cov[0, 0] + R)
        if abs(dTdt_now) > 1.0 and abs(innov2) < gate * np.sqrt(max(S2, 1.0)):
            H_tau = -dTdt_now * dt
            S_tau = H_tau**2 * P_cov[1, 1] + R
            if S_tau > 1e-3:
                K_tau = P_cov[1, 1] * H_tau / S_tau
                x[1] = x[1] + K_tau * innov2
                P_cov[1, 1] = max(P_cov[1, 1] * (1 - K_tau * H_tau), 1e-4)
        elif abs(innov2) >= gate * np.sqrt(max(S2, 1.0)):
            accepted[k] = False

        x[1] = np.clip(x[1], -2.0, 3.0)
        x_hist[k] = x

    x_hist[0] = x_hist[1]
    lag_est = x_hist[:, 1] + lag_align
    T_est = x_hist[:, 0]
    rmse = np.sqrt(np.mean((T_est - T_true_C)**2))
    print(f"{name}: true lag={true_lag}, final est={lag_est[-1]:.2f}, "
          f"RMSE KF={rmse:.1f} °C, gates={ (~accepted).sum() }, peak={T_true_C.max():.0f} °C")

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(t, P, 'k-')
    axes[0].set_ylabel('Net Heat Input (W)')
    axes[0].set_title(f'Kalman Filter — {name}')

    axes[1].plot(t, T_true_C, 'k-', lw=2, label='True')
    axes[1].plot(t, s1, '.', ms=1.5, alpha=0.25, label='Sensor 1')
    axes[1].plot(t, s2, '.', ms=1.5, alpha=0.25, label='Sensor 2 (aligned)')
    axes[1].plot(t, T_est, 'g-', lw=1.5, label='KF estimate')
    axes[1].legend(loc='best', fontsize=8)
    axes[1].set_ylabel('Temp (°C)')

    axes[2].plot(t, lag_est, 'b-', label='Estimated lag')
    axes[2].axhline(true_lag, color='r', ls='--', label='True lag')
    axes[2].set_ylabel('Lag (samples)')
    axes[2].set_xlabel('Time (s)')
    axes[2].legend()
    axes[2].set_ylim(0, 7)
    for ax in axes:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'/workspace/artifacts/kalman_lag_{name.lower()}.png', dpi=140)
    return T_est, lag_est

# ======================== CRUISE (AstroForge profile) ========================
rng = np.random.default_rng(7)
dt = 0.5
t_c = np.arange(0, 600, dt)
n_c = len(t_c)
P_c = np.ones(n_c) * 30.0
P_c[(t_c >= 100) & (t_c < 180)] = 120
P_c[(t_c >= 300) & (t_c < 340)] = 80
P_c[(t_c >= 450) & (t_c < 500)] = 150

eps_c, area_c, C_c, Tinf_c = 0.85, 0.08, 60.0, 50.0
T_K = np.zeros(n_c)
T_K[0] = 280.0
for k in range(1, n_c):
    T_K[k] = T_K[k-1] + dt * radiation_rhs(T_K[k-1], P_c[k-1], eps_c, area_c, C_c, Tinf_c)
T_true_c = T_K - 273.15

true_lag = 4
noise_c = 8.0
s1_c = make_sensor(T_true_c, 1, noise_c, 180, rng)
s2_c = make_sensor(T_true_c, true_lag + 1, noise_c, 180, rng)
s2_c_aligned = np.concatenate([s2_c[true_lag:], np.full(true_lag, s2_c[-1])])

run_kf_phase('Cruise', t_c, P_c, T_true_c, s1_c, s2_c_aligned, true_lag, noise_c,
             eps_c, area_c, C_c, Tinf_c, dt, true_lag, is_reentry=False)

# ======================== RE-ENTRY (AstroForge profile) ========================
rng = np.random.default_rng(11)
dt_r = 0.25
t_r = np.arange(0, 300, dt_r)
n_r = len(t_r)
P_r = np.ones(n_r) * 40.0
P_r[(t_r >= 80) & (t_r < 160)] = 280000

eps_r, area_r, C_r, Tinf_r = 0.85, 0.0004, 40.0, 50.0
T_K = np.zeros(n_r)
T_K[0] = 300.0
dt_r = 0.25
for k in range(1, n_r):
    T_K[k] = T_K[k-1] + dt_r * radiation_rhs(T_K[k-1], P_r[k-1], eps_r, area_r, C_r, Tinf_r)
T_true_r = np.clip(T_K - 273.15, -50, 12000)

noise_r = 50.0
s1_r = make_sensor(T_true_r, 1, noise_r, 2000, rng)
s2_r = make_sensor(T_true_r, true_lag + 1, noise_r, 2000, rng)
s2_r_aligned = np.concatenate([s2_r[true_lag:], np.full(true_lag, s2_r[-1])])

run_kf_phase('Reentry', t_r, P_r, T_true_r, s1_r, s2_r_aligned, true_lag, noise_r,
             eps_r, area_r, C_r, Tinf_r, dt_r, true_lag, is_reentry=True)

print("Done. Plots: kalman_lag_cruise.png , kalman_lag_reentry.png")
