# Dual Temperature Sensor Fusion with Lag Estimation
## Kalman Filter for Spacecraft Thermal Monitoring

This repository demonstrates a practical Kalman filter that fuses two temperature sensors on a spacecraft while estimating and compensating for inter-sensor time lag. The same filter is applied to both the cruise phase and the atmospheric re-entry phase of an asteroid-mining mission profile.

The process model is based on radiation heat transfer (no convection). Outliers are rejected with innovation gating, and a residual lag state is estimated only when the temperature is changing enough for the lag to be observable.

![KalmanFilterCruise](KalmanFilterCruise.png)
![KalmanFilterReentry](KalmanFilterReentry.png)

---

## Physical Model

The thermal node obeys the radiation energy balance:

```
C * dT/dt = P(t) - epsilon * sigma * A * (T^4 - T_inf^4)
```

where

- `C` is the thermal capacity (J/K),
- `P(t)` is the net heat input (W) — solar + internal dissipation in cruise, external aerodynamic heating in re-entry,
- `epsilon` is the surface emissivity,
- `sigma` is the Stefan-Boltzmann constant,
- `A` is the effective radiating area (m²),
- `T_inf` is the effective sink temperature (K).

Temperatures inside the filter are carried in °C; the radiation term converts to kelvin internally.

---

## State and Filter Structure

The filter state is

```
x = [temperature (°C), residual_lag (samples)]
```

- **Temperature** is predicted with the radiation model above.
- **Residual lag** is the small remaining delay after a coarse alignment of sensor 2. It is modeled as nearly constant (very small process noise) and is updated only when `|dT/dt|` is large enough for the lag to be observable.

### Process-noise and measurement-noise matrices

```
Q = diag([q_temperature, 0.003²])
R = noise_std²
```

- `q_temperature` is larger during re-entry so the filter can follow the rapid temperature rise.
- `0.003²` keeps the residual lag almost constant unless the measurements strongly indicate otherwise.

### Initial covariance

```
P = diag([p0, 0.4²])
```

`0.4` samples is a reasonable initial uncertainty on the residual lag after coarse alignment.

---

## Key Implementation Details

### 1. Coarse alignment (outside the filter)
Sensor 2 is shifted by an initial lag (`lag_align`) obtained from cross-correlation or hardware calibration:

```python
s2_aligned = np.concatenate([s2[lag_align:], np.full(lag_align, s2[-1])])
```

### 2. History buffer
A short circular buffer stores the filter’s recent temperature estimates so a delayed measurement can be compared with the temperature that existed `tau` samples earlier:

```python
T_delayed = np.interp(-tau * dt, time_buffer, T_buffer)
```

### 3. Predict step
```python
T_pred = T + dt * radiation_rhs(...)
F = [[1 - dt * d(rad)/dT / C,  0],
     [0,                       1]]
P = F @ P @ F.T + Q
```

### 4. Update with sensor 1 (direct)
Standard scalar update with innovation gating:

```python
if abs(innovation) < gate * sqrt(S):
    # accept and update
else:
    # reject as outlier
```

### 5. Update with sensor 2 (delayed) + lag correction
```python
innovation = s2 - T_delayed
if abs(dT/dt) > 1.0 and abs(innovation) < gate * sqrt(S):
    # update residual lag with local linearization H_tau = -dT/dt * dt
```

The lag state is clipped to a few samples to keep the linearization valid.

### 6. Total lag
```python
total_lag = residual_lag + lag_align
```

---

## Results

### Cruise phase
- Heat-input profile: 30 W baseline with pulses to 120 W, 80 W and 150 W
- Peak temperature: ~116 °C
- True lag: 4 samples
- Estimated lag: ~3.9 samples
- RMSE of KF temperature estimate: ~4 °C
- Outliers rejected by innovation gate: ~18

### Re-entry phase
- Heat-input profile: 40 W baseline with a 280 kW aerodynamic heating pulse
- Peak temperature: ~10 700 °C
- True lag: 4 samples
- Estimated lag: ~4.0 samples
- RMSE of KF temperature estimate: ~120 °C (on a 10 000 °C signal)
- Outliers rejected: ~100

The filter tracks the extreme re-entry pulse, keeps the lag estimate stable, and rejects sensor spikes without clipping legitimate high-temperature data.

---

## How to Run

```bash
python kalman_both_phases.py
```

Outputs:
- `kalman_lag_cruise.png`
- `kalman_lag_reentry.png`

Console metrics for both phases are printed as well.

---

## Design Notes

- The approach is a standard augmented-state Kalman filter: the quantity that cannot be measured directly (residual lag) is placed in the state and inferred from the measurements, exactly as velocity is inferred from position measurements.
- Lag is observable only while temperature is changing; the conditional update enforces this.
- Innovation gating provides statistically principled outlier rejection that does not require hard temperature thresholds (important when re-entry can legitimately exceed 10 000 °C).
- The same code path serves both the benign cruise environment and the extreme re-entry environment; only noise intensities, the innovation gate, and the thermal parameters change.

---

## Files

- `kalman_both_phases.py` — main demonstration (cruise + re-entry)

---

