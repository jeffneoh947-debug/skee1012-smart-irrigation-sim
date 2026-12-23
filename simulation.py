# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 16:43:27 2026

@author: jeffn
"""

"""
SKEE1012 Group Project Simulation
Title: Solar-Powered Sensor-Controlled Smart Irrigation vs. Fixed-Time Irrigation
Theme: Smart Agriculture — Electrical Engineering for Water Efficiency (SDGs 2, 6, 12)

Outputs generated in ./outputs/:
  - timeseries_data.csv
  - summary_metrics.csv
  - moisture_comparison.png
  - water_energy_summary.png
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==============================================================================
# 1. STATED TEST CONDITIONS & SYSTEM PARAMETERS
# ==============================================================================
DAYS = 14
DT_MIN = 5                                # Simulation timestep (minutes)
STEPS_PER_DAY = (24 * 60) // DT_MIN       # 288 steps/day
TOTAL_STEPS = DAYS * STEPS_PER_DAY        # 4,032 total steps

# Single-zone raised bed & soil storage model
BED_AREA_M2 = 10.0                        # 10 m^2 plot (e.g., 10 m x 1 m bed)
EFFECTIVE_CAPACITY_L = 200.0              # Available soil water from 0% to 100% (1% = 2 L)
INITIAL_MOISTURE_PCT = 55.0               # Starting moisture at Day 1, 00:00
STRESS_THRESHOLD_PCT = 25.0               # Below this % counts as crop water-stress time
INFILTRATION_EFF = 0.80                   # Fraction of rainfall entering root zone
DRIP_EFF = 0.85                           # Fraction of pumped water reaching root zone

# Rainfall events: (day_1_indexed, start_hour, duration_hours, total_rainfall_mm)
# 1 mm rain over 1 m^2 = 1 L water -> multiplied by BED_AREA_M2
RAIN_EVENTS = [
    (3, 15.0, 1.5, 10.0),                 # Day 3 afternoon rain (10 mm)
    (7, 14.0, 2.0, 14.0),                 # Day 7 heavy shower (14 mm)
    (11, 15.5, 1.5, 8.0),                 # Day 11 afternoon rain (8 mm)
]
ET_SUNNY_L_PER_DAY = 50.0                 # Crop evapotranspiration on sunny day (5 mm/day)
ET_RAINY_L_PER_DAY = 25.0                 # Reduced ET on rainy/overcast day

# Pump & electrical specifications (12 V DC solar micro-pump)
PUMP_FLOW_L_PER_MIN = 2.0                 # 120 L/h drip-irrigation pump
PUMP_VOLTAGE_V = 12.0
PUMP_CURRENT_A = 3.0
PUMP_POWER_W = PUMP_VOLTAGE_V * PUMP_CURRENT_A  # 36.0 W
FIXED_TIMER_POWER_W = 0.2                 # Basic digital timer idle draw
SENSOR_CTRL_POWER_W = 0.5                 # ESP32 + soil moisture sensor avg draw

# Solar PV & battery sizing parameters (for energy balance summary)
PEAK_SUN_HOURS = 4.5                      # Conservative tropical average (h/day)
SOLAR_DERATING = 0.75                     # Dust, temperature & charge-controller loss
BATTERY_NOMINAL_WH = 12.0 * 7.0           # 12 V, 7 Ah battery (84 Wh)
BATTERY_USABLE_DOD = 0.80                 # 80% usable depth of discharge (e.g., LiFePO4)

# Fixed-time baseline schedule (minutes from midnight): 07:00-07:20 & 17:00-17:20
FIXED_WINDOWS_MIN = [
    (7 * 60, 7 * 60 + 20),
    (17 * 60, 17 * 60 + 20),
]                                         # Total = 40 min/day (80 L/day)

# Sensor-controlled hysteresis & safety thresholds
MOISTURE_ON_PCT = 30.0                    # Pump turns ON below 30%
MOISTURE_OFF_PCT = 60.0                   # Pump turns OFF at/above 60%
MAX_CYCLE_MIN = 60                        # Max continuous pump runtime safety cutoff
COOLDOWN_MIN = 30                         # Forced OFF cooldown after safety cutoff
MAX_CYCLE_STEPS = MAX_CYCLE_MIN // DT_MIN
COOLDOWN_STEPS = COOLDOWN_MIN // DT_MIN
SENSOR_NOISE_STD_PCT = 0.4                # Realistic small sensor measurement noise

OUTPUT_DIR = "outputs"


# ==============================================================================
# 2. WEATHER PROFILE GENERATOR
# ==============================================================================
def build_weather_profile(days=DAYS, rain_events=RAIN_EVENTS):
    """Generate deterministic 5-minute rainfall (L) and crop ET loss (L) arrays."""
    total_steps = days * STEPS_PER_DAY
    rain_L = np.zeros(total_steps, dtype=float)
    et_L = np.zeros(total_steps, dtype=float)
    rainy_days = {event[0] for event in rain_events}

    # Diurnal evapotranspiration curve peaking at 12:00 (half-sine from 06:00 to 18:00)
    hours = (np.arange(STEPS_PER_DAY) * DT_MIN) / 60.0
    daylight = (hours >= 6.0) & (hours < 18.0)
    base_weights = np.where(daylight, np.sin(np.pi * (hours - 6.0) / 12.0), 0.0)
    base_weights /= base_weights.sum()

    for day in range(days):
        s = day * STEPS_PER_DAY
        e = s + STEPS_PER_DAY
        daily_et = ET_RAINY_L_PER_DAY if (day + 1) in rainy_days else ET_SUNNY_L_PER_DAY
        et_L[s:e] = daily_et * base_weights

    # Distribute rainfall evenly across each event window
    for day_1idx, start_hr, duration_hr, total_mm in rain_events:
        start_step = (day_1idx - 1) * STEPS_PER_DAY + int(round((start_hr * 60.0) / DT_MIN))
        n_steps = int(round((duration_hr * 60.0) / DT_MIN))
        end_step = min(start_step + n_steps, total_steps)
        if 0 <= start_step < total_steps and end_step > start_step:
            per_step_L = (total_mm * BED_AREA_M2) / (end_step - start_step)
            rain_L[start_step:end_step] += per_step_L

    return rain_L, et_L


# ==============================================================================
# 3. SOIL WATER BALANCE HELPER
# ==============================================================================
def update_soil_water(current_pct, water_pumped_L, rain_L, et_loss_L):
    """Apply water balance for one timestep. Returns (next_moisture_pct, drainage_loss_L)."""
    current_water_L = (current_pct / 100.0) * EFFECTIVE_CAPACITY_L
    inflow_L = (water_pumped_L * DRIP_EFF) + (rain_L * INFILTRATION_EFF)
    raw_water_L = current_water_L + inflow_L - et_loss_L

    if raw_water_L > EFFECTIVE_CAPACITY_L:
        drainage_L = raw_water_L - EFFECTIVE_CAPACITY_L
        next_water_L = EFFECTIVE_CAPACITY_L
    elif raw_water_L < 0.0:
        drainage_L = 0.0
        next_water_L = 0.0
    else:
        drainage_L = 0.0
        next_water_L = raw_water_L

    next_pct = (next_water_L / EFFECTIVE_CAPACITY_L) * 100.0
    return next_pct, drainage_L


# ==============================================================================
# 4. SIMULATION MODES
# ==============================================================================
def simulate_fixed_time(rain_L, et_L, initial_moisture_pct=INITIAL_MOISTURE_PCT):
    """Baseline timer-based irrigation ignoring soil moisture and rainfall."""
    n = len(rain_L)
    moisture_hist = np.zeros(n)
    pump_on_hist = np.zeros(n, dtype=bool)
    water_hist = np.zeros(n)
    drainage_hist = np.zeros(n)

    moisture = float(initial_moisture_pct)

    for i in range(n):
        minute_of_day = (i % STEPS_PER_DAY) * DT_MIN
        pump_on = any(start_m <= minute_of_day < end_m for start_m, end_m in FIXED_WINDOWS_MIN)
        pumped_L = PUMP_FLOW_L_PER_MIN * DT_MIN if pump_on else 0.0

        moisture_hist[i] = moisture
        pump_on_hist[i] = pump_on
        water_hist[i] = pumped_L

        moisture, drain_L = update_soil_water(moisture, pumped_L, rain_L[i], et_L[i])
        drainage_hist[i] = drain_L

    df = pd.DataFrame({
        "step": np.arange(n),
        "day": (np.arange(n) * DT_MIN) / (24.0 * 60.0),
        "rain_L": rain_L,
        "et_L": et_L,
        "moisture_pct": moisture_hist,
        "pump_on": pump_on_hist,
        "water_pumped_L": water_hist,
        "drainage_loss_L": drainage_hist,
    })
    df["cumulative_water_L"] = df["water_pumped_L"].cumsum()
    return df


def simulate_sensor_controlled(
    rain_L,
    et_L,
    initial_moisture_pct=INITIAL_MOISTURE_PCT,
    noise_std=SENSOR_NOISE_STD_PCT,
    manual_stop_mask=None,
    sensor_override=None,
    seed=42,
):
    """Closed-loop sensor-controlled irrigation with hysteresis, max-cycle cutoff & manual stop."""
    n = len(rain_L)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, noise_std, size=n) if noise_std > 0 else np.zeros(n)

    moisture_hist = np.zeros(n)
    measured_hist = np.zeros(n)
    pump_on_hist = np.zeros(n, dtype=bool)
    water_hist = np.zeros(n)
    drainage_hist = np.zeros(n)
    events = []

    moisture = float(initial_moisture_pct)
    pump_on = False
    cycle_steps = 0
    cooldown_steps = 0

    for i in range(n):
        if sensor_override is not None:
            measured = float(np.clip(sensor_override[i], 0.0, 100.0))
        else:
            measured = float(np.clip(moisture + noise[i], 0.0, 100.0))

        event = "HOLD"
        if manual_stop_mask is not None and manual_stop_mask[i]:
            pump_on = False
            cycle_steps = 0
            event = "MANUAL_STOP"
        elif cooldown_steps > 0:
            pump_on = False
            cooldown_steps -= 1
            event = "COOLDOWN"
        else:
            if (not pump_on) and (measured < MOISTURE_ON_PCT):
                pump_on = True
                cycle_steps = 0
                event = "AUTO_ON"
            elif pump_on and (measured >= MOISTURE_OFF_PCT):
                pump_on = False
                cycle_steps = 0
                event = "AUTO_OFF"
            elif pump_on and (cycle_steps >= MAX_CYCLE_STEPS):
                pump_on = False
                cycle_steps = 0
                cooldown_steps = COOLDOWN_STEPS - 1
                event = "MAX_CYCLE_CUTOFF"

        if pump_on:
            pumped_L = PUMP_FLOW_L_PER_MIN * DT_MIN
            cycle_steps += 1
        else:
            pumped_L = 0.0

        moisture_hist[i] = moisture
        measured_hist[i] = measured
        pump_on_hist[i] = pump_on
        water_hist[i] = pumped_L
        events.append(event)

        moisture, drain_L = update_soil_water(moisture, pumped_L, rain_L[i], et_L[i])
        drainage_hist[i] = drain_L

    df = pd.DataFrame({
        "step": np.arange(n),
        "day": (np.arange(n) * DT_MIN) / (24.0 * 60.0),
        "rain_L": rain_L,
        "et_L": et_L,
        "moisture_pct": moisture_hist,
        "sensor_pct": measured_hist,
        "pump_on": pump_on_hist,
        "water_pumped_L": water_hist,
        "drainage_loss_L": drainage_hist,
        "event": events,
    })
    df["cumulative_water_L"] = df["water_pumped_L"].cumsum()
    return df


# ==============================================================================
# 5. METRICS & ACCEPTANCE TESTS
# ==============================================================================
def compute_metrics(df, controller_power_w, days=DAYS):
    """Calculate water, runtime, energy, and stress metrics."""
    pump_on = df["pump_on"].to_numpy()
    starts = int(np.sum((~np.concatenate(([False], pump_on[:-1]))) & pump_on))
    pump_hours = (pump_on.sum() * DT_MIN) / 60.0
    pump_energy_wh = pump_hours * PUMP_POWER_W
    ctrl_energy_wh = days * 24.0 * controller_power_w
    cutoffs = int((df["event"] == "MAX_CYCLE_CUTOFF").sum()) if "event" in df.columns else 0

    return {
        "water_pumped_L": float(df["water_pumped_L"].sum()),
        "drainage_loss_L": float(df["drainage_loss_L"].sum()),
        "pump_runtime_hr": float(pump_hours),
        "pump_starts": starts,
        "pump_energy_wh": float(pump_energy_wh),
        "ctrl_energy_wh": float(ctrl_energy_wh),
        "total_energy_wh": float(pump_energy_wh + ctrl_energy_wh),
        "stress_min": int((df["moisture_pct"] < STRESS_THRESHOLD_PCT).sum() * DT_MIN),
        "safety_cutoffs": cutoffs,
    }


def run_acceptance_tests():
    """Verify testable engineering requirements from the Project Charter."""
    zero_rain = np.zeros(48)
    zero_et = np.zeros(48)

    # Test 1: Auto-ON when soil moisture < 30%
    df_on = simulate_sensor_controlled(zero_rain, zero_et, initial_moisture_pct=25.0, noise_std=0.0)
    t1_pass = bool(df_on.loc[0, "pump_on"] and df_on.loc[0, "event"] == "AUTO_ON")

    # Test 2: Auto-OFF once moisture >= 60%
    t2_pass = bool((df_on["event"] == "AUTO_OFF").any())

    # Test 3: Manual stop overrides low soil moisture (20%)
    stop_mask = np.ones(12, dtype=bool)
    df_stop = simulate_sensor_controlled(
        np.zeros(12), np.zeros(12), initial_moisture_pct=20.0, noise_std=0.0, manual_stop_mask=stop_mask
    )
    t3_pass = bool((df_stop["water_pumped_L"].sum() == 0.0) and (df_stop["event"] == "MANUAL_STOP").all())

    # Test 4: Max cycle cutoff trips after MAX_CYCLE_MIN even with stuck-dry sensor (0%)
    stuck_dry = np.zeros(MAX_CYCLE_STEPS + COOLDOWN_STEPS + 4)
    df_cut = simulate_sensor_controlled(
        np.zeros_like(stuck_dry), np.zeros_like(stuck_dry),
        initial_moisture_pct=20.0, noise_std=0.0, sensor_override=stuck_dry
    )
    first_cutoff_step = df_cut.index[df_cut["event"] == "MAX_CYCLE_CUTOFF"]
    t4_pass = bool(len(first_cutoff_step) > 0 and first_cutoff_step[0] == MAX_CYCLE_STEPS)

    tests = [
        ("Pump turns ON when moisture < 30%", t1_pass),
        ("Pump turns OFF when moisture >= 60%", t2_pass),
        ("Manual stop overrides dry soil (0 L pumped)", t3_pass),
        (f"Max cycle safety cutoff trips at {MAX_CYCLE_MIN} min", t4_pass),
    ]
    return tests


# ==============================================================================
# 6. PLOTTING
# ==============================================================================
def plot_results(df_fixed, df_sensor, m_fixed, m_sensor, show=False):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    days_x = df_fixed["day"]

    # --- Figure 1: Soil Moisture & Cumulative Water ---
    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)

    ax1.plot(days_x, df_fixed["moisture_pct"], label="Fixed-Time Irrigation", color="#d95f02", linewidth=1.6)
    ax1.plot(days_x, df_sensor["moisture_pct"], label="Sensor-Controlled Irrigation", color="#1b9e77", linewidth=1.8)
    ax1.axhline(MOISTURE_ON_PCT, color="#e7298a", linestyle="--", linewidth=1.0, label=f"ON Threshold ({MOISTURE_ON_PCT:.0f}%)")
    ax1.axhline(MOISTURE_OFF_PCT, color="#7570b3", linestyle="--", linewidth=1.0, label=f"OFF Threshold ({MOISTURE_OFF_PCT:.0f}%)")
    ax1.set_ylabel("Soil Moisture (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("14-Day Soil Moisture & Water Usage Comparison (10 m² Bed, Malaysia Tropical Profile)")
    ax1.grid(alpha=0.3)

    # Overlay rainfall gently along the bottom using secondary y-axis
    ax1_r = ax1.twinx()
    max_rain = max(df_fixed["rain_L"].max(), 1.0)
    ax1_r.fill_between(days_x, 0, df_fixed["rain_L"], color="#3182bd", alpha=0.28, step="post", label="Rainfall (L/5 min)")
    ax1_r.set_ylim(0, max_rain * 3.8)
    ax1_r.set_ylabel("Rainfall (L / 5 min)", color="#3182bd")
    ax1_r.tick_params(axis="y", labelcolor="#3182bd")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", ncol=3, fontsize=8.5)

    ax2.plot(days_x, df_fixed["cumulative_water_L"], label="Fixed-Time Cumulative Water", color="#d95f02", linewidth=2.0)
    ax2.plot(days_x, df_sensor["cumulative_water_L"], label="Sensor-Controlled Cumulative Water", color="#1b9e77", linewidth=2.0)
    ax2.set_xlabel("Simulation Day")
    ax2.set_ylabel("Cumulative Water Pumped (L)")
    ax2.set_xlim(0, DAYS)
    ax2.set_xticks(range(0, DAYS + 1, 1))
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper left", fontsize=9)

    fig1.tight_layout()
    fig1_path = os.path.join(OUTPUT_DIR, "moisture_comparison.png")
    fig1.savefig(fig1_path, dpi=180)
    if show:
        plt.show()
    plt.close(fig1)

    # --- Figure 2: Total Water, Drainage Loss & Energy Bar Chart ---
    fig2, (ax_w, ax_e) = plt.subplots(1, 2, figsize=(10.5, 4.6))

    labels = ["Fixed-Time", "Sensor-Controlled"]
    x = np.arange(len(labels))
    width = 0.34

    pumped_vals = [m_fixed["water_pumped_L"], m_sensor["water_pumped_L"]]
    drain_vals = [m_fixed["drainage_loss_L"], m_sensor["drainage_loss_L"]]
    b1 = ax_w.bar(x - width / 2, pumped_vals, width, label="Total Water Pumped (L)", color="#2b8cbe")
    b2 = ax_w.bar(x + width / 2, drain_vals, width, label="Drainage / Runoff Loss (L)", color="#f03b20")
    ax_w.bar_label(b1, fmt="%.0f", padding=3, fontsize=8.5)
    ax_w.bar_label(b2, fmt="%.0f", padding=3, fontsize=8.5)
    ax_w.set_xticks(x)
    ax_w.set_xticklabels(labels)
    ax_w.set_ylabel("Water Volume (L)")
    ax_w.set_title("14-Day Total Water & Waste")
    ax_w.grid(axis="y", alpha=0.3)
    ax_w.legend(fontsize=8.5)

    pump_wh = [m_fixed["pump_energy_wh"], m_sensor["pump_energy_wh"]]
    ctrl_wh = [m_fixed["ctrl_energy_wh"], m_sensor["ctrl_energy_wh"]]
    e1 = ax_e.bar(x, pump_wh, 0.45, label="Pump Energy (Wh)", color="#1b9e77")
    e2 = ax_e.bar(x, ctrl_wh, 0.45, bottom=pump_wh, label="Controller Energy (Wh)", color="#7570b3")
    totals_wh = [pump_wh[i] + ctrl_wh[i] for i in range(2)]
    for idx, total in enumerate(totals_wh):
        ax_e.text(idx, total + max(totals_wh) * 0.02, f"{total:.0f} Wh", ha="center", va="bottom", fontsize=8.5)
    ax_e.set_xticks(x)
    ax_e.set_xticklabels(labels)
    ax_e.set_ylabel("Electrical Energy (Wh)")
    ax_e.set_title("14-Day System Energy Consumption")
    ax_e.set_ylim(0, max(totals_wh) * 1.18)
    ax_e.grid(axis="y", alpha=0.3)
    ax_e.legend(fontsize=8.5)

    fig2.tight_layout()
    fig2_path = os.path.join(OUTPUT_DIR, "water_energy_summary.png")
    fig2.savefig(fig2_path, dpi=180)
    if show:
        plt.show()
    plt.close(fig2)

    return fig1_path, fig2_path


# ==============================================================================
# 7. MAIN ENTRY POINT
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="SKEE1012 Smart Irrigation Simulation")
    parser.add_argument("--show", action="store_true", help="Display plots interactively")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rain_L, et_L = build_weather_profile()

    df_fixed = simulate_fixed_time(rain_L, et_L)
    df_sensor = simulate_sensor_controlled(rain_L, et_L)

    m_fixed = compute_metrics(df_fixed, FIXED_TIMER_POWER_W)
    m_sensor = compute_metrics(df_sensor, SENSOR_CTRL_POWER_W)

    # Save merged time-series CSV
    merged = pd.DataFrame({
        "step": df_fixed["step"],
        "day": df_fixed["day"],
        "rain_L": df_fixed["rain_L"],
        "et_L": df_fixed["et_L"],
        "fixed_moisture_pct": df_fixed["moisture_pct"],
        "fixed_pump_on": df_fixed["pump_on"],
        "fixed_water_L": df_fixed["water_pumped_L"],
        "fixed_cum_water_L": df_fixed["cumulative_water_L"],
        "sensor_moisture_pct": df_sensor["moisture_pct"],
        "sensor_reading_pct": df_sensor["sensor_pct"],
        "sensor_pump_on": df_sensor["pump_on"],
        "sensor_water_L": df_sensor["water_pumped_L"],
        "sensor_cum_water_L": df_sensor["cumulative_water_L"],
        "sensor_event": df_sensor["event"],
    })
    merged.to_csv(os.path.join(OUTPUT_DIR, "timeseries_data.csv"), index=False)

    # Build summary comparison table
    water_saved_pct = (1.0 - m_sensor["water_pumped_L"] / m_fixed["water_pumped_L"]) * 100.0
    energy_saved_pct = (1.0 - m_sensor["total_energy_wh"] / m_fixed["total_energy_wh"]) * 100.0
    pump_energy_saved_pct = (1.0 - m_sensor["pump_energy_wh"] / m_fixed["pump_energy_wh"]) * 100.0

    summary_rows = [
        ("Total Water Pumped (L)", round(m_fixed["water_pumped_L"], 1), round(m_sensor["water_pumped_L"], 1), f"{water_saved_pct:.1f}% saved"),
        ("Drainage / Runoff Loss (L)", round(m_fixed["drainage_loss_L"], 1), round(m_sensor["drainage_loss_L"], 1), f"{m_fixed['drainage_loss_L'] - m_sensor['drainage_loss_L']:.1f} L less"),
        ("Pump Run-Time (hours)", round(m_fixed["pump_runtime_hr"], 2), round(m_sensor["pump_runtime_hr"], 2), f"{m_fixed['pump_runtime_hr'] - m_sensor['pump_runtime_hr']:.2f} h less"),
        ("Pump Start Cycles", m_fixed["pump_starts"], m_sensor["pump_starts"], f"{m_fixed['pump_starts'] - m_sensor['pump_starts']} fewer"),
        ("Pump Energy (Wh)", round(m_fixed["pump_energy_wh"], 1), round(m_sensor["pump_energy_wh"], 1), f"{pump_energy_saved_pct:.1f}% saved"),
        ("Controller Energy (Wh)", round(m_fixed["ctrl_energy_wh"], 1), round(m_sensor["ctrl_energy_wh"], 1), "Timer vs. ESP32"),
        ("Total System Energy (Wh)", round(m_fixed["total_energy_wh"], 1), round(m_sensor["total_energy_wh"], 1), f"{energy_saved_pct:.1f}% saved"),
        ("Low-Moisture Stress (<25%, min)", m_fixed["stress_min"], m_sensor["stress_min"], "Target = 0 min"),
        ("Safety Cutoffs Triggered", m_fixed["safety_cutoffs"], m_sensor["safety_cutoffs"], f"Max {MAX_CYCLE_MIN} min/cycle"),
    ]
    summary_df = pd.DataFrame(summary_rows, columns=["Metric", "Fixed-Time", "Sensor-Controlled", "Comparison"])
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "summary_metrics.csv"), index=False)

    # Solar PV & battery autonomy check (sensor-controlled system)
    avg_daily_wh = m_sensor["total_energy_wh"] / DAYS
    min_panel_w = avg_daily_wh / (PEAK_SUN_HOURS * SOLAR_DERATING)
    usable_batt_wh = BATTERY_NOMINAL_WH * BATTERY_USABLE_DOD
    autonomy_days = usable_batt_wh / avg_daily_wh

    print("\n=== SKEE1012 SMART IRRIGATION SIMULATION (14 DAYS) ===")
    print(f"Total Rainfall Infiltrated: {rain_L.sum() * INFILTRATION_EFF:.1f} L (Gross: {rain_L.sum():.1f} L)")
    print(f"Total Crop ET Demand:       {et_L.sum():.1f} L")
    print()
    print(summary_df.to_string(index=False))

    print("\n=== SOLAR SIZING CHECK (SENSOR-CONTROLLED) ===")
    print(f"Avg Daily Load:          {avg_daily_wh:.1f} Wh/day")
    print(f"Min Solar Panel Rating:  {min_panel_w:.1f} W (at {PEAK_SUN_HOURS} PSH, {SOLAR_DERATING*100:.0f}% derating)")
    print(f"12 V / 7 Ah Autonomy:    {autonomy_days:.1f} cloudy days ({usable_batt_wh:.1f} Wh usable)")

    print("\n=== ACCEPTANCE TESTS (PROJECT CHARTER) ===")
    for name, passed in run_acceptance_tests():
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")

    fig1_path, fig2_path = plot_results(df_fixed, df_sensor, m_fixed, m_sensor, show=args.show)
    print(f"\nSaved CSVs and plots to ./{OUTPUT_DIR}/ ({fig1_path}, {fig2_path})\n")


if __name__ == "__main__":
    main()