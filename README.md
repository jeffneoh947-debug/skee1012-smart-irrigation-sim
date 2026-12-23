# SKEE1012 Smart Irrigation Simulation

Python simulation comparing a **Fixed-Time Timer Irrigation** baseline against a **Solar-Powered, Sensor-Controlled Irrigation** system over 14 days for a single-zone 10 m² vegetable bed (SDGs 2, 6, and 12).

## Team Members
| Name | Role |
| :--- | :--- |
| Jeff Neoh Yu Kang | Project Lead, Solar Sizing & Financial Analysis |
| Tan Yen Yin | Simulation & Comparison Lead |
| Izzat Farihin Bin Kamarul Ariffin | Sensor & IoT Architecture Lead |
| Muhammad Faris Nabil Bin Mohd Ridzuan | Sustainability, Ethics & Future AI Scenarios Lead |
| Au Chen Le | Controller Logic, Risk Register & QA Lead |

## Control Rules & Safety Logic
- **Pump ON:** Soil moisture reading `< 30%`
- **Pump OFF:** Soil moisture reading `>= 60%` (hysteresis band prevents relay chattering)
- **Max Cycle Safety Cutoff:** Stops pump after `60 min` continuous pumping and enforces a `30 min` cooldown
- **Manual Stop Override:** Immediately halts the pump regardless of soil moisture

## Stated Test Conditions
- Plot size: `10 m²` (`200 L` effective root-zone storage; `1% = 2 L`)
- Duration: `14 days` at `5-minute` resolution (`4,032` timesteps)
- Rain events: Day 3 (`10 mm`), Day 7 (`14 mm`), Day 11 (`8 mm`), infiltration efficiency `80%`
- Pump: `12 V, 3 A (36 W)` at `2.0 L/min` (`85%` drip efficiency)
- Fixed-time schedule: `07:00–07:20` and `17:00–17:20` daily (`40 min/day`)

## How to Run
```bash
pip install -r requirements.txt
python simulation.py
