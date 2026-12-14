from dataclasses import dataclass

SIMULATION_DURATION_MINS = 24 * 60  # 24-hour hospital day (1,440 minutes)
NUM_DAYS = 30                       # 30-day simulation per scenario
MONITOR_INTERVAL_MINS = 5.0         # Real-time resource sampling every 5 minutes


@dataclass
class HospitalCapacity:
    triage_nurses: int = 3   # 3 triage nurses handling intake & manual X-ray review
    xray_machines: int = 2   # 2 X-ray machines
    er_doctors: int = 2      # 2 ER doctors treating prioritized patients


# Urgency Tier rules: (label, max_safe_wait_mins_before_critical_event)
TIER_CONFIG = {
    1: ("Life-Threatening", 10.0),            # Immediate attention required (<= 10 mins)
    2: ("Compromising Body Part", 60.0),      # Urgent attention required (<= 60 mins)
    3: ("Compromising Functionality", 180.0),
    4: ("Routine / Other", 480.0),
}

# Patient arrival severity mix (sums to 1.00)
TIER_PROBABILITIES = {
    1: 0.03,  # 3% life-threatening (~17 patients/day)
    2: 0.10,  # 10% compromising body part
    3: 0.25,  # 25% compromising functionality
    4: 0.62,  # 62% routine / other
}

# 65% of Tier 1 patients show obvious distress at intake (fast-tracked by any nurse);
# 35% look stable at intake and depend on X-ray diagnosis to detect urgency.
OBVIOUS_TIER1_CLINICAL_RATE = 0.65

# Average respiratory/X-ray ER patients arriving per hour (index 0 = 00:00–00:59)
# Sums to 572 patients/day with rush-hour peaks at 09:00–11:00 and 19:00–21:00
HOURLY_ARRIVAL_RATES = [
    10, 8, 7, 7, 8, 10,         # 00:00 - 05:59 (quiet overnight)
    15, 22, 30, 42, 44, 34,     # 06:00 - 11:59 (morning rush peak 09:00 - 11:00)
    26, 24, 22, 22, 24, 27,     # 12:00 - 17:59 (steady afternoon)
    32, 42, 44, 35, 22, 15,     # 18:00 - 23:59 (evening rush peak 19:00 - 21:00)
]

# Service durations in minutes: (min_mins, max_mins)
SERVICE_TIMES = {
    "nurse_intake": (1.0, 2.0),         # Initial nurse intake check
    "xray_scan": (1.5, 2.5),            # Chest X-ray acquisition
    "manual_tier_review": (1.5, 3.0),   # Manual X-ray evaluation & tier assignment (no AI)
    "ai_tier_inference": (0.05, 0.05),  # AI X-ray evaluation & tier assignment (3 seconds)
    "doctor_consult": (2.0, 5.0),       # Doctor-patient consultation (2 to 5 minutes)
}

# Manual Baseline (no AI) diagnostic accuracy on X-ray review
MANUAL_BASELINE_ACCURACY = 0.85

# AI Accuracy sweep: 50%, 55%, 60%, ..., 100%
ACCURACY_LEVELS = [round(0.50 + 0.05 * i, 2) for i in range(11)]