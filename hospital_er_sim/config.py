from dataclasses import dataclass

SIMULATION_DURATION_MINS = 24 * 60  # 24-hour hospital day (1,440 minutes)


@dataclass
class HospitalCapacity:
    triage_nurses: int = 2
    xray_machines: int = 2
    er_doctors: int = 3


# Urgency Tier rules: (label, max_safe_wait_mins_before_critical_event)
TIER_CONFIG = {
    1: ("Life-Threatening", 25.0),
    2: ("Compromising Body Part", 75.0),
    3: ("Compromising Functionality", 180.0),
    4: ("Routine / Other", 480.0),
}

# Realistic ER arrival mix across the 4 illness severity tiers
TIER_PROBABILITIES = {
    1: 0.10,  # 10% critical
    2: 0.20,  # 20% severe
    3: 0.35,  # 35% moderate
    4: 0.35,  # 35% routine
}

# Average patients arriving per hour (24 entries, index 0 = 00:00–01:00)
# Notice morning (10:00–14:00) and evening (18:00–22:00) rush-hour spikes
HOURLY_ARRIVAL_RATES = [
    3, 2, 2, 2, 3, 4,       # 00:00 - 05:59 (quiet overnight)
    6, 8, 10, 12, 16, 18,   # 06:00 - 11:59 (morning surge)
    17, 15, 12, 11, 12, 14, # 12:00 - 17:59 (afternoon)
    18, 19, 16, 12, 8, 5,   # 18:00 - 23:59 (evening rush)
]

# Service durations in minutes: (min_mins, max_mins)
SERVICE_TIMES = {
    "manual_triage": (8.0, 15.0),     # Nurse interviews & checks vitals manually
    "ai_triage_check": (2.0, 4.0),    # Nurse only confirms AI-flagged results
    "xray_scan": (7.0, 12.0),         # Taking the chest X-ray
    "ai_inference": (0.2, 0.5),       # ML model classifies X-ray in seconds
    "doctor_consult": (15.0, 25.0),   # ER doctor diagnosis & stabilization
}

# Simulated performance of your group's ML models per true urgency tier.
# Format: true_tier -> {predicted_tier: probability}
# Reflects realistic imperfect ML (some false negatives and false positives)
AI_MODEL_CONFUSION_MATRIX = {
    1: {1: 0.82, 2: 0.13, 3: 0.05, 4: 0.00},  # 82% recall on life-threatening cases
    2: {1: 0.10, 2: 0.75, 3: 0.12, 4: 0.03},
    3: {1: 0.03, 2: 0.12, 3: 0.72, 4: 0.13},
    4: {1: 0.02, 2: 0.06, 3: 0.15, 4: 0.77},  # ~8% false-positive over-triage to Tier 1/2
}