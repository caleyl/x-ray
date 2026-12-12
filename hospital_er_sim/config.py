from dataclasses import dataclass

SIMULATION_DURATION_MINS = 24 * 60  # 24-hour hospital day (1,440 minutes)
NUM_DAYS = 30                       # Simulate 30 days for stable averages


@dataclass
class HospitalCapacity:
    triage_rooms: int = 1    # 1 triage room staffed by 3 nurses as one station
    xray_machines: int = 2   # 2 X-ray machines
    er_doctors: int = 3      # 3 ER doctors


# Urgency Tier rules: (label, max_safe_wait_mins_before_critical_event)
TIER_CONFIG = {
    1: ("Life-Threatening", 10.0),            # Immediate attention required (<= 10 mins)
    2: ("Compromising Body Part", 60.0),      # Urgent attention required (<= 60 mins)
    3: ("Compromising Functionality", 180.0),
    4: ("Routine / Other", 480.0),
}

# Patient arrival severity mix (sums to 1.00)
TIER_PROBABILITIES = {
    1: 0.05,  # 5% life-threatening (~11-12 patients/day)
    2: 0.15,  # 15% compromising body part
    3: 0.25,  # 25% compromising functionality
    4: 0.55,  # 55% routine / other
}

# Average respiratory/X-ray ER patients arriving per hour (index 0 = 00:00–00:59)
# Sums to 225 patients/day; 09:00–11:00 and 19:00–21:00 exceed the 16/hr triage capacity
HOURLY_ARRIVAL_RATES = [
    4, 3, 3, 2, 3, 4,        # 00:00 - 05:59 (quiet overnight)
    6, 9, 12, 16, 17, 14,    # 06:00 - 11:59 (morning rush peak 09:00 - 11:00)
    11, 10, 9, 9, 10, 11,    # 12:00 - 17:59 (steady afternoon)
    13, 16, 17, 13, 8, 5,    # 18:00 - 23:59 (evening rush peak 19:00 - 21:00)
]

# Service durations in minutes: (min_mins, max_mins)
# Off-peak manual intake (3.75m triage + 3.75m X-ray = 7.5m) beats the 10m Tier 1 limit;
# rush-hour queues push manual waits to 20–30m.
SERVICE_TIMES = {
    "manual_triage": (3.0, 4.5),       # 3 nurses in 1 triage room (16 patients/hr capacity)
    "ai_triage_check": (3.5, 5.0),     # Nurse verification for non-Red-Alert AI cases
    "xray_scan": (3.0, 4.5),           # Identical X-ray scan duration in both workflows
    "ai_inference": (0.1, 0.2),        # ML model classifies X-ray in seconds
    "doctor_consult": (12.0, 17.0),    # ER doctor diagnosis & stabilization
}

# Accuracy sweep: 50%, 55%, 60%, ..., 100%
ACCURACY_LEVELS = [round(0.50 + 0.05 * i, 2) for i in range(11)]