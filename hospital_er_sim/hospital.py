import random
from typing import Dict, List
import simpy
from config import HospitalCapacity, SERVICE_TIMES
from models import AITriageModel, Patient, UrgencyTier


class BaseHospitalER:
    """Abstract base class managing shared SimPy resources and utilization logs."""

    def __init__(self, capacity: HospitalCapacity, seed: int = 7):
        self.env = simpy.Environment()
        self.capacity = capacity
        self.rng = random.Random(seed)

        # Track total busy minutes per staff/equipment pool
        self.busy_time: Dict[str, float] = {
            "nurses": 0.0,
            "xray": 0.0,
            "doctors": 0.0,
        }

    def _service_duration(self, step_name: str) -> float:
        low, high = SERVICE_TIMES[step_name]
        return self.rng.uniform(low, high)

    def patient_journey(self, patient: Patient):
        raise NotImplementedError("Subclasses must implement patient_journey.")

    def _spawn_arrivals(self, patients: List[Patient]):
        for patient in patients:
            wait_until_arrival = patient.arrival_time - self.env.now
            if wait_until_arrival > 0:
                yield self.env.timeout(wait_until_arrival)
            self.env.process(self.patient_journey(patient))

    def run(self, patients: List[Patient]) -> float:
        self.env.process(self._spawn_arrivals(patients))
        self.env.run()  # Runs until every arrived patient is treated
        return self.env.now


class ManualHospitalER(BaseHospitalER):
    """
    Baseline ER:
    1. FIFO Triage Nurse (bottleneck during rush hour; urgency unknown beforehand)
    2. Priority X-Ray Scan
    3. Priority ER Doctor Consult
    """

    def __init__(self, capacity: HospitalCapacity, seed: int = 7):
        super().__init__(capacity, seed)
        self.nurses = simpy.Resource(self.env, capacity=capacity.triage_nurses)
        self.xray = simpy.PriorityResource(self.env, capacity=capacity.xray_machines)
        self.doctors = simpy.PriorityResource(self.env, capacity=capacity.er_doctors)

    def patient_journey(self, patient: Patient):
        # 1. Manual Triage (strictly FIFO because nobody has assessed the patient yet)
        with self.nurses.request() as req:
            yield req
            patient.triage_start = self.env.now
            duration = self._service_duration("manual_triage")
            yield self.env.timeout(duration)
            self.busy_time["nurses"] += duration
            # Nurse identifies true urgency after manual assessment
            patient.assigned_tier = patient.true_tier

        priority = int(patient.assigned_tier)

        # 2. X-Ray Station
        with self.xray.request(priority=priority) as req:
            yield req
            patient.xray_start = self.env.now
            duration = self._service_duration("xray_scan")
            yield self.env.timeout(duration)
            self.busy_time["xray"] += duration

        # 3. ER Doctor Consult
        with self.doctors.request(priority=priority) as req:
            yield req
            patient.doctor_start = self.env.now
            duration = self._service_duration("doctor_consult")
            yield self.env.timeout(duration)
            self.busy_time["doctors"] += duration

        patient.discharge_time = self.env.now


class AIHospitalER(BaseHospitalER):
    """
    AI-Assisted ER:
    1. Immediate X-Ray + AI Model Inference (assigns priority tier in seconds)
    2. Fast-track Priority Nurse Confirmation (slashing triage bottlenecks)
    3. Priority ER Doctor Consult
    """

    def __init__(self, capacity: HospitalCapacity, seed: int = 7):
        super().__init__(capacity, seed)
        self.ai_model = AITriageModel(seed=seed + 100)
        self.xray = simpy.Resource(self.env, capacity=capacity.xray_machines)
        self.nurses = simpy.PriorityResource(self.env, capacity=capacity.triage_nurses)
        self.doctors = simpy.PriorityResource(self.env, capacity=capacity.er_doctors)

    def patient_journey(self, patient: Patient):
        # 1. Immediate Intake X-Ray + AI Classification
        with self.xray.request() as req:
            yield req
            patient.xray_start = self.env.now
            scan_time = self._service_duration("xray_scan")
            ai_time = self._service_duration("ai_inference")
            yield self.env.timeout(scan_time + ai_time)
            self.busy_time["xray"] += scan_time
            patient.assigned_tier = self.ai_model.predict_tier(patient)

        priority = int(patient.assigned_tier)

        # 2. Rapid Priority Nurse Verification
        with self.nurses.request(priority=priority) as req:
            yield req
            patient.triage_start = self.env.now
            duration = self._service_duration("ai_triage_check")
            yield self.env.timeout(duration)
            self.busy_time["nurses"] += duration

        # 3. Priority ER Doctor Consult
        with self.doctors.request(priority=priority) as req:
            yield req
            patient.doctor_start = self.env.now
            duration = self._service_duration("doctor_consult")
            yield self.env.timeout(duration)
            self.busy_time["doctors"] += duration

        patient.discharge_time = self.env.now