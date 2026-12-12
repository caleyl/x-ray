from typing import Dict, List
import simpy
from config import HospitalCapacity
from models import AITriageModel, Patient, UrgencyTier


class BaseHospitalER:
    """Abstract base class managing shared SimPy resources and utilization logs."""

    def __init__(self, capacity: HospitalCapacity):
        self.env = simpy.Environment()
        self.capacity = capacity
        self.busy_time: Dict[str, float] = {
            "triage_room": 0.0,
            "xray": 0.0,
            "doctors": 0.0,
        }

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
        self.env.run()
        return self.env.now


class ManualHospitalER(BaseHospitalER):
    """
    Baseline ER:
    1. Single Triage Room (FIFO — bottleneck at rush hours)
    2. Priority X-Ray (2 machines)
    3. Priority ER Doctors (3 doctors)
    """

    def __init__(self, capacity: HospitalCapacity):
        super().__init__(capacity)
        self.triage_room = simpy.Resource(self.env, capacity=capacity.triage_rooms)
        self.xray = simpy.PriorityResource(self.env, capacity=capacity.xray_machines)
        self.doctors = simpy.PriorityResource(self.env, capacity=capacity.er_doctors)

    def patient_journey(self, patient: Patient):
        # 1. Manual Triage Room (FIFO)
        with self.triage_room.request() as req:
            yield req
            patient.triage_start = self.env.now
            yield self.env.timeout(patient.manual_triage_duration)
            self.busy_time["triage_room"] += patient.manual_triage_duration
            patient.assigned_tier = patient.true_tier

        priority = int(patient.assigned_tier)

        # 2. X-Ray Station
        with self.xray.request(priority=priority) as req:
            yield req
            patient.xray_start = self.env.now
            yield self.env.timeout(patient.xray_duration)
            self.busy_time["xray"] += patient.xray_duration

        # 3. ER Doctor Consult
        with self.doctors.request(priority=priority) as req:
            yield req
            patient.doctor_start = self.env.now
            yield self.env.timeout(patient.doctor_duration)
            self.busy_time["doctors"] += patient.doctor_duration

        patient.discharge_time = self.env.now


class AIHospitalER(BaseHospitalER):
    """
    AI-Assisted ER:
    1. Intake X-Ray + AI Classification
    2. Red-Alert Bypass: AI-flagged Tier 1 patients skip Triage Room straight to Doctor;
       Tier 2-4 patients go through Priority Triage Room confirmation.
    3. Priority ER Doctors (3 doctors)
    """

    def __init__(self, capacity: HospitalCapacity, accuracy: float = 0.85, seed: int = 7):
        super().__init__(capacity)
        self.ai_model = AITriageModel(accuracy=accuracy, seed=seed)
        self.xray = simpy.Resource(self.env, capacity=capacity.xray_machines)
        self.triage_room = simpy.PriorityResource(self.env, capacity=capacity.triage_rooms)
        self.doctors = simpy.PriorityResource(self.env, capacity=capacity.er_doctors)

    def patient_journey(self, patient: Patient):
        # 1. Intake X-Ray + AI Classification
        with self.xray.request() as req:
            yield req
            patient.xray_start = self.env.now
            yield self.env.timeout(patient.xray_duration)
            self.busy_time["xray"] += patient.xray_duration
            patient.assigned_tier = self.ai_model.predict_tier(patient)

        priority = int(patient.assigned_tier)

        # 2. Red-Alert Bypass for AI-flagged Tier 1; Priority Triage Room for Tier 2-4
        if patient.assigned_tier != UrgencyTier.LIFE_THREATENING:
            with self.triage_room.request(priority=priority) as req:
                yield req
                patient.triage_start = self.env.now
                yield self.env.timeout(patient.ai_triage_duration)
                self.busy_time["triage_room"] += patient.ai_triage_duration

        # 3. Priority ER Doctor Consult
        with self.doctors.request(priority=priority) as req:
            yield req
            patient.doctor_start = self.env.now
            yield self.env.timeout(patient.doctor_duration)
            self.busy_time["doctors"] += patient.doctor_duration

        patient.discharge_time = self.env.now