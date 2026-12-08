import type {
  MspManifest,
  MspPatientSummary,
  MspTrajectory,
} from "@/types/msp"

const BASE = "/msp-v02"

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(BASE + path, { cache: "no-store" })
  if (!response.ok) {
    throw new Error(`MSP data ${response.status}: ${path}`)
  }
  return response.json() as Promise<T>
}

export function fetchManifest() {
  return getJson<MspManifest>("/manifest.json")
}

export function fetchPatient(patientId: string) {
  return getJson<MspTrajectory>(`/${encodeURIComponent(patientId)}.json`)
}

export function toSummary(traj: MspTrajectory): MspPatientSummary {
  const treatments = traj.visits.reduce(
    (n, visit) => n + (visit.treatments?.length ?? 0),
    0,
  )
  const spanDays =
    traj.visits.length === 0
      ? 0
      : Math.max(
          ...traj.visits.map((visit) => visit.observation.days_from_index),
        )

  return {
    patient_id: traj.patient.patient_id,
    sex: traj.patient.sex,
    age_at_index: traj.patient.age_at_index,
    bclc_stage: traj.patient.bclc_stage,
    child_pugh: traj.patient.child_pugh,
    etiology: traj.patient.etiology,
    visits: traj.visits.length,
    treatments,
    span_days: spanDays,
    progression: traj.outcomes.some(
      (outcome) => outcome.event === "progression" && outcome.occurred,
    ),
  }
}

export async function fetchPatientSummaries(): Promise<MspPatientSummary[]> {
  const manifest = await fetchManifest()
  const trajectories = await Promise.all(
    manifest.patient_ids.map((id) => fetchPatient(id)),
  )
  return trajectories.map(toSummary)
}
