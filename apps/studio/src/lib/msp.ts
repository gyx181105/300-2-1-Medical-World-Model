import type {
  MspManifest,
  MspPatientSummary,
  MspTrajectory,
} from "@/types/msp"

declare const __MSP_DATASET__: string

const DATASET =
  typeof __MSP_DATASET__ !== "undefined" ? __MSP_DATASET__ : "msp-v-10000"
const BASE = `/${DATASET}`

/** Cap list hydration so Studio stays usable on large cohorts. */
const SUMMARY_LIMIT = 300

export function mspDatasetLabel() {
  return DATASET.toUpperCase()
}

export function mspDatasetPath() {
  return `artifacts/raw/${DATASET}`
}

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

export type PatientSummaryResult = {
  patients: MspPatientSummary[]
  total: number
  loaded: number
  capped: boolean
}

export async function fetchPatientSummaries(): Promise<PatientSummaryResult> {
  const manifest = await fetchManifest()
  const ids = manifest.patient_ids
  const selected = ids.slice(0, SUMMARY_LIMIT)
  const trajectories = await Promise.all(selected.map((id) => fetchPatient(id)))
  return {
    patients: trajectories.map(toSummary),
    total: ids.length,
    loaded: selected.length,
    capped: selected.length < ids.length,
  }
}
