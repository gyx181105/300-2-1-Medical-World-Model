import type {
  SemanticEvidence,
  SemanticFact,
  SemanticPatient,
  SemanticPatientProfile,
} from "./world-model-types";

function evidence(id: string, excerpt: string): SemanticEvidence {
  return {
    id,
    source_type: "lab",
    source_system: "HIS",
    document_name: "门诊检验报告",
    excerpt,
    locator: "结果区",
    recorded_at: "2026-02-18T09:30:00+08:00",
  };
}

function labFact(
  id: string,
  code: string,
  name: string,
  value: string,
  unit: string,
  status: string,
  excerpt: string,
): SemanticFact {
  return {
    id,
    event_id: null,
    concept_code: code,
    concept_name: name,
    category: "laboratory",
    value,
    unit,
    status,
    observed_at: "2026-02-18T09:30:00+08:00",
    confidence: 0.94,
    attributes: null,
    evidences: [evidence(`${id}-e1`, excerpt)],
  };
}

const patients: SemanticPatient[] = [
  {
    id: "p-dm-001",
    patient_no: "DM-2026-001",
    name: "张某某",
    gender: "男",
    birth_date: "1968-04-12",
    department: "内分泌科",
    primary_diagnosis: "2型糖尿病伴慢性肾脏病",
    risk_level: "high",
    status: "active",
    completeness: 88,
    last_visit_at: "2026-02-18T10:00:00+08:00",
    fact_count: 12,
    abnormal_fact_count: 4,
  },
  {
    id: "p-dm-002",
    patient_no: "DM-2026-014",
    name: "李某某",
    gender: "女",
    birth_date: "1975-09-03",
    department: "内分泌科",
    primary_diagnosis: "2型糖尿病，血糖控制欠佳",
    risk_level: "medium",
    status: "active",
    completeness: 82,
    last_visit_at: "2026-02-12T15:20:00+08:00",
    fact_count: 10,
    abnormal_fact_count: 2,
  },
  {
    id: "p-dm-003",
    patient_no: "DM-2026-027",
    name: "王某某",
    gender: "男",
    birth_date: "1982-01-21",
    department: "全科医学",
    primary_diagnosis: "2型糖尿病，稳定随访",
    risk_level: "low",
    status: "active",
    completeness: 91,
    last_visit_at: "2026-02-05T11:10:00+08:00",
    fact_count: 9,
    abnormal_fact_count: 0,
  },
];

const profiles: Record<string, SemanticPatientProfile> = {
  "p-dm-001": {
    patient: patients[0],
    summary: {
      fact_count: 12,
      abnormal_count: 4,
      active_medication_count: 3,
      evidence_count: 5,
      category_counts: { laboratory: 6, medication: 3, diagnosis: 3 },
    },
    events: [],
    facts: [
      labFact("f1", "LAB_HBA1C", "糖化血红蛋白", "8.4", "%", "abnormal", "HbA1c 8.4%"),
      labFact("f2", "LAB_EGFR", "估算肾小球滤过率", "54", "mL/min/1.73m²", "abnormal", "eGFR 54"),
      labFact("f3", "LAB_UACR", "尿白蛋白肌酐比", "48", "mg/g", "abnormal", "UACR 48"),
      labFact("f4", "MED_METFORMIN", "二甲双胍", "1000", "mg/d", "active", "二甲双胍 1000mg/d"),
    ],
  },
  "p-dm-002": {
    patient: patients[1],
    summary: {
      fact_count: 10,
      abnormal_count: 2,
      active_medication_count: 2,
      evidence_count: 4,
      category_counts: { laboratory: 5, medication: 2, diagnosis: 3 },
    },
    events: [],
    facts: [
      labFact("f5", "LAB_HBA1C", "糖化血红蛋白", "7.6", "%", "abnormal", "HbA1c 7.6%"),
      labFact("f6", "LAB_EGFR", "估算肾小球滤过率", "78", "mL/min/1.73m²", "normal", "eGFR 78"),
      labFact("f7", "LAB_UACR", "尿白蛋白肌酐比", "22", "mg/g", "normal", "UACR 22"),
    ],
  },
  "p-dm-003": {
    patient: patients[2],
    summary: {
      fact_count: 9,
      abnormal_count: 0,
      active_medication_count: 1,
      evidence_count: 3,
      category_counts: { laboratory: 4, medication: 1, diagnosis: 4 },
    },
    events: [],
    facts: [
      labFact("f8", "LAB_HBA1C", "糖化血红蛋白", "6.8", "%", "normal", "HbA1c 6.8%"),
      labFact("f9", "LAB_EGFR", "估算肾小球滤过率", "92", "mL/min/1.73m²", "normal", "eGFR 92"),
      labFact("f10", "LAB_UACR", "尿白蛋白肌酐比", "12", "mg/g", "normal", "UACR 12"),
    ],
  },
};

export function listMockSemanticPatients(): SemanticPatient[] {
  return patients;
}

export function getMockSemanticPatientProfile(id: string): SemanticPatientProfile {
  const profile = profiles[id];
  if (!profile) {
    throw new Error(`未找到演示患者：${id}`);
  }
  return profile;
}
