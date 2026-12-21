# Phase 1 canonical data dictionary

| Field | Type | Required | Meaning |
|---|---|---:|---|
| claim_id | string | yes | Claim identifier; synthetic IDs use SYN- prefix |
| patient_id | string | yes | Pseudonymous beneficiary identifier |
| service_date | date | yes | Date of service |
| provider_id | string | yes | Provider identifier |
| payer | string | yes | Payer/plan label |
| procedure_code | string | no | Procedure code (code system must be documented by source) |
| diagnosis_code | string | no | Diagnosis code (code system must be documented by source) |
| billed_amount | float >= 0 | yes | Amount billed |
| allowed_amount | float >= 0 | no | Allowed amount if present |
| paid_amount | float >= 0 | no | Paid amount if present |
| claim_status | string | no | Normalized lower-case status |
| denial_label | 0/1/null | no | Target only when source supports it; null otherwise |
| label_source | enum | no | Provenance for the target |
| data_source | string | no | Dataset/source identifier |

Do not assume that missing paid amount means denied. Do not infer denial solely from a zero payment unless a dataset's codebook explicitly defines that interpretation.
