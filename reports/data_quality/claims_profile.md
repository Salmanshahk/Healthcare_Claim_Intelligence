# Healthcare Claims Data Profiling Report

- **Dataset:** `data/synthetic/claims_synthetic.csv`
- **Total rows:** 500
- **Total columns:** 18
- **Duplicate rows:** 0
- **Duplicate claim IDs:** 0
- **Missing required columns:** []

## Missing values

| column               |   missing_count |   missing_percentage |
|:---------------------|----------------:|---------------------:|
| claim_id             |               0 |                    0 |
| patient_id           |               0 |                    0 |
| service_date         |               0 |                    0 |
| provider_id          |               0 |                    0 |
| payer                |               0 |                    0 |
| procedure_code       |               0 |                    0 |
| diagnosis_code       |               0 |                    0 |
| billed_amount        |               0 |                    0 |
| allowed_amount       |               0 |                    0 |
| paid_amount          |               0 |                    0 |
| claim_status         |               0 |                    0 |
| denial_label         |               0 |                    0 |
| label_source         |               0 |                    0 |
| data_source          |               0 |                    0 |
| prior_auth_required  |               0 |                    0 |
| prior_auth_present   |               0 |                    0 |
| coding_mismatch_flag |               0 |                    0 |
| duplicate_flag       |               0 |                    0 |

## Numeric summary

|       |   procedure_code |   billed_amount |   allowed_amount |   paid_amount |   denial_label |   prior_auth_required |   prior_auth_present |   coding_mismatch_flag |   duplicate_flag |
|:------|-----------------:|----------------:|-----------------:|--------------:|---------------:|----------------------:|---------------------:|-----------------------:|-----------------:|
| count |            500   |          500    |           500    |        500    |         500    |                500    |               500    |                 500    |           500    |
| mean  |          88569.4 |          658.73 |           473.83 |        209.83 |           0.22 |                  0.3  |                 0.92 |                   0.13 |             0.03 |
| std   |          11197.9 |          603.94 |           435.02 |        322.27 |           0.41 |                  0.46 |                 0.28 |                   0.33 |             0.17 |
| min   |          71046   |           45.99 |            35.27 |          0    |           0    |                  0    |                 0    |                   0    |             0    |
| 25%   |          80053   |          271.28 |           202.41 |         14.57 |           0    |                  0    |                 1    |                   0    |             0    |
| 50%   |          93000   |          486.64 |           348.36 |        102.92 |           0    |                  0    |                 1    |                   0    |             0    |
| 75%   |          99213   |          802.96 |           584.38 |        254.06 |           0    |                  1    |                 1    |                   0    |             0    |
| max   |          99214   |         5034.42 |          3614.77 |       2935.68 |           1    |                  1    |                 1    |                   1    |             1    |

## Date summary

```json
{
  "valid_dates": 500,
  "invalid_dates": 0,
  "earliest_service_date": "2025-01-02",
  "latest_service_date": "2025-12-31"
}
```

## Denial label summary

```json
{
  "distribution": {
    "0": 391,
    "1": 109
  },
  "provenance": {
    "synthetic_rule": 500
  }
}
```

## Data quality observations

- All required columns are present.
- No missing values were detected.
- No duplicate claim IDs were detected.

> This report describes the supplied data. It does not establish clinical validity or real-world payer denial performance.