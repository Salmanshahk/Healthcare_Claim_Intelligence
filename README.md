# Healthcare Claims Intelligence & Agentic AI Platform

**Phase 1: reproducible project foundation and data engineering.** This is a portfolio/engineering prototype, not a clinical product or an automated payer decision system.

## Selected stack

- Python 3.12, Pandas, Pydantic v2
- FastAPI service skeleton
- OpenAI API configuration (not called in Phase 1)
- FAISS selected for the later local vector index (indexing starts in Phase 3)
- PDF/TXT/Markdown extraction with `pypdf`
- pytest tests

## 1. Setup on WSL Ubuntu 24.04

From your project drive, for example:

```bash
cd "/mnt/e/Projects"
mkdir -p healthcare-claims-intelligence
# Extract/copy this project folder here, then:
cd healthcare-claims-intelligence
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -e '.[dev]'
cp .env.example .env
```

If `python3.12` is not installed, check `python3 --version`; use a Python version >=3.11.

## 2. Run the Phase 1 workflow

```bash
# Generate 500 fully synthetic example claims (fixed seed for reproducibility)
python -m hci.cli generate-synthetic --rows 500 --seed 42

# Validate the generated CSV against the canonical schema
python -m hci.cli ingest-claims data/synthetic/claims_synthetic.csv

# Extract a policy PDF or text file (put it in data/raw first)
python -m hci.cli ingest-document data/raw/sample_policy.pdf

# Start API
uvicorn hci.api.main:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/health`, `/ready`, or `/docs`.

## 3. Test

```bash
pytest -q
```

Expected: 5 tests pass. The ingestion test deliberately corrupts one amount and verifies that the invalid row is rejected rather than silently accepted.

## 4. Canonical claims CSV contract

Required columns: `claim_id`, `patient_id`, `service_date` (YYYY-MM-DD), `provider_id`, `payer`, `billed_amount`.

Optional columns include `procedure_code`, `diagnosis_code`, `allowed_amount`, `paid_amount`, `claim_status`, `denial_label`, `label_source`, and `data_source`. Additional columns are retained by Pandas in the input but the normalized schema is deliberately conservative.

**Label governance:** `denial_label` may be null. `label_source` is one of `unlabelled`, `synthetic_rule`, `public_observed`, or `human_review`. The built-in generator creates rule-derived synthetic labels only. Do not train a model on a synthetic label and describe the resulting metric as real payer denial performance.

## 5. Public data references (hybrid approach)

1. **CMS Synthetic Medicare Claims PUFs** — realistic-but-not-real Medicare enrollment and fee-for-service claim files; use to learn claims structure and build parsers. CMS warns these data have limited inferential value. Start here: https://data.cms.gov/collection/synthetic-medicare-enrollment-fee-for-service-claims-and-prescription-drug-event
2. **CMS DE-SynPUF (2008–2010)** — synthetic 5% Medicare sample with inpatient, outpatient, carrier, PDE and beneficiary files: https://www.cms.gov/data-research/statistics-trends-and-reports/medicare-claims-synthetic-public-use-files/cms-2008-2010-data-entrepreneurs-synthetic-public-use-file-de-synpuf
3. **CMS DPC sample FHIR data** — sample Patient, Coverage and ExplanationOfBenefit resources useful for a FHIR ingestion extension: https://dpc.cms.gov/dpc-data
4. **Synthea** — open-source synthetic patient/EHR generator; useful for synthetic clinical context, not a source of real claims adjudication outcomes: https://github.com/synthetichealth/synthea

The project-generated CSV is the immediately runnable synthetic component. CMS public files can be downloaded separately and mapped into the canonical schema in a later adapter. Preserve original source filenames and codebooks when doing so. Public availability does not imply that a dataset contains a trustworthy denial outcome label.

## 6. Security and responsible use

- Use only synthetic/de-identified data in this portfolio environment. Do not upload patient-identifiable information or PHI to an LLM API.
- Keep `.env` out of Git. Never hard-code API keys.
- The API does not yet expose claim-level endpoints or make coverage decisions.
- Any future recommendation must be explainable and routed to a qualified human reviewer; never automatically deny or approve care/payment.

## 7. Phase 1 acceptance checklist

- [ ] Virtual environment created and dependencies installed
- [ ] Synthetic claims generated reproducibly
- [ ] CSV validation and normalized output completed
- [ ] One PDF/TXT/MD document extracted
- [ ] API health and readiness endpoints respond
- [ ] `pytest -q` passes

## 8. Next phase

Phase 2 will add a data dictionary, source-specific CMS adapters, exploratory data analysis, leakage-safe feature engineering, train/validation/test splitting, and baseline models. Denial prediction will only be evaluated on a dataset with a defensible observed or explicitly synthetic target.
