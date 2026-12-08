"""Dataset eligibility rules for benchmark runs."""

EXCLUDED_DATASETS = {
    "03_medical_records": (
        "source provenance, de-identification status, and processing authorization "
        "are not documented"
    ),
}
