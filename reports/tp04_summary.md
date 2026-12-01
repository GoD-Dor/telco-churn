
# TP04 — Testing and Code Quality

## 1. Automated Tests

Four tests were implemented using a small synthetic dataset
of 12 customers.

| Test | Behavior verified |
|---|---|
| Missing required feature | Rejects an incomplete input schema |
| Missing value and unknown category | Handles supported input variations |
| Prediction probabilities | Checks shape, range, finite values and row sums |
| Model persistence | Verifies predictions after saving and reloading |

Result: 4 tests passed.

## 2. Regression Demonstration

A preprocessing regression was introduced by changing
OneHotEncoder(handle_unknown="ignore") to
OneHotEncoder(handle_unknown="error").

The unknown-category test failed with a ValueError.

The original behavior was restored, and all four tests passed.

## 3. Ruff

Initial results:
- 1 import-order issue
- 5 files requiring formatting

Ruff corrected the issues automatically.

Final results:
- Ruff lint: Passed
- Ruff format: Passed
- pytest: 4 passed

## 4. Coverage

Command:

    uv run pytest tests/ --cov=telco_churn --cov-report=term-missing --cov-report=xml:coverage.xml

Result:
- 100% line coverage
- 20 executable statements covered
- 0 statements missed

Coverage applies to the telco_churn package, not the full training scripts.

A useful additional test would check that numeric parsing rejects
malformed nonblank TotalCharges values.

Line coverage alone does not prove correctness or model quality.

## 5. Pre-commit

Tools:
- Ruff 0.17.6
- pre-commit 4.7.0

Configuration: .pre-commit-config.yaml

The first pre-commit run fixed 10 lint issues and reformatted 5 files.

A deliberately introduced formatting issue caused a commit to be blocked.
After reviewing and staging the corrected file, the commit succeeded.

Successful commit: 47d1c5f

## 6. Quality Gates

Behavioral tests verify expected input/output behavior.
Ruff detects static code issues and formatting inconsistencies.
Coverage measures which lines execute during tests.
A Quality Gate evaluates results against predefined quality rules.

Passing tests or a Quality Gate does not guarantee that a machine
learning model is accurate, fair, secure or suitable for deployment.

## 7. Reproducibility

Run tests:

    uv run pytest tests/ -q

Run linting:

    uv run ruff check telco_churn tests

Verify formatting:

    uv run ruff format --check telco_churn tests

Run coverage:

    uv run pytest tests/ --cov=telco_churn --cov-report=term-missing --cov-report=xml:coverage.xml

Install hooks:

    uv run pre-commit install

Run hooks:

    uv run pre-commit run --all-files
