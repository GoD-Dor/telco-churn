# TP05 — GitHub Actions and DevSecOps

## 1. Continuous Integration

We implemented a GitHub Actions workflow in `.github/workflows/ci.yml` for our Telco Churn MLOps project.

The workflow runs automatically on Pull Requests targeting `main` and on pushes to `main`.

It uses a GitHub-hosted Ubuntu runner with Python 3.11 and uv.

The quality job runs:
- `uv sync --locked` to install reproducible dependencies.
- Ruff to check code quality and formatting.
- pytest to execute our four TP04 behavioral tests.
- pip-audit to check installed dependencies for known vulnerabilities.

The workflow passed successfully, with all four tests passing.

## 2. Regression Detection and Repair

We deliberately changed the preprocessing configuration from `OneHotEncoder(handle_unknown="ignore")` to `handle_unknown="error"`.

This introduced a real regression: the model rejected customer records containing categories not encountered during training.

GitHub Actions detected the problem:
- Ruff lint: Passed
- Ruff formatting: Passed
- pytest: 1 failed, 3 passed

The failing test was `test_missing_value_and_unknown_category`.

We restored `handle_unknown="ignore"` and pushed the correction. All four tests passed again.

Failed GitHub Actions run:

https://github.com/GoD-Dor/telco-churn/actions/runs/46850997935/job/143355360933?pr=4

Repaired run: https://github.com/GoD-Dor/telco-churn/actions/runs/46858081392/job/143379761698?pr=4

## 3. Dependency Vulnerability Audit

We added `pip-audit` as a development dependency.

Command:

`uv run --locked pip-audit`

Local result: **No known vulnerabilities found.**

The dependency audit also passed in GitHub Actions.

This audit checks installed Python dependencies against known security advisories. It does not guarantee that all dependencies are free of vulnerabilities.

## 4. Secret Scanning with Gitleaks

We added a separate GitHub Actions job using Gitleaks 8.30.1.

The scanner checks the repository's current files for credential-like content.

We demonstrated detection locally using a temporary directory, a custom classroom rule and a synthetic marker:

`TP05_DEMO_[A-Z0-9]{12}`

Results:
- With the synthetic marker: 1 leak detected.
- After deleting the marker: No leaks detected.
- GitHub Actions Gitleaks scan: Passed.

No real credentials were used, and the synthetic file was not committed.

The directory scan checks the current snapshot, not the complete Git history. A real exposed credential would need to be revoked or rotated, even after removing it from the current files.

## 5. Dependabot

We created `.github/dependabot.yml` to request weekly dependency updates for:
- The uv Python dependency ecosystem.
- GitHub Actions.

Dependabot can propose updates through Pull Requests after the configuration is merged into the default branch.

Before merging a Dependabot PR, we would review the version changes, release notes, compatibility and GitHub Actions results.

We do not enable automatic merging.

## 6. Conclusion

TP05 extended our TP04 project with automated quality and security checks.

We successfully configured Continuous Integration, demonstrated detection and repair of a real regression, audited Python dependencies, scanned for exposed secrets and configured Dependabot.

These checks reduce the risk of introducing broken or vulnerable code, although passing CI does not guarantee that the ML model is production-ready.

Pull Request:

https://github.com/GoD-Dor/telco-churn/pull/4