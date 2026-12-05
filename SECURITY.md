# Security Policy

## Supported Versions

Security fixes are applied to the `main` branch and the live static dashboard deployed to GitHub Pages (`https://rmedranollamas.github.io/elecciones/`).

| Target | Supported |
| --- | --- |
| `main` branch (latest commit) | Yes |
| Older snapshots / historical commits | No |

## Reporting a Vulnerability

**Please do not open a public GitHub issue for an undisclosed security vulnerability.**

This repository has GitHub **Private Vulnerability Reporting** enabled. Report security issues confidentially through GitHub Security Advisories:

- [Report a vulnerability privately](https://github.com/rmedranollamas/elecciones/security/advisories/new)

When reporting, please include:

1. A clear description of the vulnerability and affected file paths, workflow jobs, or data pipelines.
2. Reproduction steps or a minimal proof of concept (without impacting third-party upstream websites or live GitHub Pages availability).
3. Potential impact (e.g., CI/CD privilege escalation, forecast/data integrity manipulation, XSS/CSP bypass, parser DoS, or LOREG Art. 69.7 blackout bypass).

### Response Expectations

- **Initial acknowledgement:** Within 72 hours.
- **Triage & remediation plan:** Within 7 days for confirmed High/Critical findings.
- **Coordinated disclosure:** Please allow time for a fix to be merged to `main` and deployed before public disclosure.

## Security Architecture & Scope

In scope:

- **CI/CD & supply chain** (`.github/workflows/**`, dependency lockfiles, build configuration, artifact publishing).
- **External data ingestion & parsers** (`src/elecciones/ingest/**`, `src/elecciones/cli.py`, `src/elecciones/schemas.py`).
- **Statistical model integrity & LOREG Art. 69.7 / Art. 163 / Art. 99 compliance** (`src/elecciones/models/**`, `src/elecciones/config.py`).
- **Static dashboard security** (`src/elecciones/viz/**`, `docs/index.html`, Content Security Policy, DOM XSS neutralization).

Out of scope:

- Temporary outages or rate limits on external third-party data sources (Wikipedia, RTVE, CIS, BOE, Infoelectoral, Brújula 29N).
- Pure methodological/statistical disagreements that do not involve data tampering, invariant violations, or security defects.
