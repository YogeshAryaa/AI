---
name: differential-security-review
description: Review code changes for security sensitive differences: injection, authorisation gaps, secrets and unsafe deserialisation.
---
# Differential security review

## Scope
Start from the diff. Identify changed trust boundaries and new inputs.

## Checks
Look for injection, missing authorisation checks, hard coded secrets, unsafe deserialisation and SSRF.

## Reporting
Rank findings by exploitability and give a concrete fix for each.
