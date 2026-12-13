---
name: terraform-style-guide
description: Terraform HCL style and module conventions: naming, variables, outputs, state and workspaces.
---
# Terraform

## Naming
Use snake_case resource names and descriptive variable names with types and descriptions.

## Modules
Keep modules small, pin provider versions and expose only needed outputs.

## State
Use remote state with locking. Never commit state files.
