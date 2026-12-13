---
name: auth-best-practices
description: Authentication best practices: sessions, JWT tokens, OAuth, password hashing, MFA and secure cookies.
---
# Authentication

## Passwords
Hash with argon2 or bcrypt. Never store plain text. Enforce length over complexity.

## Sessions
Use httpOnly secure sameSite cookies. Rotate session ids after login.

## Tokens
Keep JWT lifetimes short and use refresh token rotation.

## MFA
Offer TOTP or passkeys and rate limit login attempts.
