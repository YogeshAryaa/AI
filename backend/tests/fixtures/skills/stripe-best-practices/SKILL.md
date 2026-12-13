---
name: stripe-best-practices
description: Best practices for building Stripe payment integrations: checkout, subscriptions, webhooks and idempotency.
---
# Stripe payments

## Checkout
Prefer hosted Checkout or Payment Elements over handling card numbers yourself.

## Webhooks
Verify the signature, respond quickly and process events idempotently.

## Subscriptions
Model plans as prices, handle failed payments and proration.
