---
name: postgres-best-practices
description: PostgreSQL best practices: indexing, query plans, schema design, migrations, connection pooling and row level security.
---
# PostgreSQL

## Indexes
Create indexes for foreign keys and frequent filters. Use EXPLAIN ANALYZE to confirm they are used.

## Schema
Use proper types, constraints and foreign keys. Store timestamps with time zone.

## Migrations
Make migrations reversible and avoid long table locks. Add columns nullable first.

## Pooling
Use a connection pooler and keep transactions short.

## Row level security
Enable RLS on multi tenant tables and write explicit policies.
