---
name: mongodb-motor
description: MongoDB with Python (Motor/PyMongo): schema design, indexes, aggregation pipelines, safe queries, bulk writes, pagination and writing database code that matches an existing collection schema.
tags: mongodb, mongo, motor, pymongo, database, query, aggregation, index, collection, nosql
source: first-party (written for this app's stack; review before relying on it)
---
# MongoDB with Motor

## Before writing a query
Use the real collection and field names from the schema context if it is provided. Never invent field names. If a field is unknown, say so and ask, or write the code so the field name is a single constant at the top.

## Safe queries
Never pass a dict from user input straight into `find()`: operators such as `$where`, `$regex` or `$ne` can be injected. Build filters from validated fields only, cast ids with `ObjectId(...)` inside try/except, and escape user text with `re.escape` before using `$regex`.

## Reading data
- Always project only the fields you need: `find(filter, {"name": 1, "email": 1})`.
- Motor cursors are async: `docs = await col.find(f).to_list(length=100)` or `async for d in cursor`. Always bound `to_list` and add `.limit()`.
- Paginate with a range on an indexed field (`{"_id": {"$gt": last_id}}` + `.sort("_id", 1).limit(n)`), not `skip()` on large collections.
- `await col.count_documents(f)` is exact; `estimated_document_count()` is instant but ignores filters.

## Indexes
- Follow Equality, Sort, Range order in compound indexes.
- Index every field you filter or sort on frequently; check with `explain("executionStats")` that the plan is IXSCAN, not COLLSCAN.
- Use a TTL index (`expireAfterSeconds`) for expiring data, a unique index for natural keys, and a text index for keyword search.

## Aggregation
Put `$match` first (it can use an index), then `$project` to drop fields, then `$group`/`$sort`/`$limit`. `$lookup` is a join and is expensive: index the foreign field and match before looking up. Use `allowDiskUse=True` only for genuinely large groups.

## Writing data
- Upsert: `update_one({"_id": k}, {"$set": doc, "$setOnInsert": {"created_at": now}}, upsert=True)`.
- Many writes: `bulk_write([UpdateOne(...), ...], ordered=False)` in batches of about 1000.
- Use `$set` for partial updates; replacing a whole document loses fields you did not include.
- Multi-document transactions need a replica set; prefer single-document atomic updates (`$inc`, `find_one_and_update`).

## Schema design
Embed data that is read together and bounded in size; reference data that is shared, large or changes independently. Store timestamps as UTC datetimes, money as integer minor units or Decimal128, and keep field names consistent.

## Atlas vector search
Use a `$vectorSearch` stage with `index`, `path`, `queryVector`, `numCandidates` (about 10x `limit`) and an optional pre-filter on indexed filter fields.

## In this app
Internal collections are `chunks`, `documents`, `cache`, `settings`, `sync_sources` and anything prefixed `rag_`; your own data lives in other collections and is synced into searchable `documents` per namespace. Do not write to internal collections from new code unless the task says so.
