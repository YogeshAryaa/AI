---
name: api-design
description: Design, document, secure and test REST, GraphQL and gRPC APIs: resources, pagination, versioning, errors and rate limits.
---
# API design

## Resources
Use plural nouns, stable identifiers and consistent HTTP verbs.

## Pagination
Prefer cursor pagination for large collections. Return a next cursor, never unbounded lists.

## Errors
Return a machine readable error code, a human message and the request id.

## Security
Authenticate every request, authorise per resource, validate input and rate limit by key.

## Versioning
Version in the path or a header and never break existing clients silently.
