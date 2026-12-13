---
name: mcp-builder
description: Create MCP (Model Context Protocol) servers that expose external APIs and services as tools for LLM agents.
---
# Building MCP servers

## Design
Define a small set of well named tools with JSON schemas. Return concise structured results.

## Transports
Support stdio for local servers and streamable HTTP for remote servers.

## Errors
Return actionable error messages the model can use to self-correct. Never leak secrets.

## Testing
Use the MCP inspector to exercise every tool before release.
