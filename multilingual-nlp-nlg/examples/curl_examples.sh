# Linux/macOS/Git-Bash. (Windows: use examples/test_api.ps1.)
curl -s -X POST http://127.0.0.1:8080/v1/generate-answer -H "X-API-Key: $SERVICE_API_KEY" -H "Content-Type: application/json" -d '{
  "session_id":"demo-1","query":"What were October sales?","tone":"friendly",
  "retrieved_chunks":[{"chunk_id":"chunk-001","text":"October sales were INR 15 lakh.","source_id":"sales-report.pdf","page":2}]}'
