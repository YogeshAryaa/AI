# PowerShell API smoke tests. Set $key to your SERVICE_API_KEY.
$key = "change-me-to-a-long-random-string"; $h = @{ "X-API-Key" = $key }
$base = "http://127.0.0.1:8080"
$body = @{ session_id="demo-1"; query="What were October sales?"; tone="friendly"
  retrieved_chunks=@(@{ chunk_id="chunk-001"; text="October sales were INR 15 lakh."; source_id="sales-report.pdf"; page=2; metadata=@{} }) } | ConvertTo-Json -Depth 6
$r = Invoke-RestMethod -Uri "$base/v1/generate-answer" -Method Post -Headers $h -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))
$r | ConvertTo-Json -Depth 6
$fb = @{ turn_id=$r.turn_id; session_id="demo-1"; rating=5 } | ConvertTo-Json
Invoke-RestMethod -Uri "$base/v1/feedback" -Method Post -Headers $h -ContentType "application/json" -Body $fb
Invoke-RestMethod -Uri "$base/v1/model-info" -Headers $h | ConvertTo-Json -Depth 5
Invoke-RestMethod -Uri "$base/v1/session/demo-1" -Method Delete -Headers $h
