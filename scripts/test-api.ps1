# Teste l'API : info, stats, une classification (exemple malin et benin), une regression.
# Usage : .\scripts\test-api.ps1 -Base http://localhost:8000   (ou http://bc.local)
param(
    [string]$Base = "http://localhost:8000",
    [string]$ApiKey = ""        # vide = lue dans le Secret api-secret du cluster
)
$ErrorActionPreference = "Stop"
if (-not $ApiKey) {
    $ApiKey = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String((kubectl get secret api-secret -o jsonpath="{.data.API_KEY}")))
}
$h = @{ "X-API-Key" = $ApiKey }

Write-Host "== GET /health" ; Invoke-RestMethod "$Base/health" | ConvertTo-Json
Write-Host "== GET /api/info" ; Invoke-RestMethod "$Base/api/info" | ConvertTo-Json -Depth 5
$ex = Invoke-RestMethod "$Base/api/examples"

foreach ($k in "malin", "benin") {
    Write-Host "== POST /api/predict/classification (exemple $k)"
    $body = @{ features = $ex.$k } | ConvertTo-Json -Depth 5
    Invoke-RestMethod -Method Post -Uri "$Base/api/predict/classification" -Headers $h `
        -ContentType "application/json" -Body $body | ConvertTo-Json
}

Write-Host "== POST /api/predict/regression (exemple malin)"
$f = @{}
$ex.malin.PSObject.Properties | Where-Object { $_.Name -ne "mean area" } |
    ForEach-Object { $f[$_.Name] = $_.Value }
$body = @{ features = $f } | ConvertTo-Json -Depth 5
Invoke-RestMethod -Method Post -Uri "$Base/api/predict/regression" -Headers $h `
    -ContentType "application/json" -Body $body | ConvertTo-Json
Write-Host "   (valeur reelle : $($ex.malin.'mean area'))"

Write-Host "== GET /api/stats" ; Invoke-RestMethod "$Base/api/stats" | ConvertTo-Json
