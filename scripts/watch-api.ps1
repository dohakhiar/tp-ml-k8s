# Surveillance continue pendant le rolling update / rollback (Q21).
param([string]$Url = "http://bc.local/api/info")
while ($true) {
    try { $r = Invoke-RestMethod $Url -TimeoutSec 2; "$(Get-Date -Format HH:mm:ss.fff) $($r.app_version) $($r.model_version) $($r.pod)" }
    catch { "$(Get-Date -Format HH:mm:ss.fff) ERREUR" }
    Start-Sleep -Milliseconds 500
}
