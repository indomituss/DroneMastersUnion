# Starts the Rescue Drone app and opens it in its own window.
Set-Location $PSScriptRoot
# 127.0.0.1, not "localhost": on Windows "localhost" can try IPv6 first and stall.
$url = "http://127.0.0.1:8501"

function Test-App {
    try { (Invoke-WebRequest -UseBasicParsing "$url/_stcore/health" -TimeoutSec 1).Content -eq "ok" } catch { $false }
}

if (-not (Test-App)) {
    $streamlit = Join-Path $PSScriptRoot ".venv\Scripts\streamlit.exe"
    if (-not (Test-Path $streamlit)) {
        Add-Type -AssemblyName System.Windows.Forms
        [System.Windows.Forms.MessageBox]::Show("Python environment not found. Run setup first (see README).",
            "Rescue Drone") | Out-Null
        exit 1
    }
    # Server runs in a minimised window: close that window to stop the app.
    $cmdArgs = "/k title Rescue Drone server (close this window to stop the app) && `"$streamlit`" run app.py " +
               "--server.headless true --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false"
    Start-Process cmd.exe -ArgumentList $cmdArgs -WorkingDirectory $PSScriptRoot -WindowStyle Minimized
    for ($i = 0; $i -lt 120 -and -not (Test-App); $i++) { Start-Sleep -Milliseconds 500 }
}

$edge = @("${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
          "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($edge) { Start-Process $edge "--app=$url" } else { Start-Process $url }
