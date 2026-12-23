param([Parameter(Mandatory)][string]$Python)
$ErrorActionPreference = 'Stop'
if (Get-NetTCPConnection -State Listen -LocalPort 5498,8598,8599 -ErrorAction SilentlyContinue) {
    throw 'The test requires unused loopback ports 5498, 8598 and 8599.'
}
$env:API_CLIENT_KEY = $env:API_KEYS = [guid]::NewGuid().ToString()
$env:API_KEY_REQUIRED = 'true'
$env:API_BASE_URL = 'http://127.0.0.1:5498'
$env:HF_HUB_OFFLINE = $env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:FLASK_DEBUG = '0'
$servers = @()
$failed = 0
try {
    $servers += Start-Process $Python '-m flask --app app.app run --no-reload --port 5498' -PassThru -NoNewWindow
    foreach ($port in 8598,8599) {
        $env:USE_API = ($port -eq 8599).ToString()
        $servers += Start-Process $Python "-m streamlit run app/streamlit_app.py --server.headless true --server.fileWatcherType none --server.port $port" -PassThru -NoNewWindow
        $deadline = (Get-Date).AddSeconds(60)
        while ($true) {
            if ($servers[-1].HasExited -or $servers[0].HasExited -or (Get-Date) -gt $deadline) {
                throw "Loopback startup failed on port $port"
            }
            try {
                $null = Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 "http://127.0.0.1:$port/_stcore/health"
                $null = Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 "$env:API_BASE_URL/health"
                break
            } catch [System.Net.WebException] {
                Start-Sleep -Milliseconds 250
            }
        }
        & $Python tests/browser_journey.py $port
        $failed += $LASTEXITCODE
    }
} finally {
    foreach ($server in $servers) {
        if (!$server.HasExited) { taskkill.exe /PID $server.Id /T /F }
    }
}
exit $failed
