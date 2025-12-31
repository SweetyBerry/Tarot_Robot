# run_all.ps1
$ErrorActionPreference = "Stop"

$PROJECT_DIR = "D:\tarot\Tarot_Robot"
$TUNNEL_NAME = "tarot-tunnel"
$PY_INTERNET = "D:\Miniconda\envs\internet\python.exe"

if (-not (Test-Path $PROJECT_DIR)) {
	throw "找不到專案路徑: $PROJECT_DIR"
}
if (-not (Test-Path $PY_INTERNET)) {
	throw "找不到 conda env python: $PY_INTERNET"
}

# 1) cloudflared tunnel
Start-Process -FilePath "powershell.exe" -ArgumentList @(
	"-NoExit"
	"-Command"
	"cd `"$PROJECT_DIR`"; cloudflared tunnel run $TUNNEL_NAME"
)

# 2) rpc_server.py (internet env)
Start-Process -FilePath "powershell.exe" -ArgumentList @(
	"-NoExit"
	"-Command"
	"cd `"$PROJECT_DIR`"; `"$PY_INTERNET`" rpc_server.py"
)

# 3) local_web.py (internet env)
Start-Process -FilePath "powershell.exe" -ArgumentList @(
	"-NoExit"
	"-Command"
	"cd `"$PROJECT_DIR`"; `"$PY_INTERNET`" local_web.py"
)

Write-Host "Launched: cloudflared + rpc_server + local_web"
