# Lance le système cross-process : 1 serveur + N clients (world_size = N + 1)
# Exemples :
#   .\launch.ps1 -Rounds 2 -NumClients 4 -Scenario cp4_iid   # test rapide CPU
#   .\launch.ps1 -Rounds 50 -Scenario iid                     # 10 clients
param(
    [int]$NumClients = 10,
    [int]$Rounds = 50,
    [string]$Scenario = "iid",
    [string]$Ip = "192.168.0.35",
    [string]$Port = "3001",
    [switch]$Cuda
)

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = "C:\Users\yessi\fl-venv\Scripts\python.exe"
$env:GLOO_SOCKET_IFNAME = "Wi-Fi"
$logDir = Join-Path $root "results\cross_process_logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
Remove-Item (Join-Path $root "results\_dist_store") -Force -ErrorAction SilentlyContinue

# Nettoie uniquement les anciens processus serveur.py / client.py de ce projet
Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -match '(?<!tmp_)(server|client)\.py' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }

$worldSize = $NumClients + 1
$procs = @()

$noCuda = if ($Cuda) { @() } else { @("--no-cuda") }
$serverArgs = @("-u", "server.py", "--ip", $Ip, "--port", $Port,
                "--world-size", "$worldSize", "--round", "$Rounds",
                "--sample", "1.0", "--scenario", $Scenario) + $noCuda
$procs += Start-Process -FilePath $py -ArgumentList $serverArgs -WorkingDirectory $root `
    -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $logDir "server.out") `
    -RedirectStandardError (Join-Path $logDir "server.err") -PassThru

Start-Sleep -Seconds 4

for ($rank = 1; $rank -le $NumClients; $rank++) {
    $clientArgs = @("-u", "client.py", "--ip", $Ip, "--port", $Port,
                    "--world-size", "$worldSize", "--rank", "$rank",
                    "--scenario", $Scenario, "--epochs", "2",
                    "--batch-size", "32", "--lr", "0.01", "--momentum", "0.9") + $noCuda
    $procs += Start-Process -FilePath $py -ArgumentList $clientArgs -WorkingDirectory $root `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $logDir "client_$rank.out") `
        -RedirectStandardError (Join-Path $logDir "client_$rank.err") -PassThru
    Start-Sleep -Milliseconds 800
}

$doneFile = Join-Path $root "results\cross_process_done.txt"
Remove-Item $doneFile -Force -ErrorAction SilentlyContinue
Write-Host "Serveur PID=$($procs[0].Id) | procs=$($procs.Count) | $NumClients clients (world_size=$worldSize). Logs: $logDir"
Write-Host "Attente du serveur..."
$deadline = (Get-Date).AddSeconds(5400)
while (-not (Test-Path $doneFile) -and (Get-Date) -lt $deadline) {
    if ($procs[0].HasExited) { break }
    Start-Sleep -Seconds 2
}

Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -match '(?<!tmp_)client\.py' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }

if (Test-Path $doneFile) {
    Write-Host "Terminé normalement. Résultats: results\cross_process.csv"
} else {
    Write-Host "Arrêt avant la fin (voir results\cross_process_logs\ et server_traceback.txt)"
}
