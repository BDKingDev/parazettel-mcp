<#
.SYNOPSIS
  Bring the deployed venv in line with the checked-out uv.lock, then restart the
  daemon and verify it.

.DESCRIPTION
  The daemon and every MCP facade run editable from this checkout's .venv, so
  after a pull that changes uv.lock the venv has to be re-synced. Doing that by
  hand goes wrong in two ways, both of which this script exists to prevent:

  1. `uv sync` is exact. The docs' `uv sync --extra dev` UNINSTALLS any extra it
     is not told about, including the embedding backend, and the next daemon
     start comes up without semantic search. This script detects the extras the
     venv already has (scripts/installed_extras.py) and passes them all back.

  2. On Windows a running process locks the DLLs it has loaded (numpy,
     onnxruntime). The daemon and every live facade hold them, so the sync
     uninstalls what it can, fails on the first locked file with "Access is
     denied", and leaves the venv half-installed. This script stops the daemon
     and this checkout's facades first.

  Order: detect extras -> preview the sync -> stop daemon and facades -> sync ->
  check the venv imports -> restart_daemon.ps1 -> check /health.

  If the preview shows no package changes, nothing is stopped and the script
  only restarts the daemon (which is what applies a code-only pull).

  It does not touch git: check out what you want deployed first.

  Stopping the facades disconnects every open MCP client session from
  Parazettel. Clients reconnect on their own or on their next start; nothing in
  the vault is affected. Use -DryRun to see what would be stopped and changed.

.PARAMETER Extras
  Extras to install. Default: the extras the venv has now. Pass this when the
  venv is already broken (detection would under-report) or to change the set,
  e.g. -Extras dev,embeddings-lite-gpu.

.PARAMETER DryRun
  Show the detected extras, the package changes and the processes that would be
  stopped. Changes nothing.

.EXAMPLE
  pwsh scripts/update_deployed.ps1 -DryRun

.EXAMPLE
  pwsh scripts/update_deployed.ps1

.EXAMPLE
  pwsh scripts/update_deployed.ps1 -Extras dev,embeddings-lite-gpu
#>
param(
  [string[]]$Extras,
  [switch]$DryRun
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot\..").Path
$py = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
  throw "No venv at $py. Create it first: uv venv --python 3.13"
}
$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) { throw "uv not found on PATH." }

# Hermes and some other hosts export PYTHONPATH at their own site-packages; it
# would shadow this venv's packages in every python call below.
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue

# --- 1. Which extras ---------------------------------------------------------
if (-not $Extras) {
  $Extras = @(& $py (Join-Path $PSScriptRoot "installed_extras.py") | ForEach-Object { $_.Trim() } | Where-Object { $_ })
  if ($LASTEXITCODE -ne 0) { throw "Could not detect installed extras. Pass -Extras explicitly." }
  Write-Host "Extras installed now: $(if ($Extras) { $Extras -join ', ' } else { '(none)' })"
} else {
  # Accept both -Extras a,b and -Extras "a,b".
  $Extras = @($Extras | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
  Write-Host "Extras requested: $($Extras -join ', ')"
}
$syncArgs = @("sync", "--locked")
foreach ($e in $Extras) { $syncArgs += @("--extra", $e) }

# --- 2. Preview --------------------------------------------------------------
Push-Location $repo
try {
  $preview = @(& $uv @syncArgs --dry-run 2>&1 | ForEach-Object { "$_" })
  if ($LASTEXITCODE -ne 0) {
    $preview | ForEach-Object { Write-Host "  $_" }
    throw "uv sync --locked --dry-run failed. If uv.lock is out of date with pyproject.toml, run 'uv lock' and commit it."
  }
} finally { Pop-Location }
# uv marks each package change with a leading "+", "-" or "~".
$changes = @($preview | Where-Object { $_ -match '^\s*[-+~]\s+\S' })

function Get-CheckoutFacades {
  # This checkout's facades only: another clone's processes are not ours to stop.
  $venv = (Join-Path $repo ".venv").Replace('\', '/').ToLowerInvariant()
  @(Get-CimInstance Win32_Process | Where-Object {
    ($_.Name -eq 'python.exe' -or $_.Name -eq 'pythonw.exe') -and
    $_.CommandLine -match 'parazettel_mcp\.main' -and
    $_.CommandLine -notmatch '--run-daemon' -and
    $_.CommandLine.Replace('\', '/').ToLowerInvariant().Contains($venv)
  })
}

if ($changes.Count -eq 0) {
  Write-Host "The venv already matches uv.lock: no package changes."
} else {
  Write-Host "Package changes ($($changes.Count)):"
  $changes | ForEach-Object { Write-Host "  $_" }
}
$facades = Get-CheckoutFacades
if ($changes.Count -gt 0) {
  Write-Host "Facade processes to stop ($($facades.Count)): $(($facades | ForEach-Object { $_.ProcessId }) -join ', ')"
}

if ($DryRun) {
  Write-Host "[dry-run] nothing stopped, nothing installed."
  return
}

$restart = Join-Path $PSScriptRoot "restart_daemon.ps1"

if ($changes.Count -gt 0) {
  # --- 3. Stop everything holding the venv's DLLs ----------------------------
  Write-Host "Stopping the daemon..."
  & $py -m parazettel_mcp.main --stop-daemon
  if ($LASTEXITCODE -ne 0) {
    # A half-synced venv cannot import the CLI. Ask the daemon directly.
    $port = if ($env:PARAZETTEL_DAEMON_PORT) { $env:PARAZETTEL_DAEMON_PORT } else { "8766" }
    try { Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$port/shutdown" -TimeoutSec 10 | Out-Null }
    catch { Write-Host "  (no daemon answered on port $port)" }
  }
  # Anything left running this checkout's daemon module (e.g. unresponsive).
  $venvNorm = (Join-Path $repo ".venv").Replace('\', '/').ToLowerInvariant()
  $holders = @($facades) + @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^pythonw?\.exe$' -and $_.CommandLine -match 'parazettel_mcp\.main' -and
    $_.CommandLine -match '--run-daemon' -and
    $_.CommandLine.Replace('\', '/').ToLowerInvariant().Contains($venvNorm)
  })
  foreach ($p in $holders) {
    try { Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop; Write-Host "Stopped PID $($p.ProcessId)" }
    catch { }  # already gone (a venv stub's child exits with its parent)
  }
  # A stopped process releases its file locks a moment after it exits.
  $deadline = (Get-Date).AddSeconds(15)
  while ((Get-Date) -lt $deadline) {
    $alive = @($holders | Where-Object { Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue })
    if ($alive.Count -eq 0) { break }
    Start-Sleep -Milliseconds 250
  }
  Start-Sleep -Seconds 1

  # --- 4. Sync ---------------------------------------------------------------
  Write-Host "Running: uv $($syncArgs -join ' ')"
  Push-Location $repo
  try {
    & $uv @syncArgs
    $syncExit = $LASTEXITCODE
  } finally { Pop-Location }
  if ($syncExit -ne 0) {
    throw ("uv sync failed (exit $syncExit) and the venv may be half-installed. The daemon is stopped. " +
      "Close whatever still holds the file named above, then re-run: " +
      "pwsh scripts/update_deployed.ps1 -Extras $($Extras -join ',')")
  }
}

# --- 5. The venv must import before anything is started on it ----------------
$check = @"
import importlib, sys
mods = ['mcp', 'numpy', 'parazettel_mcp.main']
extras = set(sys.argv[1:])
if extras & {'embeddings-lite', 'embeddings-lite-gpu'}:
    mods += ['onnxruntime', 'fastembed']
if 'embeddings' in extras:
    mods.append('sentence_transformers')
for name in mods:
    importlib.import_module(name)
if 'embeddings-lite-gpu' in extras:
    import ctypes, os
    import onnxruntime
    providers = onnxruntime.get_available_providers()
    if 'CUDAExecutionProvider' not in providers:
        sys.exit(f'onnxruntime has no CUDAExecutionProvider (has {providers})')
    # Listed is not loadable: the provider DLL needs the CUDA runtime DLLs of
    # the CUDA major version this onnxruntime was built for. When they are
    # missing, a session silently comes back on the CPU provider.
    preload = getattr(onnxruntime, 'preload_dlls', None)
    if preload is not None:
        preload()
    dll = os.path.join(os.path.dirname(onnxruntime.__file__), 'capi', 'onnxruntime_providers_cuda.dll')
    if os.name == 'nt':
        try:
            ctypes.WinDLL(dll)
            print('CUDA_OK')
        except OSError as exc:
            print('CUDA_BROKEN onnxruntime', onnxruntime.__version__)
from importlib.metadata import version
print('venv ok: mcp', version('mcp'))
"@
# onnxruntime writes its own "Failed to load ..." lines to stderr; keep them
# visible, they name the missing DLLs.
$checkOut = @(& $py -c $check @Extras)
$checkExit = $LASTEXITCODE
$checkOut | Where-Object { $_ -notmatch '^CUDA_' } | ForEach-Object { Write-Host $_ }
if ($checkExit -ne 0) {
  throw "The venv does not import cleanly; the daemon was NOT started on it. Fix the error above and re-run."
}
$cudaBroken = @($checkOut | Where-Object { $_ -match '^CUDA_BROKEN' }).Count -gt 0
if ($cudaBroken) {
  Write-Warning ("The GPU extra is installed but onnxruntime's CUDA provider cannot load its DLLs " +
    "(see the 'Failed to load' lines above for which). Embeddings will run on the CPU: " +
    "onnxruntime falls back without an error. The usual cause is an onnxruntime-gpu build " +
    "for a different CUDA major version than the nvidia-* wheels in the extra.")
}

# --- 6. Restart on the new code, with the embedding environment --------------
& $restart
if ($LASTEXITCODE -ne 0) { throw "restart_daemon.ps1 failed (exit $LASTEXITCODE)." }

# --- 7. Verify the live daemon -----------------------------------------------
$port = if ($env:PARAZETTEL_DAEMON_PORT) { $env:PARAZETTEL_DAEMON_PORT } else { "8766" }
$health = Invoke-RestMethod -Uri "http://127.0.0.1:$port/health" -TimeoutSec 15
$wantEmbeddings = @($Extras | Where-Object { $_ -like 'embeddings*' }).Count -gt 0
if ($wantEmbeddings -and -not $health.embeddings.enabled) {
  throw "The daemon is up but reports embeddings disabled, although an embeddings extra is installed. Semantic search is OFF; check data\daemon.log."
}
Write-Host "--- Deployed ---"
Write-Host "Version $($health.version), MCP SDK $($health.mcp_sdk), commit $(if ($health.commit) { $health.commit.Substring(0, 7) } else { 'unknown' })"
Write-Host "Notes indexed: $($health.index.notes); embeddings: $(if ($health.embeddings.enabled) { "$($health.embeddings.model_id), $($health.embeddings.vectors_stored) vectors" } else { 'disabled' })"
if ($cudaBroken) {
  Write-Warning "CUDA did not load: embeddings are running on the CPU (see the warning above)."
}
if ($changes.Count -gt 0 -and $facades.Count -gt 0) {
  Write-Host "Open MCP client sessions were disconnected from Parazettel: reconnect the server in each client (or restart the client)."
}
