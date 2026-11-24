<#
.SYNOPSIS
    Runs the Line Up bench on the models of the bench data, one headless Blender each.

.DESCRIPTION
    Runs bench.py for every model named in <Data>\models.json (see README.md) and prints its tables. Each
    model's output also goes to <Out>\<model>.log, its numbers to <Out>\<model>.json. Exits with 1 when a
    model missed a limit or failed.

    Blender starts with --factory-startup and a profile of its own, so yours isn't touched: through
    ~\.claude\hooks\blender-run.ps1 where that wrapper exists (a throwaway profile, and a check that your
    extensions' wheels stayed as they were: exit code 98 means they changed, and the run stops), else with a
    profile in <Data>\profile.

.PARAMETER Only
    Model names to run. Left out: every model of models.json.

.PARAMETER Out
    Folder for the results. Defaults to <Data>\runs\<time>.

.PARAMETER Data
    The bench data. Defaults to bench_data\lineup in this repository.

.PARAMETER Checkout
    The Magic Fit checkout to measure (a worktree, say). Defaults to this repository.

.PARAMETER Stretch
    Also runs Stretch Limbs on (with Fit Shape) and prints how much of each limb's stretch the pass took back.

.EXAMPLE
    .\tools\lineup_bench\run.ps1

.EXAMPLE
    .\tools\lineup_bench\run.ps1 -Only first,second -Stretch
#>
[CmdletBinding()]
param(
    [string[]] $Only = @(),
    [string] $Out = '',
    [string] $Data = '',
    [string] $Checkout = '',
    [switch] $Stretch,
    [string] $BlenderPath = ''
)

$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$root = Split-Path -Parent (Split-Path -Parent $here)
if (-not $Checkout) { $Checkout = $root }
if (-not $Data) { $Data = Join-Path $root 'bench_data\lineup' }
$Checkout = (Resolve-Path $Checkout).Path
$Data = (Resolve-Path $Data).Path
$models = Join-Path $Data 'models.json'
if (-not (Test-Path $models)) { throw "No models.json in $Data (see README.md)." }
if (-not $Out) { $Out = Join-Path $Data ('runs\{0}' -f (Get-Date -Format 'yyyyMMdd-HHmmss')) }
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path
# SciPy, unpacked by tools/vendor_wheels.py: a worktree has none of its own.
$deps = Join-Path $Checkout 'deps'
if (-not (Test-Path $deps)) { $deps = Join-Path $root 'deps' }

$names = @((Get-Content $models -Raw | ConvertFrom-Json).models.PSObject.Properties.Name)
$missed = @($Only | Where-Object { $names -notcontains $_ })
if ($missed) { throw "No model named $($missed -join ', ') in $models." }
if ($Only.Count) { $names = @($names | Where-Object { $Only -contains $_ }) }

$script = Join-Path $here 'bench.py'
$wrapper = Join-Path $HOME '.claude\hooks\blender-run.ps1'
if (-not (Test-Path $wrapper)) {
    $wrapper = ''
    if (-not $BlenderPath) {
        $default = 'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe'
        $BlenderPath = if (Test-Path $default) { $default } else { (Get-Command blender).Source }
    }
    $benchProfile = Join-Path $Data 'profile'
    New-Item -ItemType Directory -Force $benchProfile | Out-Null
}

$failed = @()
foreach ($name in $names) {
    $log = Join-Path $Out "$name.log"
    $arguments = @($models, $Out, $name, '--checkout', $Checkout, '--deps', $deps)
    if ($Stretch) { $arguments += '--stretch' }
    if ($wrapper) {
        & $wrapper -Script $script -Version 5.2 -TimeoutMinutes 30 -- @arguments *>&1 | Tee-Object -FilePath $log
        $code = $LASTEXITCODE
        if ($code -eq 98) {
            Write-Host "Stopped at ${name}: the wrapper says your extensions' wheels changed during the run (see above)."
            exit 98
        }
    } else {
        # Only this Blender gets the bench profile: one started later from this session keeps yours.
        $quoted = @('-b', '--factory-startup', '--python-exit-code', '1', '--python', $script, '--') + $arguments |
            ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
        $userResources = $env:BLENDER_USER_RESOURCES
        $env:BLENDER_USER_RESOURCES = $benchProfile
        try {
            $process = Start-Process -FilePath $BlenderPath -ArgumentList $quoted -NoNewWindow -PassThru -Wait `
                -RedirectStandardOutput $log -RedirectStandardError (Join-Path $Out "$name.err")
        } finally {
            $env:BLENDER_USER_RESOURCES = $userResources
        }
        Get-Content $log
        $code = $process.ExitCode
    }
    if ($code -ne 0) { $failed += $name }
}
Write-Host ''
Write-Host "Results in $Out"
if ($failed) {
    Write-Host "Over a limit, or failed: $($failed -join ', ')"
    exit 1
}
Write-Host "All $($names.Count) models inside every limit."
