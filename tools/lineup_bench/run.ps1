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
    A model with a source body also takes that route with Stretch Limbs on.

.PARAMETER RigMatches
    -Matches: runs matches.py instead of the bench, in one Blender: for every .fbx under the "rigs" folder of
    models.json, which body file of "bodies" its joints match, and whether Line Up would use it. Output in
    <Out>\matches.log.

.PARAMETER SecondLife
    Runs secondlife.py instead of the bench: every Firestorm .dae under the "exports" folder of the
    "second_life" block of models.json (with -Only, those whose file name contains one of the words), each
    lined up through the operator in a Blender of its own. Prints how each piece sat on the Second Life Body
    and how it sits on the body after; numbers only. -NoFit runs it with Fit Shape off; -NoAround with Fit
    Shape on but not carried from the Second Life Body (Use Source Body off).

.EXAMPLE
    .\tools\lineup_bench\run.ps1

.EXAMPLE
    .\tools\lineup_bench\run.ps1 -SecondLife -Only Brielle

.EXAMPLE
    .\tools\lineup_bench\run.ps1 -Only first,second -Stretch

.EXAMPLE
    .\tools\lineup_bench\run.ps1 -Matches
#>
[CmdletBinding()]
param(
    [string[]] $Only = @(),
    [string] $Out = '',
    [string] $Data = '',
    [string] $Checkout = '',
    [switch] $Stretch,
    # Not $Matches: PowerShell keeps the results of -match in that variable.
    [Alias('Matches')] [switch] $RigMatches,
    [switch] $SecondLife,
    [switch] $NoFit,
    [switch] $NoAround,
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

# Runs $file inside Blender with $arguments, its output to the console and to <Out>\<name>.log; sets $script:code.
function Invoke-Blender([string] $file, [string[]] $arguments, [string] $name) {
    $log = Join-Path $Out "$name.log"
    if ($wrapper) {
        & $wrapper -Script $file -Version 5.2 -TimeoutMinutes 30 -- @arguments *>&1 | Tee-Object -FilePath $log
        $script:code = $LASTEXITCODE
        if ($script:code -eq 98) {
            Write-Host "Stopped at ${name}: the wrapper says your extensions' wheels changed during the run (see above)."
            exit 98
        }
    } else {
        # Only this Blender gets the bench profile: one started later from this session keeps yours.
        $quoted = @('-b', '--factory-startup', '--python-exit-code', '1', '--python', $file, '--') + $arguments |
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
        $script:code = $process.ExitCode
    }
}

if ($RigMatches) {
    Invoke-Blender (Join-Path $here 'matches.py') @($models, '--checkout', $Checkout, '--deps', $deps) 'matches'
    Write-Host ''
    Write-Host "Results in $Out"
    exit $code
}

if ($SecondLife) {
    $setup = (Get-Content $models -Raw | ConvertFrom-Json).second_life
    if (-not $setup) { throw "No second_life block in $models (see README.md)." }
    $exports = @(Get-ChildItem $setup.exports -Recurse -Filter *.dae | Sort-Object FullName)
    if ($Only.Count) { $exports = @($exports | Where-Object { $n = $_.Name; @($Only | Where-Object { $n -like "*$_*" }).Count }) }
    $failed = @()
    foreach ($export in $exports) {
        $name = ($export.BaseName -replace '[^A-Za-z0-9]+', '_').Trim('_')
        $arguments = @($models, $Out, $export.FullName, '--checkout', $Checkout, '--deps', $deps)
        if ($NoFit) { $arguments += @('--fit', 'off') }
        if ($NoAround) { $arguments += @('--around', 'off') }
        Invoke-Blender (Join-Path $here 'secondlife.py') $arguments $name
        if ($code -ne 0) { $failed += $export.Name }
    }
    Write-Host ''
    Write-Host "Results in $Out"
    if ($failed) { Write-Host "Not lined up: $($failed -join ', ')"; exit 1 }
    exit 0
}

$names = @((Get-Content $models -Raw | ConvertFrom-Json).models.PSObject.Properties.Name)
$missed = @($Only | Where-Object { $names -notcontains $_ })
if ($missed) { throw "No model named $($missed -join ', ') in $models." }
if ($Only.Count) { $names = @($names | Where-Object { $Only -contains $_ }) }

$failed = @()
foreach ($name in $names) {
    $arguments = @($models, $Out, $name, '--checkout', $Checkout, '--deps', $deps)
    if ($Stretch) { $arguments += '--stretch' }
    Invoke-Blender (Join-Path $here 'bench.py') $arguments $name
    if ($code -ne 0) { $failed += $name }
}
Write-Host ''
Write-Host "Results in $Out"
if ($failed) {
    Write-Host "Over a limit, or failed: $($failed -join ', ')"
    exit 1
}
Write-Host "All $($names.Count) models inside every limit."
