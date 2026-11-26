param(
    [Parameter(Mandatory)][ValidateSet('Capture','AssertListener','Stop')][string]$Action,
    [Parameter(Mandatory)][int]$LauncherId,
    [Parameter(Mandatory)][int]$HarnessId,
    [Parameter(Mandatory)][long]$LaunchAfter,
    [Parameter(Mandatory)][string]$PythonPath,
    [Parameter(Mandatory)][string]$MainPath,
    [Parameter(Mandatory)][string]$ProfileRoot,
    [Parameter(Mandatory)][int]$Port
)
$ErrorActionPreference = 'Stop'
$identityPath = Join-Path $ProfileRoot 'process-identities.json'
$owned = @{}
if (Test-Path -LiteralPath $identityPath) {
    # Windows PowerShell 5.1 writes the parsed array as one pipeline object.
    $rows = ConvertFrom-Json -InputObject (Get-Content -LiteralPath $identityPath -Raw)
    if ($rows -isnot [array] -or $rows.Count -lt 1 -or $rows.Count -gt 2) {
        $type = if ($null -eq $rows) { 'null' } else { $rows.GetType().Name }
        throw "Unexpected E2E identity receipt shape (type=$type count=$($rows.Count))."
    }
    foreach ($identity in $rows) {
        $processId = 0
        $birth = 0L
        if ($identity -isnot [pscustomobject] -or
            ![int]::TryParse([string]$identity.pid, [ref]$processId) -or $processId -le 0 -or
            ![long]::TryParse([string]$identity.birth, [ref]$birth) -or $birth -le 0 -or
            $owned.ContainsKey($processId)) {
            $type = if ($null -eq $identity) { 'null' } else { $identity.GetType().Name }
            throw "Invalid E2E identity row (type=$type count=$($rows.Count))."
        }
        $owned[$processId] = $birth
    }
}

function Get-ExactProcess([int]$ProcessId, [long]$Birth) {
    $process = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
    if (!$process) { return }
    try {
        # Hold the process handle across identity validation and termination.
        $null = $process.Handle
        if (!$process.HasExited -and $process.StartTime.ToUniversalTime().ToFileTimeUtc() -eq $Birth) {
            return $process
        }
    }
    catch [InvalidOperationException] {
        if (Get-Process -Id $ProcessId -ErrorAction SilentlyContinue) { throw }
    }
}

function Confirm-ProfileLaunch($Row, [string]$ExpectedPython, [long]$EarliestBirth) {
    if (!$Row -or !$Row.ExecutablePath -or !$Row.CommandLine) { return }
    if ([IO.Path]::GetFullPath($Row.ExecutablePath) -ine [IO.Path]::GetFullPath($ExpectedPython) -or
        $Row.CommandLine.IndexOf($MainPath, [StringComparison]::OrdinalIgnoreCase) -lt 0 -or
        $Row.CommandLine.IndexOf($ProfileRoot, [StringComparison]::OrdinalIgnoreCase) -lt 0) { return }
    $process = Get-Process -Id $Row.ProcessId -ErrorAction SilentlyContinue
    if (!$process) { return }
    try {
        $birth = $process.StartTime.ToUniversalTime().ToFileTimeUtc()
        $cimBirth = $Row.CreationDate.ToUniversalTime().ToFileTimeUtc()
        # CIM stores microseconds. Keep the exact tick value from the process handle.
        if ($birth -ge $EarliestBirth -and [Math]::Abs($birth - $cimBirth) -lt 10) { return $birth }
    }
    catch [InvalidOperationException] {
        if (Get-Process -Id $Row.ProcessId -ErrorAction SilentlyContinue) { throw }
    }
}

function Save-Identities {
    $rows = @($owned.GetEnumerator() | ForEach-Object { @{pid = $_.Key; birth = $_.Value} })
    $json = ConvertTo-Json -InputObject $rows -Compress
    [IO.File]::WriteAllText($identityPath, $json, (New-Object Text.UTF8Encoding($false)))
}

function Capture-Worker {
    if (!$owned.ContainsKey($LauncherId)) {
        $launcher = Get-CimInstance Win32_Process -Filter "ProcessId=$LauncherId"
        if ($launcher.ParentProcessId -eq $HarnessId) {
            $birth = Confirm-ProfileLaunch $launcher $PythonPath $LaunchAfter
            if ($birth) {
                $owned[$LauncherId] = $birth
                Save-Identities
            }
        }
    }
    if (!$owned.ContainsKey($LauncherId) -or !(Get-ExactProcess $LauncherId $owned[$LauncherId])) { return }
    $venv = Split-Path -Parent (Split-Path -Parent $PythonPath)
    $config = Join-Path $venv 'pyvenv.cfg'
    if (!(Test-Path -LiteralPath $config)) { return }
    $homeLine = @(Select-String -LiteralPath $config -Pattern '^home\s*=\s*(.+)$')
    if ($homeLine.Count -ne 1) { throw 'Cannot identify the Windows venv base interpreter.' }
    $workerPath = Join-Path $homeLine[0].Matches[0].Groups[1].Value.Trim() 'python.exe'
    foreach ($child in @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$LauncherId")) {
        $birth = Confirm-ProfileLaunch $child $workerPath $owned[$LauncherId]
        if ($birth -and (Get-ExactProcess $LauncherId $owned[$LauncherId])) {
            $owned[[int]$child.ProcessId] = $birth
        }
    }
    Save-Identities
}

if ($Action -eq 'Stop') {
    try { Capture-Worker }
    finally {
        foreach ($ownedId in @($owned.Keys | Where-Object { $_ -ne $LauncherId }) + @($LauncherId)) {
            if (!$owned.ContainsKey($ownedId)) { continue }
            $process = Get-ExactProcess $ownedId $owned[$ownedId]
            if (!$process) { continue }
            if ($ownedId -eq $LauncherId -and $process.WaitForExit(1000)) { continue }
            try { $process.Kill() }
            catch [InvalidOperationException] { if (!$process.HasExited) { throw } }
            if (!$process.WaitForExit(5000)) { throw 'An owned E2E process did not stop.' }
        }
    }
    exit 0
}

Capture-Worker
if (!$owned.ContainsKey($LauncherId)) { throw 'Could not prove the E2E launcher identity.' }
if ($Action -eq 'AssertListener') {
    $listeners = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
    if ($listeners.Count -ne 1 -or $listeners[0].LocalAddress -ne '127.0.0.1') {
        throw 'Expected exactly one owned IPv4 loopback listener.'
    }
    $ownerId = [int]$listeners[0].OwningProcess
    if (!$owned.ContainsKey($ownerId) -or !(Get-ExactProcess $ownerId $owned[$ownerId])) {
        throw 'Refusing to use a listener with unproven ownership.'
    }
}
