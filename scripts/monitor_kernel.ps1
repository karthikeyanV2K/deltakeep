param(
  [string]$Kernel = 'karthikeyanv2k/corpus-v3-python',
  [string]$Alias = 'main',
  [int]$Interval = 30,
  [string]$Log = 'X:\ai\Temp\deltakeep\runs\kernel_monitor.log',
  [string]$DatasetMatch = 'corpus-v3-python-data'
)
# READ-ONLY Kaggle kernel monitor. Polls kernels status until a terminal
# state, logs every cycle, then checks for the produced -data dataset.
# Pushes NOTHING. Uses scripts\kag.py (KAGGLE_API_TOKEN=path, no CONFIG_DIR).
$ErrorActionPreference = 'Continue'
$kag = 'X:\ai\Temp\deltakeep\scripts\kag.py'
function Emit($m) {
  $line = "{0} {1}" -f (Get-Date -Format s), $m
  $line | Tee-Object -FilePath $Log -Append
  Write-Output $line
}
Emit "monitor start kernel=$Kernel alias=$Alias interval=${Interval}s"
$state = '?'
while ($true) {
  $out = (python $kag $Alias kernels status $Kernel 2>&1 | Out-String)
  if ($out -match 'KernelWorkerStatus\.(\w+)') { $state = $Matches[1] } else { $state = '?' }
  Emit "status=$state"
  if ($state -in @('COMPLETE','ERROR','CANCELLED','TIMEOUT','FAILED')) { break }
  Start-Sleep -Seconds $Interval
}
Emit "terminal state=$state"
$ds = (python $kag $Alias datasets list -m -v --page-size 100 2>$null | Out-String)
$hit = ($ds -match [regex]::Escape($DatasetMatch))
Emit "dataset '$DatasetMatch' present=$hit"
Emit "monitor done state=$state dataset=$hit"
