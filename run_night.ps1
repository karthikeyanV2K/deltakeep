# RUN-NIGHT master: build 100M -> hybrid 3050 steps -> baseline 3050 steps -> full fight
# Retry loop: crash/OOM/Windows-Update => auto-resume from ckpt@500, nothing lost.
# Log: X:\Ai\logs\night.log   (watch: Get-Content X:\Ai\logs\night.log -Wait -Tail 5)
$ErrorActionPreference = "Continue"
$night = "X:\Ai\logs\night.log"
New-Item -ItemType Directory -Force -Path "X:\Ai\logs" | Out-Null

function L($msg) {
  $line = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
  $line | Tee-Object -FilePath $night -Append
}

function Latest-Step($dir) {
  $m = Get-ChildItem -Path $dir -Filter "step_*.pt" -ErrorAction SilentlyContinue |
    ForEach-Object { [int]($_.BaseName -replace "step_", "") } |
    Measure-Object -Maximum
  if ($m.Maximum) { [int]$m.Maximum } else { 0 }
}

function Run-Step($desc, $cmd, $ckptDir, $target) {
  L "STEP: $desc"
  $fails = 0
  while ($true) {
    $s = Latest-Step $ckptDir
    if ($s -ge $target) { L "  done: step $s >= $target"; return $true }
    L "  run from step $s (fail streak $fails)"
    $before = $s
    Invoke-Expression $cmd *>> $night
    $after = Latest-Step $ckptDir
    if ($after -ge $target) { L "  done: step $after >= $target"; return $true }
    if ($after -le $before) {
      $fails++
      if ($fails -ge 12) { L "  GIVING UP after 12 failed runs (no ckpt progress)"; return $false }
      Start-Sleep -Seconds 60
    } else {
      $fails = 0
      Start-Sleep -Seconds 5
    }
  }
}

L "=== RUN-NIGHT START (target: 3050 + 3050 opt steps = 100M tok each, then full fight) ==="

$bin = "X:\Ai\data\mmap\train_u16.bin"
if ((Test-Path $bin) -and ((Get-Item $bin).Length -ge 190MB)) {
  L "DATA: already built ($([math]::Round((Get-Item $bin).Length/1MB,1)) MB), skipping"
} else {
  L "DATA: building 100M tokens (TinyStories download + stdlib python)..."
  py -3.13 -u "X:\Ai\data\build_real.py" --max-tokens 100000000 *>> $night
  if ((Test-Path $bin) -and ((Get-Item $bin).Length -ge 190MB)) {
    L "DATA: OK ($([math]::Round((Get-Item $bin).Length/1MB,1)) MB)"
  } else {
    L "DATA: FAILED - aborting night (network? rerun later)"
    exit 1
  }
}

$ok1 = Run-Step "HYBRID train 3050 steps (batch2, ~5.9h @ 4677 tok/s)" `
  "py -3.13 -u `"X:\Ai\train\loop.py`" --steps 3050" `
  "X:\Ai\train\ckpts" 3050
$ok2 = Run-Step "BASELINE train 3050 steps (batch4, ~3.2h @ 8771 tok/s)" `
  "py -3.13 -u `"X:\Ai\eval\baseline.py`" --steps 3050 --batch 4" `
  "X:\Ai\eval\ckpts_baseline" 3050

if ($ok1 -and $ok2) {
  L "FIGHT: full fair fight (1M stream, 256 gen)..."
  py -3.13 -u "X:\Ai\eval\fight.py" *>> $night
  L "=== RUN-NIGHT COMPLETE ==="
} else {
  L "=== RUN-NIGHT INCOMPLETE (check log) ==="
}
