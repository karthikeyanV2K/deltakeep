# V2-BIG orchestrator: wait for corpus build -> auto-start training.
# build_big.py sets big.progress {"done":1}; loop.py resumes from step_3050
# and trains the 12x-token curriculum overnight, thermally paced.
$log = "X:\Ai\logs\v2big.log"
function Log($m) { "$(Get-Date -Format 'HH:mm:ss') $m" | Tee-Object -FilePath $log -Append }

Log "V2-BIG orchestrator: waiting for corpus banked..."
while ($true) {
    $raw = Get-Content X:\Ai\data\mmap\big.progress -EA SilentlyContinue
    if ($raw -match 'done') { Log "corpus banked."; break }
    Start-Sleep -Seconds 60
}

$tokens = ([System.Text.RegularExpressions.Regex]::Match(
    (Get-Content X:\Ai\data\mmap\big.progress -Raw), "n_tok': (\d+)")).Groups[1].Value
Log "corpus: $tokens tokens -> launching training"
$gb = [math]::Round((Get-Item X:\Ai\data\mmap\train_u16.bin).Length / 1GB, 2)
Log "raw bin size (may be stale metadata): $gb GB"

# train: resume from ckpt 3050, target 36610 total steps (~1.09B more tokens)
Start-Process py -ArgumentList "-3.13","-u","X:\Ai\train\loop.py","--steps","36610","--ckpt-on","--tmax","83","--tresume","74" `
    -WindowStyle Hidden -RedirectStandardOutput X:\Ai\logs\v2big_train.out
Log "train launched (continue from step 3050 -> 36610, grad-ckpt on, thermal 83/74)"
