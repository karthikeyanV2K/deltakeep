import subprocess, sys, time
CMD = [sys.executable, "-u", "X:/Ai/data/build_big.py", "--target", "1200000000"]
for i in range(40):
    r = subprocess.run(CMD, cwd="X:/Ai")
    print(f"attempt {i}: rc={r.returncode} {time.strftime('%H:%M:%S')}", flush=True)
    if r.returncode == 0:
        print("BUILD COMPLETE", flush=True)
        break
    time.sleep(20)
else:
    print("ALL RETRIES EXHAUSTED", flush=True)
