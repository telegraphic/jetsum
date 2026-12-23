"""Run a benchmark only while no other compute job is using the GPU, and repeat it if one appears.

Usage: python benchmarks/quiet_gpu.py [--tries N] command ...

Timings on a shared GPU are meaningless while another process computes. This wrapper waits
until the other CUDA processes have gone, watches for new ones while the command runs, and
runs the command again if it was disturbed. It never touches the other processes.
"""
import argparse
import os
import subprocess
import sys
import threading
import time

IGNORE = ('gnome', 'firefox', 'ptyxis', 'nautilus', 'zed', 'Xwayland', 'xdg-desktop', 'code', 'chrome')


def is_ours(pid: int, token: str) -> bool:
    """True if a process inherited the token that this wrapper puts in the environment.

    Process groups do not work here, because profilers start their target in a new session.
    """
    try:
        with open(f'/proc/{pid}/environ', 'rb') as fh:
            return token.encode() in fh.read()
    except OSError:                                        # finished, or belongs to another user
        return not os.path.exists(f'/proc/{pid}')


def others(token: str) -> list[str]:
    """Compute processes that belong neither to the desktop nor to the benchmark."""
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,name', '--format=csv,noheader'],
                         capture_output=True, text=True).stdout
    found = []
    for line in out.splitlines():
        pid, name = (s.strip() for s in line.split(',', 1))
        if any(s in name for s in IGNORE):
            continue
        if is_ours(int(pid), token):
            continue
        found.append(f'{pid} {name}')
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--tries', type=int, default=6)
    ap.add_argument('--wait', type=float, default=1800, help='longest wait for a quiet GPU, s')
    ap.add_argument('command', nargs=argparse.REMAINDER)
    args = ap.parse_args()
    deadline = time.time() + args.wait
    token = f'JETSUM_QUIET_GPU={os.getpid()}'
    env = dict(os.environ, JETSUM_QUIET_GPU=str(os.getpid()))
    for attempt in range(args.tries):
        quiet = 0
        while quiet < 5:                                   # five clear checks in a row
            quiet = 0 if others(token) else quiet + 1
            if time.time() > deadline:
                print('quiet_gpu: gave up waiting for a quiet GPU', file=sys.stderr)
                return 75
            time.sleep(1)
        proc = subprocess.Popen(args.command, stdout=subprocess.PIPE, text=True, env=env)
        seen: list[str] = []

        def watch() -> None:
            while proc.poll() is None:
                seen.extend(others(token))
                time.sleep(0.5)
        thread = threading.Thread(target=watch)
        thread.start()
        text = proc.communicate()[0]
        thread.join()
        if not seen or proc.returncode:
            sys.stdout.write(text)
            return proc.returncode
        print(f'quiet_gpu: attempt {attempt + 1} was disturbed by {sorted(set(seen))}', file=sys.stderr)
    print('quiet_gpu: every attempt was disturbed', file=sys.stderr)
    return 75


if __name__ == '__main__':
    sys.exit(main())
