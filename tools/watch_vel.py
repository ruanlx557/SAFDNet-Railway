#!/data1/rlx/envs/conda-envs/safdnet/bin/python
"""Read-only SAFDNet VEL monitor. Run with the safdnet Python and a run directory."""
import argparse
from collections import deque
from datetime import datetime
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import time

# Import protobuf definitions without importing the PyTorch training stack.
sys.path.insert(0, str(Path(sysconfig.get_path('purelib')) / 'tensorboardX'))
from proto.event_pb2 import Event


def records(stream):
    """Retry a partially flushed TFRecord on the next refresh."""
    while True:
        start = stream.tell()
        h = stream.read(12)
        if len(h) == 12:
            size = int.from_bytes(h[:8], 'little')
            if size > 16 * 1024**2:
                raise ValueError('Unexpected scalar event size')
            data = stream.read(size)
            if len(data) == size and len(stream.read(4)) == 4:
                yield Event.FromString(data)
                continue
        stream.seek(start)
        return


def gpu_info(index):
    fields = 'index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw'
    try:
        text = subprocess.check_output(['nvidia-smi', '--query-gpu=' + fields,
                                        '--format=csv,noheader,nounits'], text=True, timeout=3)
        rows = [line.split(', ') for line in text.splitlines()]
        card = next(r for r in rows if r[0] == index)
        return rows, f'GPU {index}   {card[1]}   {card[2]:>3}%   {card[3]:>5}/{card[4]} MiB   {card[5]} C   {card[6]} W'
    except (OSError, subprocess.SubprocessError, StopIteration, IndexError):
        return [], f'GPU {index}   N/A'


def bar(key, step, total, width):
    frac = step / total
    tail = f' {step:>5}/{total:<5} {frac:>6.1%}'
    n = max(4, width - len(tail) - 10)
    used = int(n * frac)
    return f'{key:<8}[' + '#' * used + '-' * (n - used) + ']' + tail


def stamp(t):
    return datetime.fromtimestamp(t).strftime('%m-%d %H:%M:%S')


def monitor(args):
    root = args.run.resolve()
    log = root / 'console.log'
    raw = log.read_text(errors='replace')
    ep, batches = map(int, re.search(r'Train:\s+\d+/(\d+).*?\[\s*\d+/(\d+)', raw).groups())
    bs = int(re.search(r'INFO\s+batch_size\s+(\d+)', raw)[1])
    gpu = re.search(r'CUDA_VISIBLE_DEVICES=(\d+)', (root / 'command.txt').read_text())[1]
    start = datetime.strptime(re.search(r'(?m)^(.{19}).*Start training ', raw)[1], '%Y-%m-%d %H:%M:%S').timestamp()
    total = ep * batches
    history = deque(maxlen=100)
    losses, row = [], {}
    event_file, = (root / 'tensorboard').glob('events.out.tfevents.*')
    bad = None
    with event_file.open('rb') as stream:
        while True:
            for e in records(stream):
                for v in e.summary.value:
                    if not math.isfinite(v.simple_value):
                        bad = f'{v.tag} at step {e.step}'
                    if v.tag == 'train/loss':
                        row = {'step': e.step, 'loss': v.simple_value}
                    elif row and e.step == row['step'] and v.tag == 'meta_data/learning_rate':
                        row['lr'] = v.simple_value
                    elif v.tag == 'train/grad_norm' and row and e.step == row['step']:
                        if e.step != len(losses) + 1:
                            raise ValueError(f'Non-contiguous step {e.step}')
                        losses.append(row['loss'])
                        history.append((e.wall_time, row['loss'], v.simple_value, row['lr']))
                        row = {}
            now = time.time()
            raw = log.read_text(errors='replace')
            n = len(losses)
            epoch = (n - 1) // batches + 1
            batch = (n - 1) % batches + 1
            if not history:
                print('[INIT] Waiting for the first complete TensorBoard step', flush=True)
                if args.once:
                    return
                time.sleep(2)
                continue
            ts, loss, norm, lr = history[-1]
            age = max(0, int(now - ts))
            finished = '[DONE] val ' in raw
            validating = raw.rfind(' EVALUATION **') > raw.rfind('[VAL] Epoch')
            state = 'DONE' if finished else 'VAL' if validating else 'TRAIN'
            alive = not args.pid or Path(f'/proc/{args.pid}/cmdline').exists()
            if not finished and not alive:
                state = 'STOPPED'
            if bad or 'Traceback (most recent call last)' in raw:
                state = 'ERROR'
            elif age > 120 and not finished and alive:
                state = 'STALE'
            w,h = shutil.get_terminal_size((100, 30))
            w = min(152, w - 1)
            cards, status = gpu_info(gpu)
            width = min(w, 84) if w >= 128 else w
            completed = list(re.finditer(r'(?m)^(.{19}).*\[VAL\] Epoch (\d+)/', raw))
            eta = 'N/A'
            if completed and not finished and alive and age < 120:
                last = completed[-1]
                end = datetime.strptime(last[1], '%Y-%m-%d %H:%M:%S').timestamp()
                eta = stamp(start + (end - start) * ep / int(last[2]))
            span = min(batch, len(history))
            speed = (span-1)/(ts-history[-span][0]) if span>1 and ts>history[-span][0] else None
            rate = f'{speed:.2f} it/s' if speed else 'N/A'
            lines = [f'SAFDNet   VEL 6350   BS{bs}   [{state}]   {stamp(now)}',
                     '='*width,
                     bar('Total', n, total, width),
                     bar('Batch', batch, batches, width),
                     f'Epoch   {epoch:>2}/{ep}     {rate}     Est. finish   {eta}',
                     f'Loss    {loss:>8.4f}     Epoch avg   {sum(losses[-batch:])/batch:>8.4f}',
                     f'Grad    {norm:>8.4f}     LR          {lr:.4e}',
                     f'Event   {stamp(ts)}    age {age}s    PID {args.pid or "N/A"}',
                     '-'*width, status, '-'*width,
                     'VALIDATION    3D IoU 0.50    AP and Recall in %',
                     'Epoch     mAP    People AP    Rock AP    Rock R     Rock FP']
            if bad:
                lines.insert(1, f'[ERROR] Nonfinite {bad}')
            count = 3 if h >= 22 else 1
            for m in completed[-count:]:
                k = int(m[2])
                path = root / f'eval/eval_with_train/epoch_{k}/val/metrics.json'
                metrics = json.loads(path.read_text())['metrics']
                block = raw[raw.rfind(f'EPOCH {k} EVALUATION', 0, m.start()):m.start()]
                fp = re.search(r'(?m)^rock\s+0\.50\s+.*?\s+(\d+)\s*$', block)
                val = [100*metrics['VEL/'+key+'@0.50'] for key in ('mAP','people_AP','rock_AP','rock_Recall')]
                lines.append(f'{k:>5}  {val[0]:>6.2f}  {val[1]:>11.2f}  {val[2]:>9.2f}  {val[3]:>8.2f}  {fp[1] if fp else "N/A":>10}')
            if (root/'best.json').exists():
                best = json.loads((root/'best.json').read_text())
                lines.append(f'[BEST]  Epoch {best["epoch"]}    mAP@0.50  {best["score"]*100:.4f}%')
            if width < w:
                side = ['GPU STATUS', ' ID    Util     Used / Total MiB   Temp']
                for num, _, util, mem, cap, temp, power in cards:
                    side.append(f'{"*" if num == gpu else " "}{num:>2}   {util:>4}%   {mem:>6} / {cap:>5}     {temp:>3} C')
                for i, right in enumerate(side[:len(lines)]):
                    lines[i] = lines[i].ljust(width) + '  |  ' + right
            lines += ['-'*w, 'CONSOLE   latest lines']
            room = max(0, h-len(lines)-2)
            if room:
                lines += [re.sub(r'^\d{4}-\d\d-\d\d (.{8}),\d+\s+INFO\s+',r'\1  ',s)
                          for s in raw.splitlines()[-room:]]
            footer = 'Refresh 2s   |   tmux: Ctrl-b d detach, Ctrl-b n next window' if args.tmux else 'Refresh 2s   |   Ctrl-C exits this viewer only'
            if finished or not alive:
                footer = 'Final snapshot   |   Viewer stopped'
            view = lines[:max(1,h-2)]+[footer]
            if args.once:
                print('\n'.join(view[:-1]))
                return
            print('\033[H' + '\r\n'.join(s[:w]+'\033[K' for s in view) + '\033[J',end='',flush=True)
            if finished or not alive:
                return
            time.sleep(2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--pid',type=int)
    parser.add_argument('--tmux',action='store_true')
    parser.add_argument('--once',action='store_true')
    args = parser.parse_args()
    args.once |= not sys.stdout.isatty()
    try:
        monitor(args)
    except KeyboardInterrupt:
        pass

