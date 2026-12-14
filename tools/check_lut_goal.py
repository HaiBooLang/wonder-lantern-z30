"""Check 5568x3712, 100% table/1 main fused strips from read_lut_times.py.

Usage: python check_lut_goal.py a.txt [b.txt ...] [--warm-series] [--target-ms 500]
Use - for stdin. Supply complete dumps from ONE uninterrupted JPEG series in
capture order. Shoot 2-4 pictures first, then at most 3 more between USB reads.
The four-shot timelines must overlap. Keep the raw slots at the end of each dump.

--warm-series attests that only LUT was enabled and the table remained resident
after the first displayed picture, with no slot changes, reloads or power cycle.
No log has a boot ID. Load includes page validation, so an unmarked dump
requires operator knowledge. New LUT run markers must agree with the protocol.
Without this flag only display timings. Exclude the first picture ONCE.
Exit 0: every measured warm main <= target. 1: a measured miss. 2: inconclusive.
Timeline span excludes final JPEG encoding and card writes.
"""
import argparse
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

HISTORY = re.compile(
    r'#(\d+)\s+LUT\s+(\d+)\s+(\d+x\d+)\s+(\d+)%\s+(\S+):\s+'
    r'total\s+(\d+) ms = load (\d+) \+ pre-cache (\d+) \+ kernel (\d+) '
    r'\+ post-cache (\d+); worker (\d+) strips')
SHOT = re.compile(r'Shot (\d+): (\d+) ms from the first effect to the last one done,')
EVENT = re.compile(
    r'\+\s*(\d+) ms\s+(main|NEF full-size|preview [ABC]|other)\s+'
    r'(skin soften|soft focus|photo LUT|film grain|fused strips)\s+(\d+) ms'
    r'(?:\s+\(call (\d+) ms incl\. the later effects\))?')
RUN = re.compile(
    r'LUT run #(\d+) profile=([a-z0-9]+) cache=(warm|cold) caller=(none|vector|scalar|mixed) '
    r'worker=(none|vector|scalar|mixed) timeout=([01]) core1=([01])')
RAW = re.compile(r'shot slot (\d+): start (\d+) count (\d+):\s*(.*)')
SITES = ('main', 'NEF full-size', 'preview A', 'preview B', 'preview C', '', '', 'other')
EFFECTS = ('skin soften', 'soft focus', 'photo LUT', 'film grain', 'fused strips')


def parse(text):
    history, shots, raw, runs, problems = [], [], {}, {}, []
    for line in map(str.strip, text.splitlines()):
        if line.startswith('#'):
            m = HISTORY.fullmatch(line)
            if not m:
                raise ValueError('bad history row')
            n, slot, size, strength, layout, *numbers = m.groups()
            total, load, pre, kernel, post, worker = map(int, numbers)
            if total != load + pre + kernel + post:
                raise ValueError('history segments do not sum to total')
            history.append((int(n), (slot, size, strength, layout), total, load, pre, kernel, post, worker))
        elif line.startswith('LUT run'):
            m = RUN.fullmatch(line)
            if not m or int(m[1]) in runs:
                raise ValueError('bad or duplicate LUT run marker')
            runs[int(m[1])] = m.groups()[1:]
        elif line.startswith('Shot '):
            m = SHOT.match(line)
            if not m or int(m[1]) != len(shots) + 1:
                raise ValueError('expected one ordered timeline')
            shots.append((int(m[2]), []))
        elif line.startswith('+'):
            m = EVENT.fullmatch(line)
            if not m or not shots:
                raise ValueError('bad timeline event')
            off, site, effect, own, call = m.groups()
            shots[-1][1].append((int(off), site, effect, int(call or own)))
        elif line.startswith('shot slot '):
            m = RAW.fullmatch(line)
            if not m or int(m[1]) in raw:
                raise ValueError('bad raw timeline slot')
            raw[int(m[1])] = (int(m[2]), int(m[3]), m[4])
        elif line.startswith('Last photo:') or (line.startswith('Pipeline: active ')
                                                and not line.startswith('Pipeline: active 0x0,')):
            problems.append(line.split(',')[0])
        elif line.startswith('Pipeline:') and re.search(r'\bresult 0x[89a-f][0-9a-f]{7}\b', line):
            problems.append('pipeline worker timeout')
        elif line.startswith('par_for job:') and ' busy 0 ' not in line:
            problems.append('worker still busy')
    if not history or len(history) > 8 or not 1 <= len(shots) <= 4:
        raise ValueError('need one dump with 1-4 shots and 1-8 history rows')
    if runs and set(runs) != {row[0] for row in history}:
        problems.append('LUT run markers do not cover the history')
    return history, shots, raw, runs, problems


def raw_starts(raw, shots):
    """Match physical ring slots to chronological pretty output; reject wraps."""
    used = sorted(row for row in raw.values() if row[1])
    if set(raw) != set(range(4)) or len(used) != len(shots):
        raise ValueError('need all four raw slots, including unused ones')
    end = -1
    for (start, count, data), (span, events) in zip(used, shots):
        expected = ' '.join(f'[{SITES.index(s)}/{EFFECTS.index(e)}/+{t}/{ms}]' for t, s, e, ms in events)
        if count != len(events) or count > 20 or data != expected:
            raise ValueError('raw events disagree with timeline')
        if start < end or start + span >= 2**32:
            raise ValueError('clock reset, wrap or overlapping shots')
        end = start + span
    return [start for start, _, _ in used]


def unique(events, site, effect):
    matches = [(off, ms) for off, s, e, ms in events if (s, e) == (site, effect)]
    return matches[0] if len(matches) == 1 else (None, None)


def measure(shot, row, label):
    span, events = shot
    n, meta, total, load, pre, kernel, post, worker = row
    problems = []
    # A disabled hook can still be logged with 0 ms. Nonzero work, even if
    # rounded up by the clock, makes a LUT-only measurement ambiguous.
    if any(site in ('NEF full-size', 'other') or (e not in ('photo LUT', 'fused strips') and ms)
           for _, site, e, ms in events):
        problems.append('mixed effects or non-JPEG timeline')
    if not events or events[0][0] != 0 or max(t + ms for t, _, _, ms in events) != span:
        problems.append('incomplete timeline')
    # LUT and fused calls nest within a site, never across different
    # JPEG images. The full call spans must not overlap each other.
    calls = [(t, t + ms, site) for t, site, effect, ms in events if effect == 'photo LUT']
    if calls and (calls[0][2] != 'main' or any(a[1] > b[0] for a, b in zip(calls, calls[1:]))):
        problems.append('overlapping LUT calls or main not first')
    fused = []
    for site in ('main', 'preview A', 'preview B', 'preview C'):
        off, ms = unique(events, site, 'fused strips')
        start, call = unique(events, site, 'photo LUT')
        fused.append(ms)
        if not ms or not call or not start <= off <= off + ms <= start + call:
            problems.append(f'missing, duplicate or incomplete {site} LUT/fused call')
        elif site == 'main' and not (0 <= call - total <= 2 and ms <= kernel
                                     and start + load + pre <= off and off + ms + post <= start + call):
            problems.append('history/timeline mismatch')
    main, *preview = fused
    abc = sum(preview) if all(preview) else None
    combined = main + abc if main and abc else None
    line = (f'{label}: main={main or "?"} previews_ABC={abc or "?"} '
            f'main+ABC={combined or "?"} timeline_span={span} ms'
            f' | candidate #{n} slot={meta[0]} load={load} kernel={kernel} total={total} ms')
    return main, line, [f'{label}: {msg}' for msg in problems]


def report_many(texts, warm_series=False, target_ms=500):
    """Join snapshots only at identical overlapping #, timestamp and events."""
    seen, samples, problems = {}, {}, []
    previous = slot = profile = marked = None
    paths = Counter()
    multi = len(texts) > 1
    for batch, text in enumerate(texts, 1):
        history, shots, raw, runs, warnings = parse(text)
        if marked is None:
            marked = bool(runs)
        elif marked != bool(runs):
            problems.append('cannot mix marked and legacy dumps')
        problems.extend(warnings)
        hi = history[-1][0]
        recent = history[-len(shots):]
        if len(recent) < len(shots) or len(shots) < 2:
            problems.append('need at least two shots and matching history')
            continue
        if multi and (len(history) != min(8, hi) or len(shots) != min(4, hi)
                      or 'Pipeline: active 0x0,' not in text):
            problems.append('incomplete history, timeline or diagnostics')
        require_raw = multi or raw or 'Timeline raw' in text
        starts = raw_starts(raw, shots) if require_raw else [None] * len(shots)
        if previous is not None and not recent[0][0] <= previous <= hi:
            problems.append(f'batch {batch}: missing overlap, restart or reversed order')
        previous = hi
        for i, row in enumerate(reversed(history)):
            n = row[0]
            record = (row, runs.get(n))
            if n != hi - i or n < 1 or seen.setdefault(n, record) != record:
                problems.append(f'batch {batch}: history gap or conflict at #{n}')
        for k, (row, shot, start) in enumerate(zip(recent, shots, starts), 1):
            n, meta = row[:2]
            slot = slot or meta[0]
            if slot == '0' or meta != (slot, '5568x3712', '100', 'table/1'):
                problems.append(f'#{n}: expected same slot, 5568x3712 100% table/1')
            if n in samples:
                if samples[n][:2] != (start, shot):
                    problems.append(f'#{n}: conflicting clock or events, possible restart')
                continue
            label = f'Batch {batch} Shot {k}' if multi else f'Shot {k}'
            main, line, errors = measure(shot, row, label)
            if n in runs:
                variant, cache, caller, worker, timeout, core1 = runs[n]
                profile = profile or variant
                line += f' | profile={variant} cache={cache} caller={caller} worker={worker}'
                if profile != variant:
                    problems.append(f'#{n}: profile changed')
                if timeout == '1' or core1 == '1':
                    problems.append(f'#{n}: timeout={timeout} core1={core1}')
                if samples:
                    if cache != 'warm':
                        problems.append(f'#{n}: table reloaded')
                    paths[f'{caller}/{worker}'] += 1
            problems.extend(errors)
            samples[n] = (start, shot, main, line)
    if not warm_series:
        problems.append('confirm the controlled JPEG LUT-only series with --warm-series' if marked
                        else 'cache state unknown; load time cannot prove residency')
    lines = [s[3] for s in samples.values()]
    if problems or len(lines) < 2:
        return 2, '\n'.join(lines + ['INCONCLUSIVE: ' + '; '.join(problems or ['no samples'])])
    values = [s[2] for s in samples.values()][1:]
    lines[0] += ' | excluded (warmup)'
    for i, value in enumerate(values, 1):
        lines[i] += ' | ' + ('PASS' if value <= target_ms else 'MISS')
    if paths:
        lines.append('Warm paths (caller/worker): ' + ', '.join(f'{k}={v}' for k, v in sorted(paths.items())))
    hits = sum(v <= target_ms for v in values)
    lines.append(f'Controlled warm main fused strips: n={len(values)} <= {target_ms} ms: {hits}/{len(values)} '
                 f'median={statistics.median(values):g} p95={sorted(values)[math.ceil(.95 * len(values)) - 1]} '
                 f'max={max(values)} ms (observed only)')
    return int(hits < len(values)), '\n'.join(lines)


def report(text, warm_series=False, target_ms=500):
    return report_many([text], warm_series, target_ms)


def decode_dump(data):
    """Accept Windows PowerShell UTF-16 redirection and UTF-8 with or without BOM."""
    return data.decode('utf-16' if data.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dump', nargs='+', help='text files in capture order, or - for stdin')
    p.add_argument('--warm-series', action='store_true', help='attest to the controlled capture protocol above')
    p.add_argument('--target-ms', type=int, default=500)
    args = p.parse_args()
    if args.target_ms <= 0:
        p.error('target must be positive')
    try:
        texts = [decode_dump(sys.stdin.buffer.read() if f == '-' else Path(f).read_bytes()) for f in args.dump]
        code, result = report_many(texts, args.warm_series, args.target_ms)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(result)
    return code


if __name__ == '__main__':
    sys.exit(main())
