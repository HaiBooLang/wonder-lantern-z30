"""Compare marked JPEG-only full table LUT runs from read_lut_times.py.

Example: python compare_lut_runs.py --warm-series --run a1.txt a2.txt --run b1.txt b2.txt --paired
Each --run is a separate build profile and one continuous series, in capture
order. Keep complete raw slots, start with 2-4 pictures, add 1-3 per read.
--warm-series confirms LUT-only JPEG and no reloads after the first shot.
--paired additionally confirms the SAME LUT contents, camera settings, and
one-to-one scene order including warmup. Logs cannot establish scene identity.
Only the main fused strips are graded. Default <500 ms. Exit 1 if any run
misses, 2 if inconclusive. The timeline ends before final encoding/card I/O.
"""
import argparse
import csv
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median
import check_lut_goal as goal

SITES = ('main', 'preview A', 'preview B', 'preview C')
METRICS = ('main', 'A', 'B', 'C', 'ABC', 'main+ABC', 'lut_calls', 'nonfused', 'gaps', 'span')


def breakdown(shot):
    """Partition into fused, remaining LUT hook work, and time outside the hooks."""
    span, events = shot
    calls = [goal.unique(events, site, 'photo LUT') for site in SITES]
    main, a, b, c = (goal.unique(events, site, 'fused strips')[1] for site in SITES)
    if any(x[0] > y[0] for x, y in zip(events, events[1:])):
        raise ValueError('events out of order')
    fused = main + a + b + c
    inclusive = sum(ms for _, ms in calls)
    return (main, a, b, c, a+b+c, fused, inclusive, inclusive-fused, span-inclusive, span)


def series(texts, target=499):
    # Delegate all eligibility, ring consistency and cold/reload checks to the per-run verifier.
    code, msg = goal.report_many(texts, warm_series=True, target_ms=target)
    if code == 2:
        raise ValueError(msg.splitlines()[-1])
    seen = {}
    for text in texts:
        history, shots, raw, runs, _ = goal.parse(text)
        goal.raw_starts(raw, shots)
        last = history[-1][0]
        if (len(history) != min(8, last) or len(shots) != min(4, last) or not runs
                or 'Pipeline: active 0x0,' not in text):
            raise ValueError('need complete marked dumps including history and diagnostics')
        for row, shot in zip(history[-len(shots):], shots):
            n, meta, _, _, _, _, _, peer = row
            if n in seen:
                continue
            profile, _, caller, worker, _, _ = runs[n]
            # 255 means saturated, so only smaller counts prove the caller ran.
            if peer > 255 or (worker == 'none') != (peer == 0) or (peer < 255 and caller == 'none'):
                raise ValueError(f'#{n}: path markers disagree with worker strip count')
            seen[n] = (n, f'{caller}/{worker}', breakdown(shot))
    first, *warm = seen.values()
    return profile, meta[0], first[0], warm


def stats(rows):
    for name, column in zip(METRICS, zip(*rows)):
        values = sorted(column)
        yield name, median(values), values[math.ceil(.95 * len(values))-1], values[-1]


def compare(groups, paired=False, target=499, samples=False):
    if target < 1 or not groups:
        raise ValueError('need a positive target and at least one series')
    kinds = {text.lstrip().startswith('SYNTHETIC') for texts in groups for text in texts}
    if len(kinds) != 1:
        raise ValueError('need dumps of a single kind; do not mix synthetic and unmarked inputs')
    synthetic = kinds.pop()
    entries = [series(texts, target) for texts in groups]
    if len({row[0] for row in entries}) != len(entries):
        raise ValueError('supply separate, distinct profiles')
    if len({row[1] for row in entries}) != 1:
        raise ValueError('different LUT slots')
    baseline, _, _, reference = entries[0]
    if paired and (len(entries) < 2 or any(len(warm) != len(reference) for _, _, _, warm in entries)):
        raise ValueError('paired runs require two or more complete, equal-length series')

    out, missed = [], False
    if samples:
        out.append(('profile', 'slot', 'main_history_id', 'main_caller/worker', *METRICS))
    for profile, slot, warmup, warm in entries:
        rows = [data for _, _, data in warm]
        hits = sum(r[0] <= target for r in rows)
        missed |= hits < len(warm)
        if samples:
            out.extend((profile, slot, n, path, *data) for n, path, data in warm)
            continue
        paths = ', '.join(f'{p}={v}' for p, v in sorted(Counter(p for _, p, _ in warm).items()))
        out.append(f'{profile} slot={slot} excluded=#{warmup} main<={target} ms {hits}/{len(warm)} '
                   f'main paths {paths}')
        slowest = max(warm, key=lambda item: item[2][0])
        out.append(f'  Slowest main #{slowest[0]} {slowest[2][0]} ms {slowest[1]}')
        for path in sorted({p for _, p, _ in warm}):
            cases = [r[0] for _, p, r in warm if p == path]
            if len(cases) < len(warm):
                out.append(f'  {path} main median={median(cases):g} max={max(cases)} ms')
        out.append('  ms              median     p95     max')
        out.extend(f'  {key:14} {mid:7g} {tail:7} {high:7}' for key, mid, tail, high in stats(rows))
        if paired and profile != baseline:
            delta = [tuple(x-y for x, y in zip(new, old)) for new, (_, _, old) in zip(rows, reference)]
            out.append(f'  Paired {profile} minus {baseline}, median ms, negative is faster')
            out.append('  ' + ' '.join(f'{key}={mid:+g}' for key, mid, _, _ in stats(delta)))
            win = sum(d[0] < 0 for d in delta)
            tie = sum(d[0] == 0 for d in delta)
            out.append(f'  Main faster={win} equal={tie} slower={len(delta)-win-tie}')
    if synthetic:
        if samples:
            out = [(*row, 'source' if i == 0 else 'SYNTHETIC') for i, row in enumerate(out)]
        else:
            out[0] = 'SYNTHETIC. Not camera measurements.\n' + out[0]
    return int(missed), out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', action='append', nargs='+', type=Path, required=True, metavar='FILE')
    p.add_argument('--warm-series', action='store_true', required=True, help='confirm controlled capture')
    p.add_argument('--paired', action='store_true', help='attest same LUT file and same scene sequence')
    p.add_argument('--target-ms', type=int, default=499, help='inclusive main threshold, default 499')
    p.add_argument('--csv', action='store_true', help='print the individual warm rows instead of summaries')
    args = p.parse_args()
    try:
        groups = [[goal.decode_dump(path.read_bytes()) for path in files] for files in args.run]
        code, rows = compare(groups, args.paired, args.target_ms, args.csv)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    if args.csv:
        csv.writer(sys.stdout, lineterminator='\n').writerows(rows)
    else:
        print('\n'.join(rows))
    return code


if __name__ == '__main__':
    sys.exit(main())
