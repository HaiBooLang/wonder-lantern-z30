"""Break down the last large-image counters in each controlled 8-row JPEG LUT dump.

Run alongside V7 check_lut_goal.py. Supply overlapping snapshots in capture order.
Example: python strip_budget.py first.txt second.txt --warm-series --target-ms 499
Only one main image per snapshot has strip counters. Other graded shots stay in
check_lut_goal's summary. Residuals include scheduling and measurement overhead.
Stage times can include preemption. The two tasks overlap, so never add their
times to estimate wall time. Exit codes and --warm-series match check_lut_goal.
"""
import argparse
import re
import sys
from pathlib import Path
import check_lut_goal as goal

RUNNER = re.compile(r'last large image \((direct|strip buffer|WBWA alias|native WBWA)\), '
                    r'runner (\d+) ms including setup and teardown, par_for (\d+) ms')
CORE = re.compile(r'last main image, core (caller|worker): (\d+) strips, copy in (\d+) ms, '
                  + ''.join(rf'stage {n} (\d+) ms, ' for n in range(4)) + r'copy out (\d+) ms')


def budget(text):
    history, shots, _, _, _ = goal.parse(text)
    n, _, _, _, _, _, _, peer = history[-1]
    _, fused = goal.unique(shots[-1][1], 'main', 'fused strips')
    stamp = RUNNER.findall(text)
    cores = CORE.findall(text)
    if len(stamp) != 1 or len(cores) != 2 or {row[0] for row in cores} != {'caller', 'worker'}:
        raise ValueError(f'#{n}: need one runner and both last-main records')
    mode, runner, parallel = stamp[0]
    runner, parallel = int(runner), int(parallel)
    if not (0 < parallel <= runner <= fused and fused - runner <= 2):
        raise ValueError(f'#{n}: stale or inconsistent runner')
    counts, totals, detail = {}, {}, []
    for who, *fields in sorted(cores):
        count, copy_in, lut, s1, s2, s3, copy_out = map(int, fields)
        total = copy_in + lut + copy_out
        if s1 or s2 or s3 or total > parallel or (not count and total):
            raise ValueError(f'#{n}: mixed effects or inconsistent {who} counters')
        counts[who], totals[who] = count, total
        avg = f'{total / count:.3f}' if count else '-'
        detail.append(f'{who}={count} strips {total} ms ({copy_in}+{lut}+{copy_out}), {avg} ms/strip')
    if sum(counts.values()) != 3712 // 8 or min(255, counts['worker']) != peer:
        raise ValueError(f'#{n}: expected 464 strips and matching worker history')
    residual = parallel - max(totals.values())
    line = (f'#{n} {mode}: fused={fused} runner={runner} par_for={parallel} '
            f'runner_minus_par={runner - parallel} par_minus_max_task={residual} ms')
    return n, ' | '.join([line] + detail)


def report(texts, warm_series=False, target_ms=500):
    code, summary = goal.report_many(texts, warm_series, target_ms)
    if code == 2:
        return code, summary
    seen = {}
    for text in texts:
        n, line = budget(text)
        if seen.setdefault(n, line) != line:
            raise ValueError(f'#{n}: conflicting diagnostics')
    return code, '\n'.join([*seen.values(), summary.splitlines()[-1]])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dump', nargs='+', type=Path)
    p.add_argument('--warm-series', action='store_true', help='attest uninterrupted JPEG LUT-only hot series')
    p.add_argument('--target-ms', type=int, default=500, help='inclusive limit, use 499 for strictly below 500 ms')
    args = p.parse_args()
    if args.target_ms <= 0:
        p.error('target must be positive')
    try:
        code, text = report([goal.decode_dump(path.read_bytes()) for path in args.dump], args.warm_series, args.target_ms)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(text)
    return code


if __name__ == '__main__':
    sys.exit(main())
