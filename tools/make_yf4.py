"""Convert a 3D .cube file (17/33/65) into a .YF4 file for Z30 Photo LUT.

Example:
    python tools/make_yf4.py input.cube output/Z30/LUT/LUT1.YF4
    python tools/make_yf4.py input.cube output/Z30/LUT/LUT02.YF4 --lut20
    python tools/make_yf4.py input.cube output/Z30/LUT/LUT03.YF4 --direct-isp --refine
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from z30_extensions.host.photo_lut import build_rgb65_isp_yf4_from_cube_text, build_yf4_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cube', type=Path, help='Input .cube file (17^3, 33^3, or 65^3)')
    parser.add_argument('output', type=Path, help='Output .YF4 file (e.g. LUT1.YF4)')
    parser.add_argument('--title', default=None, help='Optional ASCII title stored in header')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--lut20', action='store_true', help='Experimental 20 MiB NU20 table (requires matching firmware)')
    mode.add_argument('--direct-isp', action='store_true',
                        help='Build a 1 KiB EXPEED 6 Direct-ISP RGB65 .YF4 instead of a 64 MiB 3D LUT')
    parser.add_argument('--refine', action='store_true', help='Refine the Direct ISP hue sectors offline')
    parser.add_argument('--refine-rgb', action='store_true',
                        help='Also refine quantized RGB65 curves after the hue sectors (Direct ISP only)')
    args = parser.parse_args()
    if args.refine_rgb:
        args.refine = True
    if args.refine and not args.direct_isp:
        parser.error('--refine requires --direct-isp')
    if args.lut20 or args.refine:
        if args.lut20:
            from z30_extensions.host.lut20 import build
        else:
            from z30_extensions.host.isp_refine import build
        options = {'curves': True} if args.refine_rgb else {}
        info = build(args.cube.read_text(encoding='utf-8-sig'), args.output, title=args.title, source=args.cube.name,
                     **options)
    elif args.direct_isp:
        text = args.cube.read_text(encoding='utf-8')
        info = build_rgb65_isp_yf4_from_cube_text(text, args.output, title=args.title, source=args.cube.name)
    else:
        info = build_yf4_file(args.cube, args.output, title=args.title)
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
