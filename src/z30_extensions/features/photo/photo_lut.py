# SPDX-License-Identifier: LicenseRef-Wonder-Lantern-Community
# Copyright (c) 2026 Wonder Lantern Z30 contributors
"""Direct-capture Photo LUT on Z30 before the stock JPEG encoder (0x10096EE6).

Ports the 64 MiB pre-expanded YUV 3D LUT (.YF4) lookup architecture from
WonderLantern Z6-Testflight onto Z30's verified pre-JPEG encode gateway:
  - Runs BEFORE film-grain and date-stamp when combined on 0x10096EE6.
  - Allocates one reusable 64/20 MiB or reduced table buffer from the image pool
    (0x100CC512) and streams A:\\Z30\\LUT\\LUT1..4.YF4 in 256 KiB chunks.
  - Hooks stock pool deactivation 0x100CC710 to automatically release the
    table lease before mode switches (Photo <-> Video <-> Playback) so
    teardown never blocks and stale pool pointers are never dereferenced.
  - Supports both NV16 (fmt=1, 4:2:2) and NV12 (fmt=2, 4:2:0) planes with
    ATS1CPW page validation and cacheable/non-cacheable row maintenance.
"""
import os
import re

from ...assembly import assemble, constant as c, invoke as n, jump
from ...host import lut20
from ...host.photo_lut import (
    HSL_FLAG_VALID,
    HSL_MAGIC,
    LUT_NAME_BYTES,
    LUT_SLOTS,
    MIPU_BLOCK_BYTES,
    MIPU_BLOCK_OFFSET,
    MIPU_EXT_TOTAL_BYTES,
    MIPU_FLAG_DIRECT_ISP,
    MIPU_FLAG_RGB65,
    MIPU_FLAG_VALID,
    MIPU_MAGIC,
    MIPU_TOTAL_BYTES,
    RGB65_BLOCK_BYTES,
    RGB65_FILE_BYTES,
    RGB65_FLAG_VALID,
    RGB65_MAGIC,
    YF4_FILE_BYTES,
    YF4_HEADER_BYTES,
    YF4_MAGIC,
    YF4_PAYLOAD_BYTES,
    YF4_RGB65_FILE_BYTES,
)
from . import date_stamp, encode_timing, parallel, pipeline, photo_lut_hud as hud_art, photo_lut_popup as popup_art

# Stock Z30 C 1.20 addresses
MS_CLOCK = 0xC18EB098
RTOS_SLEEP = 0x1021994A      # dly_tsk(ms) used inside stock capture task (0x1009FA04)
CACHE_CLEAN_INVALIDATE = 0x10204B7C
CACHE_CLEAN = 0x10204B0C
FS_OPEN = 0x102C89C4
FS_READ = 0x102C8A3A
FS_SEEK = 0x102C8A98
FS_CLOSE = 0x102C89EE

# Stock Z30 C 1.20 image-pool manager (0x8A600000..0xBF2FFFFF)
POOL_INACTIVE = 0x100CC4F2   # (pool_idx) -> 0 if active
POOL_ALLOC = 0x100CC512      # (owner, pool_idx, bytes) -> wrapper* (wrapper[1] -> {base, bytes})
POOL_FREE = 0x100CC588       # (wrapper*, pool_idx) -> rc
POOL_AVAIL = 0x100CC63C      # (pool_idx, bytes) -> free contiguous count
POOL_IS_EMPTY = 0x100CC704
POOL_IS_EMPTY_EXPECTED = bytes.fromhex('0446284600f0b6f8')
POOL_IS_EMPTY_RESUME = POOL_IS_EMPTY + len(POOL_IS_EMPTY_EXPECTED)
POOL_TEARDOWN = 0x100CC710
POOL_TEARDOWN_EXPECTED = bytes.fromhex('70b50124064600f0bbf8')
POOL_TEARDOWN_RESUME = POOL_TEARDOWN + len(POOL_TEARDOWN_EXPECTED)
POOL_OWNER_TAG = 0           # Match stock 0x10140ECC (owner=0, never an unmapped tag)
POOL_DRAM_LO = 0x8A600000
POOL_DRAM_HI = 0xBF300000
POOL_CANDIDATES = (0x10, 0x00, 0x11, 0x2C)
LOAD_CHUNK = 0x40000         # 256 KiB (< 0x45000 stock line-maintenance threshold)
# Table sizes tried in turn: the full 64 MiB table, then with the low 1 or 2 bits of Cb and Cr
# dropped (16 MiB, 4 MiB). RAW+JPEG and other memory-hungry modes can leave no 64 MiB block in
# any image pool; the smaller tables still apply the LUT (chroma input step 2 or 4 of 256).
# A reduced table is read one Cr plane (256 KiB) at a time into a staging chunk after it.
TABLE_SHIFTS = (0, 1, 2)
NU20 = 3  # ST_SHIFT sentinel. Never pass to the uniform tier allocator.
MIN_TABLE_SHIFT = 0          # 1 skips the 64 MiB tier (16 MiB table first): a test switch
# Native Picture Control property nudge: toggling 0x0526 (eDSID_Setting_PictureControl) to an
# adjacent valid value (1=Standard / 2=Neutral) and back with a 40ms gap makes Nikon's own
# live-view loop rebuild fresh CMAT + TONE_LUT + Y2C_GAIN and pass them through our MIPU hook.
LV_REFRESH, LV_SETTINGS, LV_COMMIT = 0x100AA664, 0xC23469BC, 0x100AA6CE
PROP_GET, PROP_SET = 0x10465984, 0x10465990
PICTURE_CONTROL_KEY = 0x0526
BOOT_BYTES = 640

# OpenVG live-view overlay constants (identical to ready_banner.py — zero flicker!).
VG_IMAGE = 0x10477C9C
VG_RECT = 0x1047743C
VG_GETI, VG_SETI = 0x1050A47C, 0x1050A406
VG_BLEND, VG_BLEND_SRC = 0x1104, 0x2000
VG_TARGET, VG_OSD_TARGET = 0xC1808758, 2
VG_VIEW_KIND = 0xC18292AC
VG_UI_PHASE = 0xC181F6FC
AF_WORKING = 0xC237F680      # 1 while half-pressed / AF-ON (tracking3d/tracking.py)
BOOT_AF_WAIT, BOOT_AF_POLL_MS = 40, 50   # boot nudge waits up to ~2 s for AF to end
VG_BUSY0, VG_BUSY1 = 0xC2016904, 0xC20168F8
HUD_IDLE, HUD_SHOWING, HUD_ERASE, HUD_PICKER, HUD_ERASE_PICKER = 0, 1, 2, 3, 4

# Capture-context encode call sites (return address = site + 5)
SITE_MAIN = 0x100A619D
SITE_SECOND = 0x100A6309
SITE_PREV_A = 0x100A6545
SITE_PREV_B = 0x100A66B3
SITE_PREV_C = 0x100A684F
INFO_FIELD = 0x3A4
MAIN_PLANE_FIELD = 0x30C
SECOND_PLANE_FIELD = 0x310
OUT_BLOCK_FIELD = 0x320
PREV_B_DONE_OFFSET = 0x14
PREV_C_DONE_OFFSET = 0x18
KIND_OFFSET = 0x228
KIND_RAW_JPEG, KIND_RAW, KIND_JPEG = 0, 1, 3

# State word byte offsets (must match photo_lut_ui.py)
ST_SLOT = 0
ST_FD = 4
ST_LOADED_SLOT = 8
ST_TABLE = 12
ST_WRAPPER = 16
ST_POOL_IDX = 20
ST_CODE = 24
ST_MS = 28
ST_COUNT = 32
ST_CALLS = 36
ST_PAR = 40
ST_SIZE = 44
ST_SITE = 48
ST_BUSY = 52
ST_LOAD_MS = 56
ST_SHIFT = 60          # 0 full, 1/2 uniform downsampled, NU20 (3) nonuniform
ST_STRENGTH = 64       # LUT strength: 0=100%, 1=75%, 2=50%, 3=25%
# Segment times (ms) of the last main image (previews excluded), written with ST_MS: the table
# check/load (non-zero only when the table was read from the card), the cache clean+invalidate
# before the kernel, the kernel itself (lookups + strength blending), and the cache clean after.
ST_T_LOAD = 68
ST_T_PRE = 72
ST_T_KERNEL = 76
ST_T_POST = 80
# History of the last HIST_ENTRIES main images, so several photos can be read in one USB session
# (the camera does not shoot while USB is connected): ST_HIST_POS is the next entry (0..7), the
# entries sit after the UI's page header copy (photo_lut_ui.HEADER + 28 = 132). Entry words:
#   +0 count (ST_COUNT after this photo)  +4 size (w | h << 16)
#   +8 strength | shift << 8 | slot << 16  +12 total ms  +16 load  +20 pre  +24 kernel  +28 post
ST_HIST_POS = 84
ST_PEER = 88           # strips the worker did on the last main image (bit 30: the hook ran on core 1,
                       # bit 31: the worker timed out)
# Previously unused bytes up to the UI header at 104. Keep the ABI of
# the original eight timing entries and all following state unchanged.
ST_RUN_TAG, ST_RUN = 92, 96
RUN_MAGIC = 0x374c5400
ST_HIST = 132
HIST_ENTRIES = 8
HIST_ENTRY_BYTES = 32

# Result codes
R_OK = 1
R_POOL_NO_AVAIL = 2
R_DESCRIPTOR = 3
R_MODE = 4
R_TRANSLATION = 5
R_MEMORY = 6
R_FS_OPEN = 7
R_FS_SIZE = 8
R_FS_READ = 9
R_POOL_ALLOC_NULL = 10
R_POOL_RANGE = 11
R_POOL_PAGE = 12
R_POOL_ALLOC = R_POOL_NO_AVAIL

CORE_BYTES = 20480

# Dual-core images (docs/lut-dual-core-research.md): images of SPLIT_MIN_ROWS rows or more
# (the main image and the largest preview) are processed in SPLIT_ROWS-row strips through
# parallel.par_for, shared with its worker task on the second core. (An earlier version handed
# strips over with the stock IPI call: the other core ran them with IRQs masked and the live
# view shook and sometimes hung after the shot.)
SPLIT_ENABLED = True
SPLIT_ROWS = 16
SPLIT_MIN_ROWS = 512
# plut_split's strip argument on its stack: the image descriptor (48 bytes), then these.
S_KERNEL, S_FMT, S_ROWS, S_RUN = 48, 52, 56, 60
GATE_BYTES = 256
TEARDOWN_GATE_BYTES = 208
MIPU_HOOK_BYTES = 4608

# Snapshot of the camera's live stock TONE_LUT (6x412B), Y2C_GAIN (2x516B), and 32-sector
# per-hue HSL matrices (param+0x68 slots 0..11, 12x64B) captured inside mipu_lv_hit:
#   +0x000  u32 flags        (bit 0 = tone_ok, bit 1 = y2c_ok, bit 2 = hsl_ok)
#   +0x004  u32 applied_gen  (last mipu_gen applied to hardware)
#   +0x008  u32 mipu_gen     (bumped on every LUT switch / boot load)
#   +0x00C  u32 tone_ptrs[6] (24 B: pointers to +0x034 + i*412, or 0)
#   +0x024  u32 y2c_ptrs[4]  (16 B: [0, 0, &y2c[0], &y2c[1]])
#   +0x034  u16 stock_tone[6][206] (2472 B)
#   +0x9DC  u16 stock_y2c[2][258]  (1032 B)
#   +0xDE4  u32 hsl_ptrs[12]       (48 B: pointers to +0xE14 + i*64, or 0)
#   +0xE14  s16 stock_hsl[12][32]  (768 B)
#   +0x1114 s16 stock_cmat[10]     (20 B, flags bit 3; param+0x54)
# The CMAT is in the snapshot because the live view's settings refresh (the i-menu LUT switch:
# LV_REFRESH) passes +0x54 = 0: without it a switch kept the previous LUT's composed matrix
# under the new LUT's curves (odd colours until the menu restarted the live view), and OFF
# left it in place.
SNAP_FLAGS = 0x000
SNAP_APPLIED = 0x004
SNAP_GEN = 0x008
SNAP_TONE_PTRS = 0x00C
SNAP_Y2C_PTRS = 0x024
SNAP_TONE_DATA = 0x034
SNAP_Y2C_DATA = 0x9DC
SNAP_HSL_PTRS = 0xDE4
SNAP_HSL_DATA = 0xE14
SNAP_CMAT = 0x1114
# One snapshot block per MIPU instance (handle byte +4 = 0 / 1), like Wonder Lantern Z5's
# lut_lv.inc: each instance has its own stock tables and its own applied generation. A shared
# block composed instance 1 onto instance 0's stock tables, and once one instance marked the
# generation applied the other kept the previous LUT (odd colours after i-menu switches).
# SNAP_GEN is bumped in both blocks together. Block 0 +SNAP_CUR holds the block of the
# instance the hook is serving (the live-view calls are serialized by the live-view lock).
SNAP_CUR = 0x1128
SNAP_INSTANCES = 2
# Live-view diagnostics per instance (read with ReadMem 0x9FF1, see tools/read_lut_lv.py):
#   +0 hook calls  +4 TONE passes seen  +8 CMAT passes seen  +12 TONE writes  +16 CMAT writes
#   +20 restores   +24 Y2C writes       +28 composes with a new generation
SNAP_DIAG = 0x1130
SNAP_RGB65_PTRS = 0x1150   # 6 x u32 pointers (24 B) to SNAP_RGB65_DATA + i*132 (flags bit 4)
SNAP_RGB65_DATA = 0x1168   # 6 x 66 u16 (792 B) stock param+0x64 65/129-pt RGB curves
STOCK_SNAP_BYTES = 0x1480  # per instance (64-byte aligned)
# Card builds create A:\Z30\WL.DEV at load so the resident ReadMem works for the counters.
DEV_PROBE = False
DEV_PATH = b'A:\\Z30\\WL.DEV\0'

# In-RAM LUT slot cache: 4-byte header (bit 0 = scanned, bits 8..15 = found count)
# followed by LUT_SLOTS entries of 844 bytes each:
#   +0   u32 flags  (bit 0 = exists, bit 1 = valid MP01 preview block)
#   +4   char[32]   NUL-terminated ASCII custom title (from YF4 header +48..+79)
#   +36  u8[808]    MP01 (144 B) + HS01 (264 B) + optional RG01 (400 B)
CACHE_ENTRY_BYTES = 4 + LUT_NAME_BYTES + MIPU_EXT_TOTAL_BYTES  # 844
CACHE_BYTES = 4 + LUT_SLOTS * CACHE_ENTRY_BYTES                # 13508
HUD_STATE_BYTES = 16  # +0 phase (0=IDLE, 1=SHOWING, 2=ERASE, 3=PICKER, 4=ERASE_PICKER), +4 shown_ms, +8 boot_done, +12 pad
BOOT_LOAD_AFTER_MS = 3000

# Core entry table offsets (from core_addr)
ENTRY_HOOK = 0
ENTRY_RELEASE = 4
ENTRY_ENSURE = 8
ENTRY_SCAN = 12
ENTRY_PREVIEW = 16
ENTRY_NAME = 20
ENTRY_NEXT = 24
ENTRY_HUD = 28
ENTRY_TICK = 32
ENTRY_OPEN = 36
ENTRY_PICKER = 40
ENTRY_PICKER_ON = 44   # plut_picker_on() -> 1 while the i-menu LUT picker is up
ENTRY_POPUP_TICK = 48  # plut_popup_tick(): erase the capture dialog after the shot's LUT work
ENTRY_CHECK_HEADER = 56  # plut_check_header(header): 0 rejects inconsistent compact headers
ENTRY_POPUP = 52       # plut_draw_popup(mode): the dialog every pre-JPEG effect shares
# The i-menu photo grid (imenu_page2): the picker is drawn only while it shows.
IMENU_VIEW, IMENU_SUBSTATE, IMENU_NAV_STATE = 3, 0xC1829070 + 1, 0xC182D8C4

# Stock Z30 C 1.20 EXPEED 6 MIPU hardware pipeline (verified in Z_30_0120.bin)
MIPU_APPLY = 0x100C93B6
MIPU_APPLY_EXPECTED = bytes.fromhex('2de9f0410d4604464ff00007')  # push.w {r4-r8,lr}; mov r5,r1; mov r4,r0; mov.w r7,#0
MIPU_APPLY_RESUME = MIPU_APPLY + len(MIPU_APPLY_EXPECTED)
MIPU_WRITE_CMAT = 0x1011D838    # (mipu_handle, int16[10] cmat)
MIPU_WRITE_TONE = 0x1011D8E8    # (mipu_handle, bank, ch, uint16[206] tone)
MIPU_WRITE_RGB65 = 0x1011DAD6   # (mipu_handle, bank, ch, uint16[66] rgb65/129)
MIPU_WRITE_Y2C = 0x1011DD96     # (mipu_handle, bank, kind=1, uint16[258] y2c)
MIPU_WRITE_HSL = 0x1011DC48     # (mipu_handle, slot_0_21, int16[32] hsl_row)
# Stock EXPEED 6 B17/A6 Y2C_GAIN tables reach 7137 in Standard and 10046 in Creative PCs (14-bit).
MIPU_Y2C_MAX = 16383
# Live-view preview chroma trim (Q10) on the LUT's own Y2C gain, before strength blending.
# The host model matches the LUTs (chroma ratio ~1.00 on the built-in presets), but on the
# camera the preview reads stronger than the saved JPEG (user report 2026-12-09): the stock
# chroma gain behind the LUT is not the constant STOCK_Y2C_BOOST the host fits against.
PREVIEW_CHROMA_TRIM_Q10 = 870   # 0.85
# Live-view preview mix (quarters of the LUT strength): the MIPU fit (3x3 matrix + curves) is
# only an approximation of the 3D LUT, so the preview shows part of it over the stock colours
# and the scene stays easy to read (user request 2026-12-09: 50 %, or even 25 %). Photos keep
# the full 3D LUT. Weight = max(1, (strength_weight * MIX + 2) >> 2) in quarters: 100 % -> 2,
# 75 % -> 2, 50 % -> 1, 25 % -> 1 with MIX = 2.
PREVIEW_MIX_QUARTERS = 2
# Live View / Video return addresses calling 0x100C93B6 (Still Capture 0x42180801 is NOT listed!)
MIPU_LV_RETURN_SITES = (
    0x100C9AA8 + 5,  # MIPU1 LiveView/Video init (0x42180802)
    0x100C9BE2 + 5,  # MIPU0 LiveView/Video init (0x42180802)
    0x100C9BF2 + 5,  # MIPU1 LiveView/Video init (0x42180802)
    0x100C9FBE + 5,  # MIPU0 LiveView/Video per-frame refresh
    0x100C9FD2 + 5,  # MIPU1 LiveView/Video per-frame refresh
)
# Still Capture (0x42180801) return addresses calling 0x100C93B6 (only active when
# MIPU_FLAG_DIRECT_ISP is set in mipu_buf+4; 64 MiB .YF4 LUTs pass straight through).
MIPU_STILL_RETURN_SITES = (
    0x100C9A54 + 5,  # MIPU1 Still Capture init (0x42180801)
    0x100C9B72 + 5,  # MIPU0 Dual-Pipe Still Capture init (0x42180801, [r5+0xcc] != 0)
    0x100C9B88 + 5,  # MIPU1 Dual-Pipe Still Capture init (0x42180801, [r5+0xcc] != 0)
    0x100C9B9A + 5,  # MIPU0 Single-Pipe Still Capture init (0x42180801, [r5+0xcc] == 0)
)

# Stock Z30 DISP1 LCD overlay registers (hardware-verified in z30-hardware-map.md)
LCD_OVERLAY_EN = 0x20146110
LCD_COLOR_ADDR = 0x20146440
LCD_ALPHA_ADDR = 0x201464C0
LCD_COLOR_STRIDE = 0x20146500
LCD_ALPHA_STRIDE = 0x20146540
LCD_VRAM_LO = 0xCD900000
# Centered 1:1 native Nikon-style modal dialog: 384x88 at (168, 196) in landscape,
# rotated 90/270 deg to 88x384 at (316, 48) in portrait UI mode.
POP_X, POP_Y, POP_W, POP_H = popup_art.POS_X, popup_art.POS_Y, popup_art.WIDTH, popup_art.HEIGHT
POP_P_X, POP_P_Y, POP_P_W, POP_P_H = 316, 48, POP_H, POP_W
PORTRAIT_ORIENTATION = 0x1021B5F6
# plut_draw_popup modes; the popup stays up until POPUP_HOLD_MS after the last effect work of a
# shot. One dialog serves every pre-JPEG effect (skin soften, soft focus, LUT, grain): the others
# reach it through parallel.par_busy, and par_for keeps it up (POP_KEEP) after each chunk.
#   POP_PAINT  show it (and mark work under way)
#   POP_CLEAR  erase it now
#   POP_DONE   work over: stamp the time (the tick erases POPUP_HOLD_MS later)
#   POP_KEEP   if it is shown and POPUP_CHECK_MS passed since the last check: repaint it, but
#              only when the overlay lost it (sampled alpha rows differ): cheap from hot loops
POP_PAINT, POP_CLEAR, POP_DONE, POP_KEEP = 0, 1, 2, 3
POPUP_HOLD_MS = 500
POPUP_CHECK_MS = 20
# While effect work is under way (+12 working) the tick never erases the dialog, unless nothing
# repainted it for this long (a stuck flag must not leave it on screen for good).
POPUP_WORK_TIMEOUT_MS = 5000
# The kernels keep it every POPUP_REPAINT_ROWS rows and the table load after every chunk: the
# stock UI flips between two overlay banks and redraws them, which wiped a dialog painted once.
POPUP_REPAINT_ROWS = 128
# +0 shown, +4 ms of last paint/work, +8 shape (1=land, 2=port), +12 working, +16 ms of last keep check
POPUP_STATE_BYTES = 20

# Flash builds (v105): the buffers the code writes live in RAM, in the extension menu block
# (photo_lut_ui reserves RAM_BYTES at ram_offset). The EG range, the tail included, is
# read-only on the camera (docs/card-loader-probe.md); 9dab688 kept them in the tail and the
# first store (IMU tick 3 s after power on, the menu's LUT names) was a permission fault that
# hung the camera. Code is written against marker addresses RAM_MARK + offset; ramify()
# turns every movw/movt of a marker into [menu block] + ram_offset + offset at run time.
RAM_MARK = 0xFEE00000
MENU_BLOCK_CELL = 0xC1832D24 + 16     # menu/layout.py STATE_ANCHOR + 16: the menu block


def _round(value, step):
    return (value + step - 1) // step * step


def ram_layout():
    """Offsets (64-aligned) of the writable buffers inside the RAM area, and its size."""
    from .photo_lut_hud import PICKER_PIXEL_BYTES
    parts = (('banks', 8), ('popup_state', POPUP_STATE_BYTES), ('mipu_buf', MIPU_EXT_TOTAL_BYTES),
             ('cache', CACHE_BYTES), ('hdr_buf', YF4_HEADER_BYTES), ('hud_state', HUD_STATE_BYTES),
             ('stock_snap', SNAP_INSTANCES * STOCK_SNAP_BYTES), ('hud_pixels', PICKER_PIXEL_BYTES + 256),
             )
    layout, offset = {}, 0
    for name, size in parts:
        layout[name] = offset
        offset = _round(offset + size, 64)
    return layout, offset


def _add_chunks(reg, value):
    out = ''
    for mask in (0xF00000, 0x0FF000):
        if value & mask:
            out += f'add.w {reg},{reg},#{value & mask};'
    if value & 0xFFF:
        out += f'addw {reg},{reg},#{value & 0xFFF};'
    if value >> 24:
        raise ValueError('RAM offset out of range')
    return out


def ramify(src, ram_offset):
    """Replace marker constants with the run-time address in the menu block (one register)."""
    layout, size = ram_layout()
    pixels = layout['hud_pixels']

    def repl(m):
        reg, value = m.group(1), int(m.group(2)) | (int(m.group(3)) << 16)
        if not RAM_MARK <= value < RAM_MARK + size:
            return m.group(0)
        offset = value - RAM_MARK
        head = (f'movw {reg}, #{MENU_BLOCK_CELL & 0xFFFF}; movt {reg}, #{MENU_BLOCK_CELL >> 16};'
                f'ldr {reg},[{reg}];')
        if pixels <= offset < size:      # 256-byte aligned VG pixel buffer
            return (head + _add_chunks(reg, ram_offset + pixels) +
                    f'add.w {reg},{reg},#255;bic {reg},{reg},#255;' + _add_chunks(reg, offset - pixels))
        return head + _add_chunks(reg, ram_offset + offset)
    out = re.sub(r'movw (\w+), #(\d+); movt \1, #(\d+);', repl, src)
    left = [v for v in re.findall(r'#(\d+)', out) if RAM_MARK <= int(v) < RAM_MARK + size]
    if left:
        raise ValueError('A RAM marker is used outside a movw/movt pair')
    return out


def _popup_asm(bitmap_addr, palette_addr, banks_addr, popup_state, get=0, portrait_offset=None, check=0):
    """plut_draw_popup(r0=mode): centered 384x88 stock-style Nikon modal dialog.

    Modes: POP_PAINT draws it (and marks it shown), POP_CLEAR erases it now, POP_DONE only
    stamps the time. The LUT work of one shot (table load, main image, full-size preview)
    paints and stamps; plut_popup_tick erases once nothing stamped for POPUP_HOLD_MS, so the
    dialog stays up through the whole shot instead of flashing off between images.

    When Portrait UI is enabled and the camera is held upright (ori 1 = 270 deg or ori 2 = 90 deg),
    blits the sprite rotated on the fly into the centered 88x384 physical box (316, 48) and records
    shape=2 in popup_state+8 so pop_clear_alpha erases the exact painted box even if rotated mid-shot.

    POP_KEEP (hot loops, par_for after each chunk) does nothing unless the dialog is shown and
    POPUP_CHECK_MS passed since its last check. A paint over a dialog already shown in the same
    shape first compares sampled rows of the live alpha bank with what the blit leaves there
    (check = photo_lut_popup.check_table, 11 landscape / 24 portrait rows across the whole box
    width): when all match, the overlay lost none of it and the 33 K-pixel blit is skipped; any
    difference (the overlay redrew all or part of the box) repaints. Without check every paint
    blits.
    """
    if portrait_offset is not None and get:
        ori_check = (
            f'{n(get)}cmp r0,#0;beq pop_ori_land;'
            f'{c("r1", portrait_offset)}ldr r1,[r0,r1];cmp r1,#1;bne pop_ori_land;'
            f'{n(PORTRAIT_ORIENTATION)}cmp r0,#1;beq pop_ori_ok;cmp r0,#2;beq pop_ori_ok;'
            'pop_ori_land:movs r0,#0;pop_ori_ok:mov r5,r0;'
        )
    else:
        ori_check = 'movs r5,#0;'
    sentinel_check = ''
    if check:
        lf, ls, ln = popup_art.CHECK_LAND
        pf, ps, pn = popup_art.CHECK_PORT
        land_bytes, port_bytes = ln * POP_W, pn * POP_P_W
        # r8 = first sampled alpha row, r9 = expected bytes, r10 = rows left, r11 = words per
        # row, r1 / [sp,#20] = alpha bytes between sampled rows. Each row is cleaned +
        # invalidated first: the stock UI redraws the banks behind the cache.
        sentinel_check = (
            'cmp r9,#0;beq pop_blit;cmp r5,#0;bne pop_sn_port;'
            f'{c("r8", (POP_Y + lf) * 0x2d0 + POP_X)}{c("r9", check)}movs r10,#{ln};movs r11,#{POP_W // 4};'
            f'{c("r0", ls * 0x2d0)}b pop_sn_go;'
            f'pop_sn_port:{c("r8", (POP_P_Y + pf) * 0x2d0 + POP_P_X)}{c("r9", check + land_bytes)}'
            f'cmp r5,#2;beq pop_sn_p90;{c("r9", check + land_bytes + port_bytes)}'
            f'pop_sn_p90:movs r10,#{pn};movs r11,#{POP_P_W // 4};{c("r0", ps * 0x2d0)}'
            'pop_sn_go:str r0,[sp,#20];add r8,r8,r7;'
            f'pop_sn_row:mov r0,r8;lsls r1,r11,#2;{n(CACHE_CLEAN_INVALIDATE)}'
            'mov r0,r8;mov r1,r11;'
            'pop_sn_w:ldr r2,[r0],#4;ldr r3,[r9],#4;cmp r2,r3;bne pop_blit;subs r1,#1;bne pop_sn_w;'
            'ldr r0,[sp,#20];add r8,r8,r0;subs r10,#1;bne pop_sn_row;'
            'b pop_out;'
            'pop_blit:')
    return (
        'plut_draw_popup:push {r4-r11,lr};sub sp,#24;'
        'mov r4,r0;'
        f'cmp r4,#{POP_DONE};bne pop_keep;'
        f'{c("r0", popup_state)}{c("r1", MS_CLOCK)}ldr r1,[r1];str r1,[r0,#4];movs r1,#0;str r1,[r0,#12];b pop_out;'
        f'pop_keep:cmp r4,#{POP_KEEP};bne pop_go;'
        f'{c("r0", popup_state)}ldr r1,[r0,#0];cmp r1,#0;beq pop_out;'
        f'{c("r2", MS_CLOCK)}ldr r2,[r2];ldr r1,[r0,#16];subs r1,r2,r1;cmp r1,#{POPUP_CHECK_MS};blo pop_out;'
        'str r2,[r0,#16];movs r4,#0;'
        'pop_go:'
        f'{c("r0", VG_UI_PHASE)}ldrb r0,[r0];cmp r0,#1;beq pop_ph_ok;cmp r0,#2;bne pop_out;'
        'pop_ph_ok:'
        f'{c("r0", LCD_OVERLAY_EN)}ldr r1,[r0];tst r1,#1;beq pop_out;'
        f'{c("r0", LCD_COLOR_STRIDE)}ldr r1,[r0];cmp r1,#0x5a0;bne pop_out;'
        f'{c("r0", LCD_ALPHA_STRIDE)}ldr r1,[r0];cmp r1,#0x2d0;bne pop_out;'
        f'{c("r0", LCD_COLOR_ADDR)}ldr r6,[r0];{c("r2", LCD_VRAM_LO)}cmp r6,r2;blo pop_out;'
        f'{c("r0", LCD_ALPHA_ADDR)}ldr r7,[r0];cmp r7,r2;blo pop_out;'
        'cmp r4,#0;beq pop_paint;'

        # Clear mode: clear live alpha bank + any recorded ping-pong banks in banks_addr.
        'mov r0,r7;bl pop_clear_alpha;'
        f'{c("r4", banks_addr)}'
        'ldr r0,[r4,#0];cmp r0,#0;beq pop_clr_b1;cmp r0,r7;beq pop_clr_b1;'
        'bl pop_clear_alpha;'
        'pop_clr_b1:ldr r0,[r4,#4];cmp r0,#0;beq pop_clr_done;cmp r0,r7;beq pop_clr_done;'
        'ldr r1,[r4,#0];cmp r0,r1;beq pop_clr_done;'
        'bl pop_clear_alpha;'
        'pop_clr_done:movs r0,#0;str r0,[r4,#0];str r0,[r4,#4];'
        f'{c("r1", popup_state)}str r0,[r1,#8];str r0,[r1,#12];dsb sy;b pop_out;'

        # Helper: pop_clear_alpha(r0=alpha_base) -> zeroes landscape 384x88 or portrait 88x384 alpha + CACHE_CLEAN.
        'pop_clear_alpha:push {r4-r7,lr};'
        f'{c("r1", popup_state)}ldr r1,[r1,#8];cmp r1,#2;beq pop_ca_port;'
        f'{c("r1", POP_Y * 0x2d0 + POP_X)}add r4,r0,r1;movs r5,#{POP_H};'
        f'pop_ca_row:mov r1,r4;movs r2,#{POP_W // 4};movs r0,#0;'
        'pop_ca_col:str r0,[r1],#4;subs r2,#1;bne pop_ca_col;'
        f'mov r0,r4;movw r1,#{POP_W};{n(CACHE_CLEAN)}'
        'add r4,r4,#0x2d0;subs r5,#1;bne pop_ca_row;'
        'pop {r4-r7,pc};'
        f'pop_ca_port:{c("r1", POP_P_Y * 0x2d0 + POP_P_X)}add r4,r0,r1;movw r5,#{POP_P_H};'
        f'pop_cap_row:mov r1,r4;movs r2,#{POP_P_W // 4};movs r0,#0;'
        'pop_cap_col:str r0,[r1],#4;subs r2,#1;bne pop_cap_col;'
        f'mov r0,r4;movs r1,#{POP_P_W};{n(CACHE_CLEAN)}'
        'add r4,r4,#0x2d0;subs r5,#1;bne pop_cap_row;'
        'pop {r4-r7,pc};'

        # Paint mode: check orientation, clear old box if shape changed, then record alpha_base.
        f'pop_paint:{ori_check}'
        'movs r4,#1;cmp r5,#0;it ne;movne r4,#2;'
        # r9 = 1: already shown in this shape, so the sentinels may say the blit can be skipped.
        f'{c("r0", popup_state)}movs r9,#0;ldr r1,[r0,#0];cmp r1,#1;bne pop_fresh;'
        'ldr r1,[r0,#8];cmp r1,r4;bne pop_fresh;mov r9,#1;pop_fresh:'
        'ldr r1,[r0,#8];cmp r1,#0;beq pop_shape_ok;cmp r1,r4;beq pop_shape_ok;'
        # Orientation changed while popup was up: erase old shape from live + recorded banks first.
        'mov r0,r7;bl pop_clear_alpha;'
        f'{c("r8", banks_addr)}ldr r0,[r8,#0];cmp r0,#0;beq pop_sc_b1;cmp r0,r7;beq pop_sc_b1;bl pop_clear_alpha;'
        'pop_sc_b1:ldr r0,[r8,#4];cmp r0,#0;beq pop_shape_ok;cmp r0,r7;beq pop_shape_ok;bl pop_clear_alpha;'
        f'pop_shape_ok:{c("r0", popup_state)}movs r1,#1;str r1,[r0,#0];{c("r1", MS_CLOCK)}ldr r1,[r1];str r1,[r0,#4];str r4,[r0,#8];movs r1,#1;str r1,[r0,#12];'
        f'{c("r0", banks_addr)}'
        'ldr r1,[r0,#0];cmp r1,#0;beq pop_rec0;cmp r1,r7;beq pop_rec_ok;'
        'str r7,[r0,#4];b pop_rec_ok;'
        'pop_rec0:str r7,[r0,#0];'
        f'pop_rec_ok:{sentinel_check}cmp r5,#0;bne pop_paint_port;'

        # Landscape blit: 384x88 4-bit indexed sprite 1:1 (192 pixel pairs per row) + CACHE_CLEAN each row.
        f'{c("r0", POP_Y * 0x5a0 + POP_X * 2)}add r6,r6,r0;'
        f'{c("r0", POP_Y * 0x2d0 + POP_X)}add r7,r7,r0;'
        f'{c("r5", bitmap_addr)}movs r8,#{POP_H};'
        f'pop_row:mov r9,r6;mov r10,r7;movs r11,#{POP_W // 2};{c("r12", palette_addr)}'
        'pop_pair:ldrb r0,[r5],#1;cmp r0,#0;beq pop_skip;'
        'and r1,r0,#15;ldr r2,[r12,r1,lsl #2];'
        'lsrs r1,r0,#4;ldr r3,[r12,r1,lsl #2];'
        'uxtb r0,r2;'
        'uxtb r1,r3;orr r0,r0,r1,lsl #8;'
        'ubfx r1,r2,#8,#8;ubfx r4,r3,#8,#8;add r1,r1,r4;lsrs r1,r1,#1;orr r0,r0,r1,lsl #16;'
        'ubfx r1,r2,#16,#8;ubfx r4,r3,#16,#8;add r1,r1,r4;lsrs r1,r1,#1;orr r0,r0,r1,lsl #24;'
        'str r0,[r9],#4;'
        'lsrs r1,r2,#24;lsrs r4,r3,#24;orr r1,r1,r4,lsl #8;strh r1,[r10],#2;b pop_next;'
        'pop_skip:adds r9,#4;adds r10,#2;'
        'pop_next:subs r11,#1;bne pop_pair;'
        f'mov r0,r6;movw r1,#{POP_W * 2};{n(CACHE_CLEAN)}'
        f'mov r0,r7;movw r1,#{POP_W};{n(CACHE_CLEAN)}'
        'add r6,r6,#0x5a0;add r7,r7,#0x2d0;'
        'subs r8,#1;bne pop_row;'
        'dsb sy;b pop_out;'

        # Portrait blit: 88x384 at (316, 48). r5 = 2 (90 deg CW) or 1 (270 deg CCW).
        f'pop_paint_port:{c("r0", POP_P_Y * 0x5a0 + POP_P_X * 2)}add r6,r6,r0;'
        f'{c("r0", POP_P_Y * 0x2d0 + POP_P_X)}add r7,r7,r0;'
        'cmp r5,#2;bne pop_p_270;'
        f'{c("r0", bitmap_addr)}str r0,[sp,#0];movs r0,#{POP_W // 2};str r0,[sp,#4];'
        f'movw r0,#{POP_W - 1};str r0,[sp,#8];mvn r0,#0;str r0,[sp,#12];b pop_p_go;'
        f'pop_p_270:{c("r0", bitmap_addr + (POP_H - 1) * (POP_W // 2))}str r0,[sp,#0];'
        f'mvn r0,#{POP_W // 2 - 1};str r0,[sp,#4];'
        'movs r0,#0;str r0,[sp,#8];movs r0,#1;str r0,[sp,#12];'
        f'pop_p_go:movw r8,#{POP_P_H};'
        'pop_p_row:ldr r0,[sp,#8];lsrs r1,r0,#1;ldr r5,[sp,#0];add r5,r5,r1;'
        'and r1,r0,#1;lsls r1,r1,#2;str r1,[sp,#16];'
        'ldr r1,[sp,#12];add r0,r0,r1;str r0,[sp,#8];'
        f'ldr r4,[sp,#4];mov r9,r6;mov r10,r7;movs r11,#{POP_P_W // 2};{c("r12", palette_addr)}'
        'pop_p_pair:ldrb r0,[r5];add r5,r5,r4;ldrb r1,[r5];add r5,r5,r4;'
        'ldr r2,[sp,#16];lsrs r0,r0,r2;and r0,r0,#15;lsrs r1,r1,r2;and r1,r1,#15;'
        'orr r2,r0,r1;cmp r2,#0;beq pop_p_skip;'
        'ldr r2,[r12,r0,lsl #2];ldr r3,[r12,r1,lsl #2];'
        'uxtb r0,r2;uxtb r1,r3;orr r0,r0,r1,lsl #8;'
        'ubfx r1,r2,#8,#8;ubfx lr,r3,#8,#8;add r1,r1,lr;lsrs r1,r1,#1;orr r0,r0,r1,lsl #16;'
        'ubfx r1,r2,#16,#8;ubfx lr,r3,#16,#8;add r1,r1,lr;lsrs r1,r1,#1;orr r0,r0,r1,lsl #24;'
        'str r0,[r9],#4;'
        'lsrs r1,r2,#24;lsrs lr,r3,#24;orr r1,r1,lr,lsl #8;strh r1,[r10],#2;b pop_p_next;'
        'pop_p_skip:adds r9,#4;adds r10,#2;'
        'pop_p_next:subs r11,#1;bne pop_p_pair;'
        f'mov r0,r6;movs r1,#{POP_P_W * 2};{n(CACHE_CLEAN)}'
        f'mov r0,r7;movs r1,#{POP_P_W};{n(CACHE_CLEAN)}'
        'add r6,r6,#0x5a0;add r7,r7,#0x2d0;'
        'subs r8,#1;bne pop_p_row;'
        'dsb sy;'
        'pop_out:add sp,#24;pop {r4-r11,pc};'

        # plut_popup_tick(): erase the dialog once it is shown and nothing stamped for
        # POPUP_HOLD_MS. Called from the live-view MIPU gate and the overlay draw callback.
        # Guard DISP1 MMIO (0x20146110) with VG_UI_PHASE in {1, 2} so standby/early wake
        # cannot bus-hang when display clocks are gated.
        'plut_popup_tick:push {r4,lr};'
        f'{c("r4", popup_state)}ldr r0,[r4,#0];cmp r0,#0;beq pt_out;'
        f'{c("r0", VG_UI_PHASE)}ldrb r0,[r0];cmp r0,#1;beq pt_ph_ok;cmp r0,#2;bne pt_out;'
        'pt_ph_ok:'
        f'{c("r0", MS_CLOCK)}ldr r0,[r0];ldr r1,[r4,#4];subs r0,r0,r1;'
        f'movw r1,#{POPUP_HOLD_MS};ldr r2,[r4,#12];cbz r2,pt_cmp;movw r1,#{POPUP_WORK_TIMEOUT_MS};'
        'pt_cmp:cmp r0,r1;blo pt_out;'
        'ldrex r0,[r4];cmp r0,#0;beq pt_clrex;movs r1,#0;strex r2,r1,[r4];cmp r2,#0;bne pt_out;dmb sy;'
        f'movs r0,#{POP_CLEAR};bl plut_draw_popup;b pt_out;'
        'pt_clrex:clrex;'
        'pt_out:pop {r4,pc};'
    )


def _check_pages_asm():
    """plut_check_pages(r0=begin, r1=end, r2=first_par_ptr) -> 0/1/2/3/0x100/0x200. Only 3 guarantees WBWA on every page."""
    return (
        'plut_check_pages:push {r4-r9,lr};'
        'mov r4,r0;mov r5,r1;mov r6,r2;'
        'mrs r0,cpsr;and r0,r0,#31;cmp r0,#0x13;beq cp_priv;cmp r0,#0x1f;bne cp_bad_mode;'
        'cp_priv:mrc p15,#0,r0,c1,c0,#0;tst r0,#1;beq cp_bad_mode;'
        'mrc p15,#0,r0,c2,c0,#2;tst r0,#0x80000000;bne cp_bad_mode;'
        'bic r7,r4,#0xff0;bic r7,r7,#0x00f;movs r8,#1;mov r9,r7;movs r12,#1;'
        'cp_loop:cmp r7,r5;bhs cp_done;'
        'mrs r3,cpsr;cpsid i;'
        'mcr p15,#0,r7,c7,c8,#1;isb;mrc p15,#0,r0,c7,c4,#0;'
        'tst r3,#0x80;bne cp_keep_i;cpsie i;cp_keep_i:'
        'cmp r6,#0;beq cp_no_store;cmp r7,r9;bne cp_no_store;str r0,[r6];'
        'cp_no_store:tst r0,#1;bne cp_bad_trans;'
        'tst r0,#2;bne cp_super;'
        'bic r1,r0,#0xff0;bic r1,r1,#0x00f;b cp_pa;'
        'cp_super:and r1,r0,#0xff000000;bic r2,r7,#0xff000000;bic r2,r2,#0x00000ff0;bic r2,r2,#0xf;orr r1,r1,r2;'
        'cp_pa:cmp r1,r7;bne cp_bad_trans;'
        'ubfx r1,r0,#4,#3;cmp r1,#5;it ne;movne r12,#0;cmp r1,#1;beq cp_bad_mem;cmp r1,#3;beq cp_bad_mem;'
        'ubfx r2,r0,#2,#2;orr r1,r1,r2;cmp r1,#0;it ne;movne r8,#2;'
        # Supersection (PAR bit 1): all 16 MiB share the same PA and attributes; skip to next 16 MiB boundary.
        'tst r0,#2;beq cp_step_4k;'
        'and r7,r7,#0xff000000;add r7,r7,#0x01000000;b cp_loop;'
        'cp_step_4k:add r7,r7,#0x1000;b cp_loop;'
        'cp_done:mov r0,r8;cmp r12,#0;it ne;movne r0,#3;pop {r4-r9,pc};'
        'cp_bad_mode:movs r0,#0;pop {r4-r9,pc};'
        'cp_bad_trans:movw r0,#0x100;pop {r4-r9,pc};'
        'cp_bad_mem:movw r0,#0x200;pop {r4-r9,pc};'

        # plut_cache_range(r0=addr, r1=bytes, r2=cache_fn_thumb): maintain cache in 256 KiB chunks (< 0x45000).
        'plut_cache_range:push {r4-r6,lr};'
        'mov r4,r0;mov r5,r1;mov r6,r2;'
        'cr_loop:cmp r5,#0;beq cr_done;'
        f'mov r0,r4;{c("r1", LOAD_CHUNK)}cmp r5,r1;it lo;movlo r1,r5;'
        'add r4,r4,r1;subs r5,r5,r1;blx r6;b cr_loop;'
        'cr_done:pop {r4-r6,pc};'
    )


def _in_place(src, prefix):
    """The kernel working on cached rows in place (plut_apply_{prefix}i): the pipeline's strips sit in
    a cacheable per-core buffer, so the copies to and from the stack bursts only cost time. The
    originals still go to the stack when a strength blend needs them; the tail loop already works
    in place. NV12 keeps its second luma row pointer in lr through the pair loop."""
    s = src
    def rep(old, new):
        nonlocal s
        if s.count(old) != 1:
            raise AssertionError(f'in-place: {old[:50]} x{s.count(old)}')
        s = s.replace(old, new)
    if prefix == 'nv16':
        rep('add r12,sp,#32;ldmia r4,{r0-r3,r6,r7,r9,r10};stmia r12,{r0-r3,r6,r7,r9,r10};'
            'add r12,sp,#104;stmia r12,{r0-r3,r6,r7,r9,r10};'
            'add r12,sp,#64;ldmia r5,{r0-r3,r6,r7,r9,r10};stmia r12,{r0-r3,r6,r7,r9,r10};'
            'add r12,sp,#136;stmia r12,{r0-r3,r6,r7,r9,r10};'
            'add r6,sp,#32;add r7,sp,#64;',
            'ldr r12,[sp,#96];cmp r12,#0;beq nv16_noorig;'
            'ldmia r4,{r0-r3,r6,r7,r9,r10};add r12,sp,#104;stmia r12,{r0-r3,r6,r7,r9,r10};'
            'ldmia r5,{r0-r3,r6,r7,r9,r10};add r12,sp,#136;stmia r12,{r0-r3,r6,r7,r9,r10};'
            'nv16_noorig:mov r6,r4;mov r7,r5;')
        rep('mov r0,r4;add r1,sp,#32;add r3,sp,#104;', 'mov r0,r4;mov r1,r4;add r3,sp,#104;')
        rep('mov r0,r5;add r1,sp,#64;add r3,sp,#136;', 'mov r0,r5;mov r1,r5;add r3,sp,#136;')
        rep('nv16_wb:add r12,sp,#32;ldmia r12,{r0-r3,r6,r7,r9,r10};stmia r4!,{r0-r3,r6,r7,r9,r10};'
            'add r12,sp,#64;ldmia r12,{r0-r3,r6,r7,r9,r10};stmia r5!,{r0-r3,r6,r7,r9,r10};',
            'nv16_wb:mov r4,r6;mov r5,r7;')
    else:
        rep('add r12,sp,#40;ldmia r4,{r0-r3,r6,r7,r9,r10};stmia r12,{r0-r3,r6,r7,r9,r10};'
            'add r12,sp,#144;stmia r12,{r0-r3,r6,r7,r9,r10};'
            'ldr r12,[sp,#28];ldmia r12,{r0-r3,r6,r7,r9,r10};add r12,sp,#72;stmia r12,{r0-r3,r6,r7,r9,r10};'
            'add r12,sp,#176;stmia r12,{r0-r3,r6,r7,r9,r10};'
            'add r12,sp,#104;ldmia r5,{r0-r3,r6,r7,r9,r10};stmia r12,{r0-r3,r6,r7,r9,r10};'
            'add r12,sp,#208;stmia r12,{r0-r3,r6,r7,r9,r10};'
            'add r6,sp,#40;add r7,sp,#104;',
            'ldr r12,[sp,#36];cmp r12,#0;beq nv12_noorig;'
            'ldmia r4,{r0-r3,r6,r7,r9,r10};add r12,sp,#144;stmia r12,{r0-r3,r6,r7,r9,r10};'
            'ldr r12,[sp,#28];ldmia r12,{r0-r3,r6,r7,r9,r10};add r12,sp,#176;stmia r12,{r0-r3,r6,r7,r9,r10};'
            'ldmia r5,{r0-r3,r6,r7,r9,r10};add r12,sp,#208;stmia r12,{r0-r3,r6,r7,r9,r10};'
            'nv12_noorig:mov r6,r4;mov r7,r5;ldr lr,[sp,#28];')
        rep('ldrb r0,[r6,#36];', 'ldrb r0,[lr,#4];')
        rep('ldrh r1,[r6,#32];', 'ldrh r1,[lr,#0];')
        rep('strh r3,[r6,#32];', 'strh r3,[lr,#0];')
        rep('strh r3,[r7],#2;adds r6,#2;', 'strh r3,[r7],#2;adds r6,#2;add lr,lr,#2;')
        rep('mov r0,r4;add r1,sp,#40;add r3,sp,#144;', 'mov r0,r4;mov r1,r4;add r3,sp,#144;')
        rep('ldr r0,[sp,#28];add r1,sp,#72;add r3,sp,#176;', 'ldr r0,[sp,#28];mov r1,r0;add r3,sp,#176;')
        rep('mov r0,r5;add r1,sp,#104;add r3,sp,#208;', 'mov r0,r5;mov r1,r5;add r3,sp,#208;')
        rep('nv12_wb:add r12,sp,#40;ldmia r12,{r0-r3,r6,r7,r9,r10};stmia r4!,{r0-r3,r6,r7,r9,r10};'
            'add r12,sp,#72;ldmia r12,{r0-r3,r6,r7,r9,r10};ldr r12,[sp,#28];stmia r12!,{r0-r3,r6,r7,r9,r10};str r12,[sp,#28];'
            'add r12,sp,#104;ldmia r12,{r0-r3,r6,r7,r9,r10};stmia r5!,{r0-r3,r6,r7,r9,r10};',
            'nv12_wb:mov r4,r6;mov r5,r7;str lr,[sp,#28];')
    return s.replace(f'{prefix}_', f'{prefix}i_').replace(f'plut_apply_{prefix}:', f'plut_apply_{prefix}i:')


def _cached_store(strength, plane, value, halfword=False, zero='r11'):
    """Blend and store after both chroma channels are packed. Only r7 and value are scratch.
    For a 3:1 mix, the first halved difference fits a signed byte. SHADD8 with
    zero halves it a second time. GE may change, but loop exit depends on NZCV.
    """
    suffix, step = ('h', 2) if halfword else ('', 4)
    code, out = '', value
    if strength:
        code = f'ldr{suffix} r7,[{plane}];'
        a, b = ('r7', value) if strength == 3 else (value, 'r7')
        code += _uhsub8(b, a, b)
        if strength != 2:
            code += _shadd8(b, b, zero)
        code += _usub8(b, a, b)
        out = b
    return code + f'str{suffix} {out},[{plane}],#{step};'


# Build-time experiments, never enable VFP or change CPACR from the worker.
# Keep DSP as the default until context preservation is established on camera.
PROFILE = os.environ.get('Z30_LUT64', 'dsp')
PROFILES = ('dsp', 'direct', 'neon', 'vector', 'lines', 'ahead', 'pair', 'wide', 'wide2',
            'tile128', 'tile256', 'fold128', 'pair128', 'pair256', 'spread', 'spread128', 'sweep', 'zip128', 'zipline', 'stage128', 'uvmix', 'zipmix', 'foldplain')
ZIP32 = PROFILE in ('zip128', 'zipline', 'zipmix')
STAGE = PROFILE == 'stage128'
MIX = PROFILE in ('uvmix', 'zipmix')
TILED_VECTOR = ZIP32 or STAGE or MIX or PROFILE in ('tile128', 'tile256', 'fold128', 'sweep')
TILED_PAIR = PROFILE in ('pair128', 'pair256', 'spread128')
TILE_WIDTH = 256 if PROFILE in ('tile256', 'pair256') else 128
LINE_FOLD = MIX or PROFILE in ('lines', 'fold128', 'foldplain')
USE_NEON = TILED_VECTOR or PROFILE in ('wide2', 'wide', 'neon', 'vector', 'lines', 'ahead')
if PROFILE not in PROFILES:
    raise ValueError('unknown Z30_LUT64 profile')


def _neon_gate(fallback):
    """Only privileged SVC/SYS workers with full CP10/11 access and enabled NEON.
    This is an availability check. It cannot establish RTOS save/restore policy.
    """
    return (f'mrs r1,cpsr;and r1,r1,#31;cmp r1,#19;beq {fallback}_cp;cmp r1,#31;'
            f'bne.w {fallback};{fallback}_cp:mrc p15,#0,r1,c1,c0,#2;'
            f'tst r1,#0xc0000000;bne.w {fallback};ubfx r1,r1,#20,#4;cmp r1,#15;'
            f'bne.w {fallback};vmrs r1,fpexc;tst r1,#0x40000000;beq.w {fallback};')


def _fold_scalar(src):
    # Generic kernels and scalar tails save LR in the prologue, then use it
    # only for calls. Transform the address of prefetches as well as loads.
    def emit(m):
        r = m.group(2)
        if MIX:
            return (f'eor.w lr,{r},{r},lsr #4;ubfx lr,lr,#12,#4;'
                    f'eor.w {r},{r},lr,lsl #4;eor.w {r},{r},lr,lsl #12;'
                    f'eor.w {r},{r},lr,lsl #16;' + m.group())
        return f'ubfx lr,{r},#14,#10;eor.w {r},{r},lr,lsl #4;' + m.group()
    out, count = re.subn(r'(?:ldr (r\d+),|pld )\[r8,(r\d+),lsl #2\];', emit, src)
    if count != src.count('[r8,') or not count:
        raise AssertionError('unhandled full LUT load')
    return out


def _fold_vectors():
    # 24-bit index i; preserve low 4 bits within the line. No quantization.
    return (''.join(f'vshr.u32 q10,{q},#10;vbic.i32 q10,#15;veor {q},{q},q10;'
                    for q in ('q1', 'q2')) if PROFILE == 'lines' else '')


def _mix_chunk():
    """In-place 64-byte line permutation. Only act on complete 4 MiB
    slabs after DMA and the normal per-chunk maintenance. For each 16 KiB
    block transpose Cb[7:4] and Cr[3:0]. XOR their difference into Y[7:4].
    The transform is its own inverse. Only the lower block runs each swap.
    """
    assert LOAD_CHUNK == 1 << 18
    return ('and r0,r7,#0x3c0000;cmp r0,#0x3c0000;bne.w mx_done;'
            'push {r4-r11,lr};bic r0,r7,#0x3c0000;add r0,r6,r0;movs r1,#0;'
            'mx_block:eor.w r2,r1,r1,lsr #4;and r2,r2,#15;'
            'orr.w r3,r2,r2,lsl #4;eor.w r12,r1,r3;cmp r1,r12;bhs mx_next;'
            'lsls r2,r2,#6;orr.w r2,r2,r3,lsl #14;lsls r3,r1,#14;'
            'mx_line:add r12,r0,r3;eor.w lr,r3,r2;add lr,lr,r0;'
            + ('ldmia lr,{r4-r7};ldmia r12,{r8-r11};'
               'stmia lr!,{r8-r11};stmia r12!,{r4-r7};') * 4
            + 'adds r3,#64;lsls r12,r3,#18;bne mx_line;'
            'mx_next:adds r1,#1;cmp.w r1,#256;blo mx_block;'
            'pop {r4-r11,lr};' + c('r1', 1 << 22) + n(CACHE_CLEAN_INVALIDATE) + 'mx_done:')


def _fold_chunk():
    """Transpose 64-byte lines in place, only on a fresh 64 MiB payload read.
    Word address i maps to i ^ ((i >> 10) & 0x3ff0). Each 64 KiB slab xors
    its low line number with the slab id. Swap once per unordered pair.
    """
    if MIX:
        return _mix_chunk()
    if not LINE_FOLD:
        return ''
    assert LOAD_CHUNK == 4 * 65536
    return ('push {r4-r11,lr};add r0,r6,r7;lsr.w r2,r7,#16;lsl.w r2,r2,#6;movs r3,#4;'
            'fl_slab:movs r1,#0;cmp r2,#0;beq fl_next;'
            'fl_line:eor.w r12,r1,r2;cmp r1,r12;bhs fl_skip;add lr,r0,r1;add r12,r12,r0;'
            + ('ldmia lr,{r4-r7};ldmia r12,{r8-r11};'
               'stmia lr!,{r8-r11};stmia r12!,{r4-r7};') * 4
            + 'fl_skip:adds r1,#64;cmp.w r1,#65536;blo fl_line;'
            'fl_next:add.w r0,r0,#65536;adds r2,#64;subs r3,#1;bne fl_slab;'
            'pop {r4-r11,lr};add r0,r6,r7;' + c('r1', LOAD_CHUNK) + n(CACHE_CLEAN_INVALIDATE))


def _tile_scalar(head, tail, tag):
    """Keep each tile inside the caller's strip. The original row path still
    handles tails, blends and alignment. Cold and reduced tables are unchanged.
    Offsets 40..55 belonged to the unused in-place kernel's burst buffers.
    """
    height = 136 if tag == 'nv12i' else 28
    width = TILE_WIDTH
    enter = 'ldr r8,[r0,#24];'
    done = tag + '_done:'
    assert head.count(enter) == tail.count(done) == 1
    init = ('movs r2,#0;str r2,[sp,#40];ldr r3,[sp,#12];cmp r3,#16;'
            f'bhi {tag}_no_block;cmp r3,#2;blo {tag}_no_block;ldr r1,[sp,#8];b.w {tag}_block;{tag}_no_block:')
    next_tile = (f'ldr r1,[sp,#40];cmp r1,#0;beq {tag}_exit_tile;'
                 f'ldrd r4,r5,[sp,#48];ldr r3,[sp,#{height}];'
                 f'add.w r4,r4,#{width};add.w r5,r5,#{width};'
                 f'{tag}_block:strd r4,r5,[sp,#48];mov r2,r1;cmp r1,#{width};'
                 f'it hi;movhi r2,#{width};subs r1,r1,r2;'
                 f'str r1,[sp,#40];str r2,[sp,#8];str r3,[sp,#12];b.w {tag}_row;'
                 f'{tag}_exit_tile:')
    return head.replace(enter, enter + init), tail.replace(done, done + next_tile)


def _wide_tiles(nv12, masks, body, blend, store, fast):
    """Fast path for complete, aligned full-strength strips. No speculative
    accesses. Reuse the VTBL masks across all rows of the strip. SP+40..63
    is free after removal of the stack bursts. For full image calls retain
    the regular row traversal, including its repaint and scalar tail.
    """
    tag = 'nv12i' if nv12 else 'nv16i'
    width, strength, height, step = (8, 36, 136, 2) if nv12 else (16, 96, 28, 1)
    block = 8192 if PROFILE in ('sweep', 'zipline') else TILE_WIDTH
    assert block % (2 * width) == 0
    inc = "lsls r0,r0,#1;" if nv12 else ""
    normal = tag + '_regular'
    # The fast path has no nested calls. Outside this path SP+72..135
    # belongs to the old burst buffers and NV16 strength at SP+96.
    save = 'add r2,sp,#72;vstmia r2,{d8-d15};' if ZIP32 else ''
    restore = 'add r2,sp,#72;vldmia r2,{d8-d15};' if ZIP32 else ''
    row_save = 'str r7,[sp,#68];' if STAGE else ''
    row_restore = 'ldr r7,[sp,#68];' if STAGE else ''
    # r7 counts Y rows. The hot loop needs no descriptor reads, mask
    # synthesis, strength branch, or scalar tail inside a tile row.
    return (masks + f'ldr r7,[sp,#{strength}];cmp r7,#0;bne.w {normal};'
            + f'ldr r7,[sp,#{height}];cmp r7,#16;bhi.w {normal};'
            + (f'tst r7,#1;bne.w {normal};' if nv12 else '')
            + f'cmp r6,#0;beq.w {normal};tst r6,#{2*width-1};bne.w {normal};'
            + f'ldrd r0,r1,[sp];orr r2,r0,r1;tst r2,#3;bne.w {normal};'
            + save + f'{tag}_block:mov r11,r6;cmp r6,#{block};it hi;movhi.w r11,#{block};'
            + 'subs r6,r6,r11;strd r6,r11,[sp,#40];strd r4,r5,[sp,#48];'
            + f'{inc}sub.w r2,r0,r11;subs r3,r1,r11;strd r2,r3,[sp,#56];'
            + f'{tag}_block_row:'
            + ('ldr r1,[sp];add lr,r4,r1;' if nv12 else '')
            + row_save + f'{tag}_block_loop:' + fast
            + f'subs r11,#{2*width};bne.w {tag}_block_loop;'
            + row_restore + f'subs r7,#{step};beq {tag}_block_done;'
            + 'ldrd r0,r1,[sp,#56];ldr r11,[sp,#44];add r4,r4,r0;add r5,r5,r1;'
            + f'b.w {tag}_block_row;{tag}_block_done:ldr r6,[sp,#40];cmp r6,#0;'
            + f'beq.w {tag}_blocks_end;ldrd r4,r5,[sp,#48];ldr r7,[sp,#{height}];'
            + f'add.w r4,r4,#{block};add.w r5,r5,#{block};ldrd r0,r1,[sp];b.w {tag}_block;'
            + f'{tag}_blocks_end:' + restore + f'b.w {tag}_done;{normal}:and r7,r6,#{width-1};str r7,[sp,#24];subs r11,r6,r7;beq.w {tag}_tail;'
            + ('ldr lr,[sp,#28];' if nv12 else '')
            + f'ldr r7,[sp,#{strength}];{tag}_mix:' + body
            + f'cmp r7,#0;beq {tag}_write;' + blend + store
            + f'subs r11,#{width};bne.w {tag}_mix;'
            + ('str lr,[sp,#28];' if nv12 else ''))


def _wide_full_row(nv12):
    """Process 16 pixels at a time with 8 pairs of VTBL indices.

    d16-d23 contain immutable key masks. d24-d27 retain the original pixels
    for blending. Two groups alternate index banks q14:q15 and q0:q1.
    Only caller-saved registers are used. The scalar loop owns the tail.
    """
    tag = 'nv12i' if nv12 else 'nv16i'
    width, strength = (8, 36) if nv12 else (16, 96)
    regs = ('r0', 'r1', 'r2', 'r3', 'r9', 'r10', 'r12', 'r6' if nv12 else 'lr')
    if nv12:
        load = 'vld1.8 {d24},[r4];vld1.8 {d25},[lr];vld1.8 {d26},[r5];'
        store = 'vst1.8 {d0},[r4]!;vst1.8 {d1},[lr]!;vst1.8 {d2},[r5]!;'
        table = '{d24,d25,d26}'
    else:
        load = 'vld1.8 {d24,d25},[r4];vld1.8 {d26,d27},[r5];'
        store = 'vst1.8 {d0,d1},[r4]!;vst1.8 {d2,d3},[r5]!;'
        table = '{d24,d25,d26,d27}'

    def keys(first, dst, prefold):
        # Each 32-bit lookup key holds Y, Cb, Cr, zero. VTBL indices
        # outside the source range (0x80 or greater) supply the zero.
        keys = ''.join(f'vtbl.8 d{dst+i},{table},d{first+i};' for i in range(4))
        if not LINE_FOLD or MIX or prefold:
            return keys
        # Reuse q2 before the first pack and the opposite key bank before
        # it is filled by gathered data. Preserve d6:d7 and d8:d15.
        q, tmp = dst // 2, (0 if dst else 14)
        return (keys + f'vshr.u32 q2,q{q},#10;vshr.u32 q{tmp},q{q+1},#10;'
                + f'vbic.i32 q2,#15;vbic.i32 q{tmp},#15;'
                + f'veor q{q},q{q},q2;veor q{q+1},q{q+1},q{tmp};')

    def addresses(first):
        return ''.join(f'vmov {regs[i]},{regs[i+1]},d{first+i//2};' for i in range(0, 8, 2))

    def pack(j):
        # NV12 reduces four independent 8-bit values with a single rounding.
        y = f'vtbl.8 d{j},{{d28,d29,d30,d31}},d6;'
        if nv12 and TILED_VECTOR:
            # Each half holds a distinct 2x2 block. Accumulate in 16 bits
            # and round once. The luma gather uses the same new ordering.
            return (y + 'vaddl.u8 q2,d28,d29;vaddw.u8 q2,q2,d30;vaddw.u8 q2,q2,d31;'
                    + f'vrshrn.u16 d{2+j},q2,#2;')
        if nv12:
            return (y + 'vaddl.u8 q2,d28,d29;vaddl.u8 q14,d30,d31;'
                    'vadd.u16 d30,d4,d5;vadd.u16 d31,d28,d29;'
                    f'vrshrn.u16 d{2+j},q15,#2;')
        # The tiled gather already writes even and odd lanes into q14 and q15.
        return (('' if TILED_VECTOR else 'vuzp.32 q14,q15;') + 'vrhadd.u8 q2,q14,q15;' + y
                + f'vtbl.8 d{2+j},{{d4,d5}},d7;')

    def blend():
        uv, orig, tmp = ('d2', 'd26', 'd30') if nv12 else ('q1', 'q13', 'q15')
        return ('vrhadd.u8 q14,q0,q12;'
                f'vrhadd.u8 {tmp},{uv},{orig};'
                f'cmp r7,#2;beq {tag}_half;blo {tag}_three;'
                f'vrhadd.u8 q0,q14,q12;vrhadd.u8 {uv},{tmp},{orig};b {tag}_write;'
                f'{tag}_three:vrhadd.u8 q0,q14,q0;vrhadd.u8 {uv},{tmp},{uv};b {tag}_write;'
                f'{tag}_half:vmov q0,q14;vmov {uv},{tmp};{tag}_write:')

    gather = ''.join(f'ldr {r},[r8,{r},lsl #2];' for r in regs[::2] + regs[1::2])
    order = regs[::2] + regs[1::2] if TILED_VECTOR and not nv12 else regs
    if TILED_VECTOR and nv12:
        order = tuple(regs[i] for i in (0, 4, 1, 5, 2, 6, 3, 7))
    data = ''.join(f'vmov d{28+i//2},{order[i]},{order[i+1]};' for i in range(0, 8, 2))
    # Form the next eight keys before moving the first eight loads back.
    # Pack the previous block between the second VMOV and its first LDR.
    def make_body(prefold=False):
        # For an aligned 100% strip the original Y and UV are dead after
        # key formation. C = Cb | Cr << 8. Share the line permutation
        # across a chroma group, before VTBL duplicates the two C bytes.
        # Y' = Y ^ ((C >> 2) & 240), C' = C ^ (C >> 10).
        fold = ''
        if MIX:
            # D = ((Cb >> 4) ^ Cr) & 15. Mix D into the two
            # chroma nibbles and the high nibble of all shared Y lanes.
            t, m, uv = ('d0','d1','d26') if nv12 else ('q0','q1','q13')
            fold = (f'vshr.u16 {t},{uv},#4;veor {t},{t},{uv};'
                    f'vmov.i16 {m},#0xf0;vand {t},{t},{m};'
                    f'veor {uv},{uv},{t};vshl.i16 {m},{t},#4;veor {uv},{uv},{m};'
                    f'vsli.16 {t},{t},#8;'
                    + ('veor d24,d24,d0;veor d25,d25,d0;' if nv12 else 'veor q12,q12,q0;'))
        elif prefold:
            t, uv = ('d4', 'd26') if nv12 else ('q2', 'q13')
            fold = (f'vshl.i16 {t},{uv},#6;vbic.i16 {t},#0xf00;vsri.16 {t},{t},#8;'
                    + ('veor d24,d24,d4;veor d25,d25,d4;' if nv12 else 'veor q12,q12,q2;')
                    + f'vshr.u16 {t},{uv},#10;veor {uv},{uv},{t};')
        return (load + fold + keys(16, 28, prefold) + addresses(28) + keys(20, 0, prefold)
                + gather + data + addresses(0) + pack(0) + gather + data + pack(1)
                + ('vtrn.32 d0,d1;vtbl.8 d2,{d2,d3},d7;' if nv12 else ''))

    def batch16():
        # Two disjoint 32-byte slots at SP+72 and +104 from the old burst.
        # r7 is not a loop counter here. Do not rely on STM register order
        # matching the indexing order: order the pointer list explicitly.
        pool = ('r0', 'r1', 'r2', 'r3', 'r6', 'r9', 'r10', 'r12') if nv12 else regs
        names = '{' + ','.join(pool) + '}'
        look = ''.join(f'ldr {r},[r8,{r},lsl #2];' for r in pool[::2] + pool[1::2])
        refill = ('vld4.32 ' if nv12 else 'vld2.32 ') + '{d28,d29,d30,d31},[r7]'
        return (load + 'add r7,sp,#72;' + keys(16, 28, False)
                + 'vst1.32 {d28,d29,d30,d31},[r7]!;' + keys(20, 0, False)
                + f'ldmdb r7,{names};vst1.32 {{d0,d1,d2,d3}},[r7];' + look
                + f'stmdb r7,{names};ldmia r7,{names};' + look
                + f'stmia r7,{names};subs r7,#32;'
                + refill + '!;' + pack(0) + refill + ';' + pack(1)
                + ('vtrn.32 d0,d1;vtbl.8 d2,{d2,d3},d7;' if nv12 else '') + store)

    def group32():
        # d8..d15 are saved once per strip. Group 0/1 and group 2/3
        # each have their own input bank. Finish the next VTBL while
        # earlier ARM loads are pending. Every address stays within 32 pixels.
        def index(src, first, dst):
            names = '{' + ','.join(f'd{i}' for i in range(src, src + (3 if nv12 else 4))) + '}'
            return ''.join(f'vtbl.8 d{dst+i},{names},d{first+i};' for i in range(4))

        def emit(j):
            dst = 'vrshrn.u16' if nv12 else 'vtbl.8'
            return pack(j).replace(f'{dst} d{2+j},', f'{dst} d{12+j},')

        # In the 32-pixel variant mix two Y rows together for NV12.
        # q2 holds the 00f0 mask until output accumulation starts.
        premix = ''
        if MIX:
            premix = 'vmov.i16 q2,#0xf0;'
            for uv in (6,) if nv12 else (6, 7):
                premix += (f'vshr.u16 q0,q{uv},#4;veor q0,q0,q{uv};vand q0,q0,q2;'
                           f'veor q{uv},q{uv},q0;vshl.i16 q1,q0,#4;veor q{uv},q{uv},q1;'
                           f'vsli.16 q0,q0,#8;veor q{uv-2},q{uv-2},q0;')
            if nv12:
                premix += 'veor q5,q5,q0;'
        if nv12:
            first = ('vld1.8 {d8,d9},[r4];vld1.8 {d10,d11},[lr];vld1.8 {d12,d13},[r5];'
                     + premix + 'vswp d9,d10;vswp d10,d12;vswp d11,d12;')
            end = ('vtrn.32 d0,d1;vtrn.32 d2,d3;vswp d1,d2;'
                   'vtbl.8 d12,{d12,d13},d7;vtbl.8 d13,{d14,d15},d7;'
                   'vst1.8 {d0,d1},[r4]!;vst1.8 {d2,d3},[lr]!;vst1.8 {d12,d13},[r5]!;')
            b = 11
        else:
            first = 'vld1.8 {d8,d9,d10,d11},[r4];vld1.8 {d12,d13,d14,d15},[r5];' + premix + 'vswp q5,q6;'
            end = 'vst1.8 {d0,d1,d2,d3},[r4]!;vst1.8 {d12,d13,d14,d15},[r5]!;'
            b = 12
        return (first + index(8, 16, 28) + index(8, 20, 0) + addresses(28)
                + gather + index(b, 16, 24) + data + addresses(0)
                + gather + index(b, 20, 8) + emit(0) + data + addresses(24)
                + gather + emit(1) + data + addresses(8) + gather + emit(2) + data
                + emit(3) + end)

    body = make_body()
    ymask = ((0x0c040800, 0x1c141810) if TILED_VECTOR else (0x14100400, 0x1c180c08)) if nv12 else (0x14041000, 0x1c0c1808)
    masks = (c('r0', 0x80111000) + c('r1', 0x80111001)
             + 'vmov d16,r0,r1;vmov.i8 d4,#2;'
             + (c('r0', 0x80111008) + c('r1', 0x80111009) + 'vmov d17,r0,r1;' if nv12 else '')
             + ''.join(f'vadd.i8 d{i},d{i-(2 if nv12 else 1)},d4;'
                       for i in range(18 if nv12 else 17, 24))
             + c('r0', ymask[0]) + c('r1', ymask[1]) + 'vmov d6,r0,r1;'
             + c('r0', 0x06050201) + c('r1', 0x0e0d0a09) + 'vmov d7,r0,r1;')
    if TILED_VECTOR:
        if ZIP32:
            fast = group32()
        elif STAGE:
            fast = batch16() * 2
        else:
            fast = ((make_body(prefold=True) if LINE_FOLD else body) + store) * 2
        # Only mixed strengths need the unmodified YUV. Reload before
        # the first in-place store. Full-strength groups never reload.
        mix = (load if MIX else '') + blend()
        return _wide_tiles(nv12, masks, body, mix, store, fast)
    unroll = PROFILE == 'wide2'
    # If an odd number of groups remains, enter at the second copy.
    # The branch only changes the count, never the input addresses.
    repeat = (f'tst r11,#{width};it ne;addne.w r11,r11,#{width};bne.w {tag}_last;'
              + f'{tag}_full:' + body + store + f'{tag}_last:' if unroll else f'{tag}_full:')
    step = width * (2 if unroll else 1)
    return (f'and r7,r6,#{width-1};str r7,[sp,#24];subs r11,r6,r7;beq.w {tag}_tail;'
            + ('ldr lr,[sp,#28];' if nv12 else '') + masks
            + f'ldr r7,[sp,#{strength}];cmp r7,#0;bne.w {tag}_mix;'
            + repeat + body + store
            + f'subs r11,#{step};bne.w {tag}_full;b.w {tag}_done_wide;'
            + f'{tag}_mix:' + body + blend() + store
            + f'subs r11,#{width};bne.w {tag}_mix;{tag}_done_wide:'
            + ('str lr,[sp,#28];' if nv12 else ''))


def _neon_full_row():
    """Opt-in NV16 full table only. Requires task-local NEON context; no mode switching."""
    bank_a = ('r0', 'r1', 'r2', 'r3')
    bank_b = ('r9', 'r10', 'r12', 'lr')

    # Input vectors have all lumas in d0 and pair chroma in d1. Byte n >=16
    # in VTBL returns zero. With four constant tables we emit two keys at once.
    def indices(bank, offset):
        a, b, c, d = bank
        return (f'ldrh r7,[r5,#{offset}];ldrh {c},[r5,#{offset+2}];'
                f'lsl.w r7,r7,#8;ldr r6,[r4,#{offset}];lsl.w {c},{c},#8;'
                + _uxtab(a, 'r7', 'r6', 0) + _uxtab(b, 'r7', 'r6', 8)
                + _uxtab(d, c, 'r6', 24) + _uxtab(c, c, 'r6', 16))

    def load_indices():
        return ('vld1.8 {d0},[r4];vld1.8 {d1},[r5];'
                'vtbl.8 d2,{d0,d1},d16;vtbl.8 d3,{d0,d1},d17;'
                'vtbl.8 d4,{d0,d1},d18;vtbl.8 d5,{d0,d1},d19;'
                + _fold_vectors() + 'vmov r0,r1,d2;vmov r2,r3,d3;vmov r9,r10,d4;vmov r12,lr,d5;')

    def lookup(bank):
        return ''.join(f'ldr {r},[r8,{r},lsl #2];' for r in bank)

    def gather():
        if PROFILE == 'neon':
            return (indices(bank_a, 0) + lookup(bank_a)
                    + indices(bank_b, 4) + lookup(bank_b))
        return load_indices() + lookup(bank_a) + lookup(bank_b)

    def ahead():
        # Full strength NV16. Keep one lookahead group only while >=8 real
        # pixels remain. Read pointers r6/r7 run ahead of writes r4/r5.
        load = 'vld1.8 {d20},[r6]!;vld1.8 {d21},[r7]!;'
        indices8 = ''.join(f'vtbl.8 d{22+j},{{d20,d21}},d{16+j};' for j in range(4))
        fetch = ('vmov r0,r1,d22;vmov r2,r3,d23;vmov r9,r10,d24;vmov r12,lr,d25;'
                 + lookup(bank_a) + lookup(bank_b))
        to_vec = 'vmov d0,r0,r1;vmov d1,r2,r3;vmov d2,r9,r10;vmov d3,r12,lr;'
        pack = ('vuzp.32 q0,q1;vrhadd.u8 q2,q0,q1;'
                'vtbl.8 d0,{d0,d1,d2,d3},d6;vtbl.8 d1,{d4,d5},d7;')
        write = 'vst1.8 {d0},[r4]!;vst1.8 {d1},[r5]!;'
        return ('nv16n_s0:mov r6,r4;mov r7,r5;' + load + indices8 + fetch
                + 'nv16n_pipe:subs r11,#8;beq nv16n_end;'
                + load + to_vec + indices8 + pack + fetch + write
                + 'b nv16n_pipe;nv16n_end:' + to_vec + pack + write + 'b nv16i_finish;')

    def row(k):
        if k == 0 and PROFILE == 'ahead':
            return ahead()
        blend = ''
        if k:
            blend = ('vld1.8 {d2},[r4];vld1.8 {d3},[r5];'
                     'vrhadd.u8 q2,q0,q1;')
            if k != 2:
                blend += 'vrhadd.u8 q2,q2,' + ('q0;' if k == 1 else 'q1;')
        y, uv = ('d4','d5') if k else ('d0','d1')
        return (f'nv16n_s{k}:'
                + gather()
                + 'vmov d0,r0,r1;vmov d1,r2,r3;vmov d2,r9,r10;vmov d3,r12,lr;'
                'vuzp.32 q0,q1;vrhadd.u8 q2,q0,q1;'
                'vtbl.8 d0,{d0,d1,d2,d3},d6;vtbl.8 d1,{d4,d5},d7;'
                + blend + f'vst1.8 {{{y}}},[r4]!;vst1.8 {{{uv}}},[r5]!;'
                + f'subs r11,#8;bne nv16n_s{k};b nv16i_finish;')

    # Q0 now holds the even pixels (0,2,4,6), Q1 the odd ones (1,3,5,7).
    # Gather each Y in original order and Cb/Cr from the rounded pair averages.
    return ('and r7,r6,#7;str r7,[sp,#24];subs r11,r6,r7;beq nv16i_tail;'
            + ('' if PROFILE == 'neon' else (
               c('r0',0x80090800) + c('r1',0x80090801) + 'vmov d16,r0,r1;'
            'vmov.i8 d2,#2;'
            'vadd.i8 d17,d16,d2;vadd.i8 d18,d17,d2;vadd.i8 d19,d18,d2;'))
            + c('r0',0x14041000) + c('r1',0x1c0c1808) + 'vmov d6,r0,r1;'
            + c('r0',0x06050201) + c('r1',0x0e0d0a09) + 'vmov d7,r0,r1;'
            'ldr r6,[sp,#96];'
            + ''.join(f'cmp r6,#{k};beq.w nv16n_s{k};' for k in (1, 2, 3))
            + ''.join(row(k) for k in range(4)) + 'nv16i_finish:')


def _neon_nv12_row():
    """Opt-in NV12 full table only. Requires task-local NEON context; no mode switching."""
    bank_a = ('r0', 'r1', 'r2', 'r3')
    bank_b = ('r9', 'r10', 'r12', 'r6')

    # Input vectors have all lumas in d0 and pair chroma in d1. Byte n >=16
    # in VTBL returns zero. With four constant tables we emit two keys at once.
    def indices(bank, offset):
        a, b, c, d = bank
        return (f'ldrh r7,[r5,#{offset}];ldrh {a},[r4,#{offset}];'
                f'lsl.w r7,r7,#8;ldrh {c},[lr,#{offset}];'
                + _uxtab(b, 'r7', a, 8) + _uxtab(a, 'r7', a, 0)
                + _uxtab(d, 'r7', c, 8) + _uxtab(c, 'r7', c, 0))

    def load_indices():
        return ('vld1.32 {d0[0]},[r4];vld1.32 {d0[1]},[lr];vld1.32 {d1[0]},[r5];'
                'vtbl.8 d2,{d0,d1},d16;vtbl.8 d3,{d0,d1},d17;'
                'vtbl.8 d4,{d0,d1},d18;vtbl.8 d5,{d0,d1},d19;'
                + _fold_vectors() + 'vmov r0,r1,d2;vmov r2,r3,d3;vmov r9,r10,d4;vmov r12,r6,d5;')

    def lookup(bank):
        return ''.join(f'ldr {r},[r8,{r},lsl #2];' for r in bank)

    def mix(k, luma):
        if not k:
            return ''
        load = ('vld1.32 {d5[0]},[r4];vld1.32 {d5[1]},[lr];' if luma
                else 'vld1.32 {d5[0]},[r5];')
        if k == 2:
            return load + 'vrhadd.u8 d4,d4,d5;'
        return load + 'vrhadd.u8 d5,d4,d5;vrhadd.u8 d4,d4,d5;' if k == 1 else (
            load + 'vrhadd.u8 d4,d4,d5;vrhadd.u8 d4,d4,d5;')

    def gather():
        if PROFILE == 'neon':
            return (indices(bank_a, 0) + lookup(bank_a)
                    + indices(bank_b, 2) + lookup(bank_b))
        return load_indices() + lookup(bank_a) + lookup(bank_b)

    def row(k):
        return (f'nv12n_s{k}:'
                + gather()
                + 'vmov d0,r0,r1;vmov d1,r2,r3;vmov d2,r9,r10;vmov d3,r12,r6;'
                'vtbl.8 d4,{d0,d1,d2,d3},d6;'
                + mix(k, True) + 'vst1.32 {d4[0]},[r4]!;vst1.32 {d4[1]},[lr]!;'
                # Sum corresponding rows, then neighbouring pixels, then a single
                # rounded right shift by two. Two rounded averages would bias ties.
                'vaddl.u8 q2,d0,d1;vaddl.u8 q0,d2,d3;'
                'vadd.u16 d2,d4,d5;vadd.u16 d3,d0,d1;'
                'vrshrn.u16 d5,q1,#2;vtbl.8 d4,{d5},d7;'
                + mix(k, False) + 'vst1.32 {d4[0]},[r5]!;'
                + f'subs r11,#4;bne nv12n_s{k};b nv12n_finish;')

    return ('and r7,r6,#3;str r7,[sp,#24];subs r11,r6,r7;beq nv12i_tail;'
            'ldr lr,[sp,#28];'
            + ('' if PROFILE == 'neon' else (
               c('r0',0x80090800) + c('r1',0x80090801) + 'vmov d16,r0,r1;'
            'vmov.i8 d2,#2;'
            + c('r0',0x80090804) + c('r1',0x80090805) + 'vmov d17,r0,r1;'
            'vadd.i8 d18,d16,d2;vadd.i8 d19,d17,d2;'))
            + c('r0',0x14100400) + c('r1',0x1c180c08) + 'vmov d6,r0,r1;'
            + c('r0',0x06050201) + 'vmov d7,r0,r1;'
            'ldr r6,[sp,#36];'
            + ''.join(f'cmp r6,#{k};beq.w nv12n_s{k};' for k in (1, 2, 3))
            + ''.join(row(k) for k in range(4)) + 'nv12n_finish:str lr,[sp,#28];')


def _cached_full_row(nv12=False, mapped=False):
    """Cached full rows or NU20 rows. Alternate two banks of addresses, one per four pixels.
    r4 = Y, r5 = UV, r8 = table. r6/r7 scratch. LR (saved on entry) is the
    second luma pointer in NV12. sp+24 holds the tail length.
    """
    tag, strength_at, group = ('nv12i', 36, 4) if nv12 else ('nv16i', 96, 8)
    folded = not mapped and (MIX or PROFILE in ('fold128', 'foldplain'))
    paired = not mapped and not folded and (STAGE or ZIP32 or TILED_PAIR or PROFILE in ('pair', 'wide', 'spread', 'tile128', 'tile256', 'sweep'))
    direct = paired or folded or (not mapped and PROFILE == 'direct')
    bank_a = ('r0', 'r1', 'r2', 'r3')
    bank_b = ('r9', 'r10', 'r12', 'r11' if nv12 else 'lr')

    def base(r):
        # Map entries contain word offsets relative to r8. ADD also handles
        # the low bits in a 257-word row pitch. Keep the stop flags intact.
        if mapped:
            return f'ldr.w {r},[r8,{r},lsl #2];'
        return f'lsl.w {r},{r},#8;'

    def indices(bank, offset):
        a, b, c, d = bank
        if MIX and folded:
            # v=Cr:Cb. Per UV halfword m=(v^(v>>4))&0xf0. Swapping its
            # middle nibbles uses v^m^(m<<4); m is also the paired Y mask.
            # Use only non-flag-setting operations: the stop test is live.
            if nv12:
                return (f'ldrh r7,[r5,#{offset}];ldrb {a},[r4,#{offset}];ldrb {b},[r4,#{offset+1}];'
                        + 'eor.w r6,r7,r7,lsr #4;and.w r6,r6,#0xf0;'
                        + f'ldrb {c},[lr,#{offset}];ldrb {d},[lr,#{offset+1}];'
                        + 'eor.w r7,r7,r6;eor.w r7,r7,r6,lsl #4;eor.w r7,r6,r7,lsl #8;'
                        + ''.join(f'eor.w {r},{r},r7;' for r in bank))
            return (f'ldr r7,[r5,#{offset}];ldr r6,[r4,#{offset}];'
                    + f'eor.w {b},r7,r7,lsr #4;and.w {b},{b},#0x00f000f0;'
                    + f'eor.w r7,r7,{b};eor.w r6,r6,{b};'
                    + f'eor.w r7,r7,{b},lsl #4;eor.w r6,r6,{b},lsl #8;'
                    + f'uxth {a},r7;lsr.w {c},r7,#16;lsl.w {a},{a},#8;lsl.w {c},{c},#8;'
                    + _uxtab(b,a,'r6',8) + _uxtab(a,a,'r6',0)
                    + _uxtab(d,c,'r6',24) + _uxtab(c,c,'r6',16))
        if folded and not MIX:
            # uv = Cr:Cb. ((uv ^ (uv<<10)) & ~63) >> 2 equals
            # (uv<<8) ^ ((uv>>2)&~15), including the shared high luma nibble.
            last, y = (offset, 'lr') if nv12 else (offset + 2, 'r4')
            other = 'r7' if nv12 else 'r6'
            return (f'ldrh r7,[r5,#{offset}];'
                    + ('' if nv12 else f'ldrh r6,[r5,#{offset+2}];')
                    + f'ldrb {a},[r4,#{offset}];ldrb {b},[r4,#{offset+1}];'
                    + 'eor.w r7,r7,r7,lsl #10;'
                    + ('' if nv12 else 'eor.w r6,r6,r6,lsl #10;')
                    + f'ldrb {c},[{y},#{last}];ldrb {d},[{y},#{last+1}];'
                    + 'bic.w r7,r7,#63;'
                    + ('' if nv12 else 'bic.w r6,r6,#63;')
                    + ''.join(f'eor.w {r},{r},{base},lsr #2;'
                              for r,base in zip(bank,('r7','r7',other,other))))
        if paired:
            # Byte loads feed the scaled addressing mode directly. r7 and r6
            # are the actual LUT row addresses and must survive until lookup.
            last, y = (offset, 'lr') if nv12 else (offset + 2, 'r4')
            return (f'ldrh r7,[r5,#{offset}];'
                    + ('' if nv12 else f'ldrh r6,[r5,#{offset+2}];')
                    + f'ldrb {a},[r4,#{offset}];ldrb {b},[r4,#{offset+1}];'
                    + 'add.w r7,r8,r7,lsl #10;'
                    + f'ldrb {c},[{y},#{last}];ldrb {d},[{y},#{last+1}];'
                    + ('' if nv12 else 'add.w r6,r8,r6,lsl #10;'))
        if nv12:
            s = (f'ldrh r7,[r5,#{offset}];ldrh {a},[r4,#{offset}];' + base('r7')
                 + f'ldrh {c},[lr,#{offset}];'
                 + _uxtab(b, 'r7', a, 8) + _uxtab(a, 'r7', a, 0)
                 + _uxtab(d, 'r7', c, 8) + _uxtab(c, 'r7', c, 0))
        else:
            # Independent halfwords avoid LSR and UXTH after a word load.
            s = (f'ldrh r7,[r5,#{offset}];ldrh {c},[r5,#{offset+2}];'
                 + base('r7') + f'ldr r6,[r4,#{offset}];' + base(c)
                 + _uxtab(a, 'r7', 'r6', 0) + _uxtab(b, 'r7', 'r6', 8)
                 + _uxtab(d, c, 'r6', 24) + _uxtab(c, c, 'r6', 16))
        return s if direct else s + (f'pld [r8,{a},lsl #2];pld [r8,{c},lsl #2];' if offset else '')

    def lookup(bank):
        if paired:
            last = 'r7' if nv12 else 'r6'
            return ''.join(f'ldr {r},[{base},{r},lsl #2];'
                           for r, base in zip(bank, ('r7', 'r7', last, last)))
        return ''.join(f'ldr {r},[r8,{r},lsl #2];' for r in bank)

    def pack(bank, strength):
        # Consume the chroma bytes first. Each low byte already holds its Y,
        # so BFI can put the remaining luma bytes directly into the live words.
        a, b, c, d = bank
        if nv12 and (paired or folded):
            # For bytes a+b=2x+e, c+d=2y+f, e,f in {0,1}, rounded
            # quarter-sum equals ceil((x+y+(e & f))/2). e=1 implies x<=254.
            # A regular ADD therefore cannot carry into another lane.
            return (f'eor.w r6,{a},{b};eor.w r7,{c},{d};and.w r6,r6,r7;'
                    + _uhadd8('r7', a, b) + 'and.w r6,r6,#0x01010101;'
                    + f'bfi {a},{b},#8,#8;' + _uhadd8(b, c, d)
                    + 'add.w r7,r7,r6;' + f'bfi {c},{d},#8,#8;'
                    + _uhsub8('r6','r7',b) + _usub8('r6','r7','r6')
                    + 'lsr.w r6,r6,#8;'
                    + (f'mov.w {b},#0;' if strength in (1, 3) else '')
                    + _cached_store(strength, 'r4', a, True, b)
                    + _cached_store(strength, 'lr', c, True, b)
                    + _cached_store(strength, 'r5', 'r6', True, b))
        if nv12:
            if mapped:
                sums = ('mov.w r6,#0x20002;'
                        + ''.join(_uxtab16('r6', 'r6', r, True) for r in bank)
                        + 'lsr.w r7,r6,#18;ubfx r6,r6,#2,#8;')
            else:
                # Full tables may have arbitrary high bytes. Keep lanes separate.
                sums = ''.join(_uxtab16('r6', 'r6' if i else None, r, True)
                               + _uxtab16('r7', 'r7' if i else None, r) for i, r in enumerate(bank))
                sums += 'add.w r6,r6,#2;add.w r7,r7,#0x20000;ubfx r6,r6,#2,#8;lsr.w r7,r7,#18;'
            # After the two insertions b is dead and available as the zero operand.
            return (sums + f'orr.w r6,r6,r7,lsl #8;bfi {a},{b},#8,#8;bfi {c},{d},#8,#8;'
                    + (f'mov.w {b},#0;' if strength in (1, 3) else '')
                    + _cached_store(strength, 'r4', a, True, b)
                    + _cached_store(strength, 'lr', c, True, b)
                    + _cached_store(strength, 'r5', 'r6', True, b))
        return (_uhsub8('r6', a, b) + _uhsub8('r7', c, d)
                + _usub8('r6', a, 'r6') + _usub8('r7', c, 'r7')
                + f'bfi {a},{b},#8,#8;lsr.w r6,r6,#8;bfi {a},{c},#16,#8;'
                + _pkhbt_lsl8('r6', 'r6', 'r7') + f'bfi {a},{d},#24,#8;'
                + _cached_store(strength, 'r4', a) + _cached_store(strength, 'r5', 'r6'))

    def pipeline(label):
        """NV16 only. Keep two quads and request the first word of the next.
        r11 is free in the long loop because sp+100 holds the end address.
        The final two quads are already loaded; nothing crosses into the tail.
        """
        # Before the main loop consume (width-8) % 32 pixels in AB pairs.
        s = (f'{label}:ldr r6,[sp,#100];subs r6,#4;str r6,[sp,#100];'
             f'subs r11,#8;ands.w r11,r11,#31;beq {label}_prime;{label}_lead:'
             + indices(bank_b,4) + lookup(bank_b) + pack(bank_a,0)
             + indices(bank_a,4) + lookup(bank_a) + pack(bank_b,0)
             + f'subs r11,#8;bne {label}_lead;{label}_prime:'
             + indices(bank_b,4) + lookup(bank_b)
             + f'ldr r6,[sp,#100];cmp r4,r6;beq.w {label}_end;')
        # At the top of each iteration A and B contain complete words and
        # register t is free. Packing A releases three registers for C and
        # one for D[0]. Alternating the two release orders closes after 8.
        A, B, t = bank_a, bank_b, 'r11'
        s += f'{label}_loop:'
        for i in range(8):
            a,b,c,d = A
            if i % 2:
                C, free = (t,a,c,d), b
            else:
                C, free = (t,b,c,d), a
            w,x,y,z = C
            # Only an internal step may compute the next address. Avoid any
            # cross-loop access until the stop test proves the next group.
            if i == 0:
                s += (f'ldrh r7,[r5,#8];ldrb {t},[r4,#8];'
                      + 'add.w r7,r8,r7,lsl #10;')
            s += (f'ldr {t},[r7,{t},lsl #2];'
                  + _uhsub8('r6',a,b) + _usub8('r6',a,'r6')
                  + f'bfi {a},{b},#8,#8;' + _uhsub8(b,c,d)
                  + 'lsr.w r6,r6,#8;' + _usub8(b,c,b)
                  + f'bfi {a},{c},#16,#8;' + _pkhbt_lsl8('r6','r6',b)
                  + f'bfi {a},{d},#24,#8;str r6,[r5],#4;str {a},[r4],#4;'
                  + f'ldrh r6,[r5,#6];ldrb {x},[r4,#5];ldrb {y},[r4,#6];ldrb {z},[r4,#7];'
                  + 'add.w r6,r8,r6,lsl #10;'
                  + f'ldr {x},[r7,{x},lsl #2];'
                  + (f'ldrh r7,[r5,#8];ldrb {free},[r4,#8];' if i != 7 else '')
                  + f'ldr {y},[r6,{y},lsl #2];'
                  + ('add.w r7,r8,r7,lsl #10;' if i != 7 else '')
                  + f'ldr {z},[r6,{z},lsl #2];')
            A, B, t = B, C, free
        assert (A,B,t) == (bank_a,bank_b,'r11')
        return (s + f'ldr r6,[sp,#100];cmp r4,r6;bne.w {label}_loop;{label}_end:'
                + pack(bank_a,0) + pack(bank_b,0) + f'b {tag}_finish;')

    def unrolled(label):
        # Keep a live A throughout the body. Reserve one AB pair for the
        # epilogue so no speculative memory operation can cross a row.
        count = 4 if TILED_PAIR or PROFILE in ('pair', 'spread', 'foldplain') else 2
        span = count * group
        half = group // 2
        if nv12:
            start = 'ldr r7,[sp,#32];subs r7,#2;str r7,[sp,#32];subs r6,r7,r4;'
            stop = 'ldr r6,[sp,#32];cmp r4,r6;'
            rem = 'r6'
        else:
            start = 'subs r11,#8;'
            stop = f'subs r11,#{span};'
            rem = 'r11'
        s = f'{label}:' + start + f'beq.w {label}_end;'
        s += f'rsb.w r7,{rem},#0;and.w r7,r7,#{span-1};'
        if not nv12:
            s += 'add.w r11,r11,r7;'
        for j in range(1,count):
            s += f'cmp r7,#{j*group};beq.w {label}_p{j};'
        begin = indices(bank_b,half) + lookup(bank_b) + pack(bank_a,0)
        pair = begin + indices(bank_a,half) + lookup(bank_a) + pack(bank_b,0)
        s += ''.join(f'{label}_p{j}:' + pair for j in range(count))
        return (s + stop + f'bne.w {label}_p0;{label}_end:'
                + begin + pack(bank_b,0) + f'b {tag}_finish;')

    def row(strength):
        label = f'{tag}_s{strength}'
        # The second quad always gets stored. On the last pair skip the next
        # indices, then exit. Preserve NZCV from stop through indices + pack
        # (non-S shifts and adds, USUB8 only writes GE).
        if nv12:
            init, stop = '', 'ldr r6,[sp,#32];cmp r4,r6;'
        elif strength in (1, 3):
            init, stop = 'mov.w r11,#0;', 'ldr r6,[sp,#100];cmp r4,r6;'
        else:
            init, stop = '', 'subs r11,#8;'
        if direct:
            if not strength and ((folded and not MIX) or (paired and not TILED_VECTOR)):
                if not nv12 and PROFILE in ('spread', 'spread128'):
                    return pipeline(label)
                return unrolled(label)
            # Prime A before the loop. Load B before packing A and vice versa.
            # Only a populated bank is consumed; stop preserves the final B write.
            return (f'{label}:' + init + f'{label}_loop:'
                    + indices(bank_b, group // 2) + lookup(bank_b) + pack(bank_a, strength)
                    + stop + f'beq {label}_store;'
                    + indices(bank_a, group // 2) + lookup(bank_a)
                    + f'{label}_store:' + pack(bank_b, strength)
                    + f'bne {label}_loop;b {tag}_finish;')
        return (f'{label}:' + init + f'{label}_loop:' + lookup(bank_a)
                + indices(bank_b, group // 2) + pack(bank_a, strength)
                + lookup(bank_b) + stop + f'beq {label}_store;'
                + indices(bank_a, group // 2) + f'{label}_store:' + pack(bank_b, strength)
                + f'bne {label}_loop;b {tag}_finish;')

    if folded:
        # Full strength keeps both register banks. Share one lookup loop for
        # all other strengths to stay within the 20 KiB core on flash builds.
        # Use one entire 2x2 (NV12) or two pairs (NV16) per blended group.
        group_size = group // 2
        mix = (f'{tag}_blend:mov r9,r6;mov.w r11,#0;'
               f'{tag}_blend_more:' + indices(bank_a, 0) + lookup(bank_a)
               + f'cmp r10,#1;beq {tag}_b1;cmp r10,#2;beq {tag}_b2;'
               + pack(bank_a, 3) + f'b {tag}_blend_next;{tag}_b1:'
               + pack(bank_a, 1) + f'b {tag}_blend_next;{tag}_b2:'
               + pack(bank_a, 2) + f'{tag}_blend_next:subs r9,#{group_size};bne.w {tag}_blend_more;')
        return (f'and r7,r6,#{group-1};str r7,[sp,#24];subs r6,r6,r7;beq.w {tag}_tail;'
                + ('ldr lr,[sp,#28];' if nv12 else '')
                + f'ldr r10,[sp,#{strength_at}];cmp r10,#0;bne.w {tag}_blend;'
                + ('add r7,r4,r6;subs r7,#2;str r7,[sp,#32];' if nv12 else 'mov r11,r6;')
                + indices(bank_a, 0) + lookup(bank_a) + row(0) + mix
                + f'{tag}_finish:' + ('str lr,[sp,#28];' if nv12 else ''))

    # End test is against the first Y pointer after storing A, before storing B.
    setup = ('str r7,[sp,#32];ldr lr,[sp,#28];' if nv12 else 'str r7,[sp,#100];mov r11,r6;')
    finish = 'str lr,[sp,#28];' if nv12 else ''
    return (f'and r7,r6,#{group - 1};str r7,[sp,#24];subs r6,r6,r7;beq {tag}_tail;'
            f'add r7,r4,r6;subs r7,#{group // 2};'
            + setup + indices(bank_a, 0) + (lookup(bank_a) if direct else '') + f'ldr r6,[sp,#{strength_at}];'
            + ''.join(f'cmp r6,#{k};beq.w {tag}_s{k};' for k in (1, 2, 3))
            + ''.join(row(k) for k in range(4))
            + f'{tag}_finish:' + finish)



def _uhadd8(rd, rn, rm):
    """UHADD8 rd, rn, rm (unsigned halving add per byte) as raw Thumb-2."""
    return f'.hword {0xFA80 | _reg(rn):#06x};.hword {0xF060 | _reg(rd) << 8 | _reg(rm):#06x};'


def _cached_kernel(src, prefix, shift):
    src = _in_place(src, prefix)
    if shift in (1, 2):
        return _chroma_variant(src, shift, prefix + 'i')
    # The fast loop handles every complete pair of quads. Reuse only the
    # scalar tail from the generic cached kernel, including its strength handling.
    start = src.index(prefix + 'i_burst:')
    end = src.index(prefix + 'i_tail:', start)
    tail = src[end:]
    head = src[:start]
    if not shift and USE_NEON:
        if TILED_VECTOR or PROFILE in ('wide', 'wide2'):
            row = _wide_full_row(prefix == 'nv12')
        else:
            row = _neon_nv12_row() if prefix == 'nv12' else _neon_full_row()
        if LINE_FOLD:
            tail = _fold_scalar(tail)
        # Gate once per strip. If a thread has no active NEON context,
        # branch to the cached scalar loop. The line-swapped experiment
        # falls back to its layout-aware generic kernel instead.
        entry = 'plut_apply_' + prefix + 'i:'
        assert src.startswith(entry)
        fallback = 'plut_apply_' + prefix
        if TILED_VECTOR:
            # A single prologue and scalar tail serve both paths. Save the
            # gate result in the old burst scratch area, outside tile state.
            tag = prefix + 'i'
            orig = head[len(entry):]
            prologue = orig[:orig.index('ldr r4,[r0,#0];')]
            head = (entry + _neon_gate(tag + '_soft')
                    + f'movs r2,#1;b {tag}_choose;{tag}_soft:movs r2,#2;{tag}_choose:'
                    + prologue + 'str r2,[sp,#64];' + orig[len(prologue):]
                    + f'ldr r2,[sp,#64];cmp r2,#1;bne.w {tag}_scalar;')
            row += f'b.w {tag}_tail;{tag}_scalar:' + _cached_full_row(prefix == 'nv12')
            assert tail.count(tag + '_exit:movs r0,#2;') == 1
            tail = tail.replace(tag + '_exit:movs r0,#2;', tag + '_exit:ldr r0,[sp,#64];')
            generic = _apply_nv12_asm() if prefix == 'nv12' else _apply_nv16_asm()
            return head + row + tail + generic
        if not LINE_FOLD:
            fallback += 'fb'
            scalar = (head + _cached_full_row(prefix == 'nv12') + tail)
            tail += scalar.replace(prefix + 'i', prefix + 'fb')
        # Return 1 if the vector kernel was selected, 2 for scalar. This
        # reports dispatch by strip, even when its last pixels use the tail.
        exit_label = prefix + 'i_exit:movs r0,#2;'
        assert tail.count(exit_label) == 1
        tail = tail.replace(exit_label, prefix + 'i_exit:movs r0,#1;')
        head = entry + _neon_gate(fallback) + head[len(entry):]
        tail += _apply_nv12_asm() if prefix == 'nv12' else _apply_nv16_asm()
    else:
        row = _cached_full_row(prefix == 'nv12', shift == NU20)
        if not shift and PROFILE == 'foldplain':
            tail = _fold_scalar(tail)
        if not shift and TILED_PAIR:
            head, tail = _tile_scalar(head, tail, prefix + 'i')
    result = head + row + tail
    if shift == NU20:
        old = 'ldrb r2,[r5,#0];ldrb r3,[r5,#1];lsls r2,r2,#8;orr r2,r2,r3,lsl #16;'
        assert result.count(old) == 1
        result = result.replace(old, 'ldrh r2,[r5];ldr.w r2,[r8,r2,lsl #2];')
        for r, y in (('r10','r0'), ('r11','r1'), ('r0','r0')):
            result = result.replace(f'orr {r},r2,{y};', f'add.w {r},r2,{y};')
        tag = prefix+'i'
        result = result.replace(tag+'_', tag+'nu_').replace('plut_apply_'+tag+':', 'plut_apply_'+tag+'_s3:')
    return result


def _apply_nv16_ip_asm(shift=0):
    return _cached_kernel(_apply_nv16_src(), 'nv16', shift)


def _apply_nv12_ip_asm(shift=0):
    return _cached_kernel(_apply_nv12_src(), 'nv12', shift)


def kernels_asm():
    """All reduced layouts share the mapped kernel, including the two uniform fallbacks."""
    return (('' if USE_NEON else _apply_nv16_asm() + _apply_nv12_asm())
            + ''.join(_apply_nv16_ip_asm(k) + _apply_nv12_ip_asm(k) for k in (0, NU20)))


KERNEL_IN_PLACE = 2 * len(TABLE_SHIFTS)


def _chroma_variant(src, shift, prefix):
    """The kernel for a table that drops `shift` low bits of Cb and Cr (index y | cb' << 8 |
    cr' << (16 - shift)); shift 0 is the full 64 MiB table. Labels get their own names."""
    if not shift:
        return _fold_scalar(src) if LINE_FOLD else src
    s, bits = shift, 8 - shift
    pair = (f'ubfx r2,r1,#{s},#{bits};ubfx r3,r1,#{8 + s},#{bits};lsls r2,r2,#8;orr r2,r2,r3,lsl #{16 - s};'
            f'ubfx r3,r1,#{16 + s},#{bits};ubfx r12,r1,#{24 + s},#{bits};lsls r3,r3,#8;orr r3,r3,r12,lsl #{16 - s};')
    half = f'ubfx r3,r2,#{8 + s},#{bits};ubfx r2,r2,#{s},#{bits};lsls r2,r2,#8;orr r2,r2,r3,lsl #{16 - s};'
    for old, new in (
            ('uxth r2,r1;lsls r2,r2,#8;lsrs r3,r1,#16;lsls r3,r3,#8;', pair),
            ('ldrh r2,[r7,#4];lsls r2,r2,#8;', f'ldrh r2,[r7,#4];{half}'),
            ('ldrh r2,[r7,#0];lsls r2,r2,#8;', f'ldrh r2,[r7,#0];{half}'),
            ('ldrb r2,[r5,#0];ldrb r3,[r5,#1];lsls r2,r2,#8;orr r2,r2,r3,lsl #16;',
             f'ldrb r2,[r5,#0];ldrb r3,[r5,#1];lsrs r2,r2,#{s};lsrs r3,r3,#{s};lsls r2,r2,#8;orr r2,r2,r3,lsl #{16 - s};')):
        src = src.replace(old, new)
    if 'orr r2,r2,r3,lsl #16;' in src or 'uxth r2,r1' in src or 'ldrh r2,[r7,' in src and f'#{8 + s}' not in src:
        raise AssertionError('chroma index left unshifted')
    return src.replace(f'{prefix}_', f'{prefix}s{shift}_').replace(f'plut_apply_{prefix}:', f'plut_apply_{prefix}_s{shift}:')


def _apply_nv16_asm(shift=0):
    return _chroma_variant(_apply_nv16_src(), shift, 'nv16')


def _apply_nv12_asm(shift=0):
    return _chroma_variant(_apply_nv12_src(), shift, 'nv12')


def _reg(r):
    return {'r12': 12, 'lr': 14}.get(r) if r in ('r12', 'lr') else int(r[1:])


def _uxtab(rd, rn, rm, ror=0):
    """UXTAB rd, rn, rm[, ROR #n] (n in 0, 8, 16, 24) as raw Thumb-2."""
    hw1 = 0xFA50 | _reg(rn)
    hw2 = 0xF080 | _reg(rd) << 8 | ((ror // 8) << 4) | _reg(rm)
    return f'.hword {hw1:#06x};.hword {hw2:#06x};'


def _uxtab16(rd, rn, rm, ror8=False):
    """UXTAB16 rd, rn, rm[, ROR #8] (rn=None: UXTB16) as raw Thumb-2: keystone's Thumb mode
    has no DSP instructions. rd/rm lanes: bytes 0 and 2 of rm (ROR #8: bytes 1 and 3)."""
    hw1 = 0xFA30 | (15 if rn is None else _reg(rn))
    hw2 = 0xF080 | _reg(rd) << 8 | (0x10 if ror8 else 0) | _reg(rm)
    return f'.hword {hw1:#06x};.hword {hw2:#06x};'


def _uhsub8(rd, rn, rm):
    """UHSUB8 rd, rn, rm (unsigned halving subtract per byte: floor((rn - rm) / 2)) as raw Thumb-2."""
    return f'.hword {0xFAC0 | _reg(rn):#06x};.hword {0xF060 | _reg(rd) << 8 | _reg(rm):#06x};'


def _usub8(rd, rn, rm):
    """USUB8 rd, rn, rm (unsigned bytewise subtract) as raw Thumb-2."""
    return f'.hword {0xFAC0 | _reg(rn):#06x};.hword {0xF040 | _reg(rd) << 8 | _reg(rm):#06x};'


def _shadd8(rd, rn, rm):
    """SHADD8 rd, rn, rm (signed halving add per byte: floor((rn + rm) / 2)) as raw Thumb-2."""
    return f'.hword {0xFA80 | _reg(rn):#06x};.hword {0xF020 | _reg(rd) << 8 | _reg(rm):#06x};'


def _pkhbt_lsl8(rd, rn, rm):
    """PKHBT rd, rn, rm, LSL #8 (rd = rn[15:0] | (rm << 8)[31:16]) as raw Thumb-2."""
    return f'.hword {0xEAC0 | _reg(rn):#06x};.hword {0x2000 | _reg(rd) << 8 | _reg(rm):#06x};'


def _half(dst, a, b):
    """dst = (a + b + 1) >> 1 per byte (exact via a - floor((a - b) / 2)); clobbers r12."""
    return _uhsub8('r12', a, b) + _usub8(dst, a, 'r12')


def _blend_asm():
    """Bit-exact SWAR strength blending between original YUV and LUT-mapped YUV.

    plut_blend_word(r0=orig, r1=lut, r2=strength) -> r0 (leaf; preserves r2):
      half(a, b) = (a | b) - (((a ^ b) & 0xFEFEFEFE) >> 1) == (a + b + 1) >> 1
      strength 1 (75%): half(lut, half(orig, lut))
      strength 2 (50%): half(orig, lut)
      strength 3 (25%): half(orig, half(orig, lut))

    plut_blend_wb32(r0=plane_ptr, r1=lut_buf, r2=strength, r3=orig_buf) -> r0 = plane_ptr + 32
    (preserves r2): blends the 32 LUT-mapped bytes of lut_buf with the 32 original bytes the
    kernel copied to orig_buf and writes the result straight to the plane (it replaces the
    burst's write-back). The originals come from the stack copy, not from the plane: main
    images sit in uncached memory, where reading the plane a second time made 25-75 % take
    1.1 s longer than 100 % on a 20.7 MP photo. One body per strength, 4 words per LDM/STM.
    """
    o, lut = ('r4', 'r5', 'r6', 'r7'), ('r8', 'r9', 'r10', 'r11')
    body = {
        2: ''.join(_half(l, a, l) for a, l in zip(o, lut)),
        1: ''.join(_half('lr', a, l) + _half(l, l, 'lr') for a, l in zip(o, lut)),
        3: ''.join(_half(l, a, l) + _half(l, a, l) for a, l in zip(o, lut)),
    }
    half = lambda k: f'ldmia r3!,{{r4-r7}};ldmia r1!,{{r8-r11}};{body[k]}stmia r0!,{{r8-r11}};'
    loops = ''.join(f'pbw_s{k}:{half(k)}{half(k)}pop {{r4-r11,pc}};' for k in (2, 1, 3))
    return (
        'plut_blend_word:'
        + _uhsub8('r12', 'r0', 'r1') + _usub8('r3', 'r0', 'r12') +
        'cmp r2,#2;beq pbw_50;'
        'cmp r2,#1;it eq;moveq r0,r1;'
        + _uhsub8('r12', 'r0', 'r3') + _usub8('r0', 'r0', 'r12') + 'bx lr;'
        'pbw_50:mov r0,r3;bx lr;'
        'plut_blend_wb32:push {r4-r11,lr};'
        'cmp r2,#2;beq pbw_s2;cmp r2,#1;beq pbw_s1;b pbw_s3;'
        + loops
    )


def _apply_nv16_src():
    """plut_apply_nv16(r0=desc_block{yb,cb,w,h,ys,cs,table,cached,...,strength@44}).

    Uses 32-byte (8-word) LDMIA/STMIA bursts into an L1-cached stack buffer,
    2-quad (8-pixel) lookahead PLD prefetch to hide 64 MiB DRAM lookup latency,
    and bit-exact SWAR rounded chroma averaging: (a|b) - ((a^b)>>1) == (a+b+1)>>1.
    Plane cache maintenance is batched in _hook_asm via plut_cache_range.
    """
    # Stack layout (168 bytes):
    # [0]=ys, [4]=cs, [8]=width, [12]=rows_left, [16]=y_row, [20]=uv_row, [24]=x_rem, [28]=total_rows
    # [32..63]=y_buf (32B), [64..95]=uv_buf (32B), [96]=strength
    # [104..135]=y_orig, [136..167]=uv_orig: the burst's original bytes for strength blending
    return (
        'plut_apply_nv16:push {r4-r11,lr};sub sp,#168;'
        'ldr r4,[r0,#0];ldr r5,[r0,#4];'
        'ldr r1,[r0,#8];str r1,[sp,#8];'
        'ldr r1,[r0,#12];str r1,[sp,#12];str r1,[sp,#28];'
        'ldr r1,[r0,#16];str r1,[sp,#0];'
        'ldr r1,[r0,#20];str r1,[sp,#4];'
        'ldr r1,[r0,#44];str r1,[sp,#96];'
        'ldr r8,[r0,#24];'
        # Show centered 'LUT ...' toast once for full-size frames (height >= 512).
        'ldr r1,[sp,#28];cmp r1,#512;blo nv16_row;'
        'movs r0,#0;bl plut_draw_popup;'
        'nv16_row:ldr r7,[sp,#12];cmp r7,#0;beq nv16_done;'
        f'tst r7,#{POPUP_REPAINT_ROWS - 1};bne nv16_np;ldr r1,[sp,#28];cmp r1,#512;blo nv16_np;'
        f'movs r0,#{POP_KEEP};bl plut_draw_popup;'
        'nv16_np:'
        'ldr r6,[sp,#8];str r4,[sp,#16];str r5,[sp,#20];str r6,[sp,#24];'

        'orr r0,r4,r5;tst r0,#3;bne nv16_tail;'
        # 32-byte burst loop: 8 iterations of 4 pixels (2 pairs) with 2-quad lookahead PLD.
        'nv16_burst:ldr r11,[sp,#24];cmp r11,#32;blo nv16_tail;'
        'add r12,sp,#32;ldmia r4,{r0-r3,r6,r7,r9,r10};stmia r12,{r0-r3,r6,r7,r9,r10};'
        'add r12,sp,#104;stmia r12,{r0-r3,r6,r7,r9,r10};'
        'add r12,sp,#64;ldmia r5,{r0-r3,r6,r7,r9,r10};stmia r12,{r0-r3,r6,r7,r9,r10};'
        'add r12,sp,#136;stmia r12,{r0-r3,r6,r7,r9,r10};'
        'add r6,sp,#32;add r7,sp,#64;'
        # Prime quad 1 (at +4) before entering the 8-quad loop.
        'ldr r0,[r6,#4];ldr r1,[r7,#4];'
        'uxth r2,r1;lsls r2,r2,#8;lsrs r3,r1,#16;lsls r3,r3,#8;'
        'uxtb r12,r0;orr r12,r2,r12;pld [r8,r12,lsl #2];'
        'ubfx r12,r0,#16,#8;orr r12,r3,r12;pld [r8,r12,lsl #2];'
        'movs r11,#8;'
        'nv16_bquad:cmp r11,#2;bls nv16_nopfd;'
        # 2-quad lookahead prefetch (quad k+2 at +8), one PLD per pixel pair: the pair shares its
        # chroma, so both Y lookups sit in the same 1 KiB table row and, on photos, 94 % of pairs
        # in the same 64-byte line (simulated on a 20.7 MP frame). The kernel is compute-bound
        # (about 1 % of pixels go to DRAM), so the other two PLDs cost more than they saved.
        'ldr r0,[r6,#8];ldr r1,[r7,#8];'
        'uxth r2,r1;lsls r2,r2,#8;lsrs r3,r1,#16;lsls r3,r3,#8;'
        'uxtb r12,r0;orr r12,r2,r12;pld [r8,r12,lsl #2];'
        'ubfx r12,r0,#16,#8;orr r12,r3,r12;pld [r8,r12,lsl #2];'
        'nv16_nopfd:ldr r0,[r6];ldr r1,[r7];'
        # idx0 = (cr0<<16)|(cb0<<8), idx1 = (cr1<<16)|(cb1<<8)
        'uxth r2,r1;lsls r2,r2,#8;lsrs r3,r1,#16;lsls r3,r3,#8;'
        # Branch-free: all four lookups issued back to back (a0 r9, a1 r10, b0 r1, b1 r12), so the
        # in-order A7 overlaps their latency. A same-Y lookup is an L1 hit; skipping it saved
        # under 0.3 instructions per pixel on photos and cost a branch per pair.
        + _uxtab('r9', 'r2', 'r0', 0) + _uxtab('r10', 'r2', 'r0', 8)
        + _uxtab('r1', 'r3', 'r0', 16) + _uxtab('r12', 'r3', 'r0', 24) +
        'ldr r9,[r8,r9,lsl #2];ldr r10,[r8,r10,lsl #2];ldr r1,[r8,r1,lsl #2];ldr r12,[r8,r12,lsl #2];'
        # Y bytes -> one word; exact rounded UV per pair -> one word (PKHBT packs the halves).
        'uxtb r0,r9;bfi r0,r10,#8,#8;bfi r0,r1,#16,#8;bfi r0,r12,#24,#8;str r0,[r6],#4;'
        + _uhsub8('r2', 'r9', 'r10') + _usub8('r2', 'r9', 'r2')
        + _uhsub8('r3', 'r1', 'r12') + _usub8('r3', 'r1', 'r3') +
        'lsrs r2,r2,#8;' + _pkhbt_lsl8('r2', 'r2', 'r3') + 'str r2,[r7],#4;'
        'subs r11,#1;bne nv16_bquad;'
        'ldr r2,[sp,#96];cbz r2,nv16_wb;'
        'mov r0,r4;add r1,sp,#32;add r3,sp,#104;bl plut_blend_wb32;mov r4,r0;'
        'mov r0,r5;add r1,sp,#64;add r3,sp,#136;bl plut_blend_wb32;mov r5,r0;b nv16_bnext;'
        'nv16_wb:add r12,sp,#32;ldmia r12,{r0-r3,r6,r7,r9,r10};stmia r4!,{r0-r3,r6,r7,r9,r10};'
        'add r12,sp,#64;ldmia r12,{r0-r3,r6,r7,r9,r10};stmia r5!,{r0-r3,r6,r7,r9,r10};'
        'nv16_bnext:ldr r11,[sp,#24];subs r11,#32;str r11,[sp,#24];b nv16_burst;'

        # Tail loop for width % 32 (even pixels < 32)
        'nv16_tail:ldr r9,[sp,#24];'
        'nv16_col:cmp r9,#0;beq nv16_row_end;'
        'ldrb r0,[r4,#0];ldrb r1,[r4,#1];'
        'ldrb r2,[r5,#0];ldrb r3,[r5,#1];'
        'lsls r2,r2,#8;orr r2,r2,r3,lsl #16;'
        'orr r10,r2,r0;ldr r10,[r8,r10,lsl #2];'
        'cmp r0,r1;beq nv16_same;'
        'orr r11,r2,r1;ldr r11,[r8,r11,lsl #2];b nv16_store;'
        'nv16_same:mov r11,r10;'
        'nv16_store:eor r0,r10,r11;bic r0,r0,#0x01010101;orr r1,r10,r11;sub r0,r1,r0,lsr #1;'
        'uxtb r1,r10;uxtb r2,r11;orr r1,r1,r2,lsl #8;'
        'ubfx r0,r0,#8,#16;orr r1,r1,r0,lsl #16;'
        'ldr r2,[sp,#96];cbz r2,nv16_twb;'
        'ldrh r0,[r4];ldrh r3,[r5];orr r0,r0,r3,lsl #16;'
        'bl plut_blend_word;mov r1,r0;'
        'nv16_twb:strh r1,[r4],#2;lsrs r1,r1,#16;strh r1,[r5],#2;'
        'subs r9,#2;b nv16_col;'

        'nv16_row_end:ldr r4,[sp,#16];ldr r5,[sp,#20];'
        'ldr r0,[sp,#0];add r4,r4,r0;ldr r0,[sp,#4];add r5,r5,r0;'
        'ldr r7,[sp,#12];subs r7,#1;str r7,[sp,#12];b nv16_row;'
        'nv16_done:ldr r1,[sp,#28];cmp r1,#512;blo nv16_exit;'
        f'movs r0,#{POP_DONE};bl plut_draw_popup;'
        'nv16_exit:movs r0,#2;add sp,#168;pop {r4-r11,pc};'
    )


def _apply_nv12_src():
    """plut_apply_nv12(r0=desc_block{yb,cb,w,h,ys,cs,table,cached}).

    Uses 32-byte LDMIA/STMIA bursts for Y0, Y1, and UV into L1-cached stack buffers
    with 2-pair lookahead PLD prefetch and same-Y lookup reuse (0 LSB exact).
    Plane cache maintenance is batched in _hook_asm via plut_cache_range.
    """
    # Stack layout (240 bytes):
    # [0]=ys, [4]=cs, [8]=width, [12]=rows_left, [16]=y0_row, [20]=uv_row, [24]=x_rem, [28]=y1_ptr, [32]=cb_sum
    # [40..71]=y0_buf (32B), [72..103]=y1_buf (32B), [104..135]=uv_buf (32B), [136]=total_rows
    # [144..175]=y0_orig, [176..207]=y1_orig, [208..239]=uv_orig: originals for strength blending
    return (
        'plut_apply_nv12:push {r4-r11,lr};sub sp,#240;'
        'ldr r4,[r0,#0];ldr r5,[r0,#4];'
        'ldr r1,[r0,#8];str r1,[sp,#8];'
        'ldr r1,[r0,#12];str r1,[sp,#12];str r1,[sp,#136];'
        'ldr r1,[r0,#16];str r1,[sp,#0];'
        'ldr r1,[r0,#20];str r1,[sp,#4];'
        'ldr r1,[r0,#44];str r1,[sp,#36];'
        'ldr r8,[r0,#24];'
        'nv12_row:ldr r7,[sp,#12];cmp r7,#2;blo nv12_done;'
        f'tst r7,#{POPUP_REPAINT_ROWS - 2};bne nv12_np;ldr r1,[sp,#136];cmp r1,#512;blo nv12_np;'
        f'movs r0,#{POP_KEEP};bl plut_draw_popup;'
        'nv12_np:'
        'ldr r1,[sp,#0];add r12,r4,r1;str r4,[sp,#16];str r5,[sp,#20];str r12,[sp,#28];'
        'ldr r6,[sp,#8];str r6,[sp,#24];'

        'orr r0,r4,r5;orr r0,r0,r12;tst r0,#3;bne nv12_tail;'
        # 32-byte burst loop: 16 iterations of 2x2 pixel blocks with 2-pair lookahead PLD.
        'nv12_burst:ldr r11,[sp,#24];cmp r11,#32;blo nv12_tail;'
        'add r12,sp,#40;ldmia r4,{r0-r3,r6,r7,r9,r10};stmia r12,{r0-r3,r6,r7,r9,r10};'
        'add r12,sp,#144;stmia r12,{r0-r3,r6,r7,r9,r10};'
        'ldr r12,[sp,#28];ldmia r12,{r0-r3,r6,r7,r9,r10};add r12,sp,#72;stmia r12,{r0-r3,r6,r7,r9,r10};'
        'add r12,sp,#176;stmia r12,{r0-r3,r6,r7,r9,r10};'
        'add r12,sp,#104;ldmia r5,{r0-r3,r6,r7,r9,r10};stmia r12,{r0-r3,r6,r7,r9,r10};'
        'add r12,sp,#208;stmia r12,{r0-r3,r6,r7,r9,r10};'
        'add r6,sp,#40;add r7,sp,#104;movs r11,#16;'
        'nv12_bpair:cmp r11,#2;bls nv12_nopfd;'
        'ldrh r2,[r7,#4];lsls r2,r2,#8;'
        'ldrb r0,[r6,#4];orr r0,r2,r0;pld [r8,r0,lsl #2];'
        'ldrb r0,[r6,#36];orr r0,r2,r0;pld [r8,r0,lsl #2];'
        'nv12_nopfd:ldrh r2,[r7,#0];lsls r2,r2,#8;'
        # Branch-free 2x2 block: y00 r9, y01 r10, y10 r0, y11 r1, four lookups back to back.
        'ldrh r0,[r6,#0];ldrh r1,[r6,#32];'
        'uxtb r9,r0;orr r9,r2,r9;lsrs r10,r0,#8;orr r10,r2,r10;'
        'uxtb r0,r1;orr r0,r2,r0;lsrs r1,r1,#8;orr r1,r2,r1;'
        'ldr r9,[r8,r9,lsl #2];ldr r10,[r8,r10,lsl #2];ldr r0,[r8,r0,lsl #2];ldr r1,[r8,r1,lsl #2];'
        'uxtb r3,r9;bfi r3,r10,#8,#8;strh r3,[r6,#0];'
        'uxtb r3,r0;bfi r3,r1,#8,#8;strh r3,[r6,#32];'
        # Chroma = (sum of 4 + 2) >> 2: UXTAB16 sums Cb (byte 1, lane 0 of ROR 8) and Cr (byte 2,
        # lane 1) of the four entries in two registers.
        + _uxtab16('r3', None, 'r9', True) + _uxtab16('r3', 'r3', 'r10', True)
        + _uxtab16('r3', 'r3', 'r0', True) + _uxtab16('r3', 'r3', 'r1', True)
        + _uxtab16('r12', None, 'r9') + _uxtab16('r12', 'r12', 'r10')
        + _uxtab16('r12', 'r12', 'r0') + _uxtab16('r12', 'r12', 'r1') +
        'uxth r3,r3;adds r3,#2;lsrs r3,r3,#2;lsr r12,r12,#16;add r12,r12,#2;lsr r12,r12,#2;'
        'orr r3,r3,r12,lsl #8;strh r3,[r7],#2;adds r6,#2;'
        'subs r11,#1;bne nv12_bpair;'
        'ldr r2,[sp,#36];cbz r2,nv12_wb;'
        'mov r0,r4;add r1,sp,#40;add r3,sp,#144;bl plut_blend_wb32;mov r4,r0;'
        'ldr r0,[sp,#28];add r1,sp,#72;add r3,sp,#176;bl plut_blend_wb32;str r0,[sp,#28];'
        'mov r0,r5;add r1,sp,#104;add r3,sp,#208;bl plut_blend_wb32;mov r5,r0;b nv12_bnext;'
        'nv12_wb:add r12,sp,#40;ldmia r12,{r0-r3,r6,r7,r9,r10};stmia r4!,{r0-r3,r6,r7,r9,r10};'
        'add r12,sp,#72;ldmia r12,{r0-r3,r6,r7,r9,r10};ldr r12,[sp,#28];stmia r12!,{r0-r3,r6,r7,r9,r10};str r12,[sp,#28];'
        'add r12,sp,#104;ldmia r12,{r0-r3,r6,r7,r9,r10};stmia r5!,{r0-r3,r6,r7,r9,r10};'
        'nv12_bnext:ldr r11,[sp,#24];subs r11,#32;str r11,[sp,#24];b nv12_burst;'

        # Tail loop for width % 32 (even pixels < 32)
        'nv12_tail:ldr r9,[sp,#24];ldr r12,[sp,#28];'
        'nv12_col:cmp r9,#0;beq nv12_row_end;'
        'ldrb r2,[r5,#0];ldrb r3,[r5,#1];lsls r2,r2,#8;orr r2,r2,r3,lsl #16;'
        'ldrb r0,[r4,#0];orr r0,r2,r0;ldr r10,[r8,r0,lsl #2];'
        'ldrb r0,[r4,#1];orr r0,r2,r0;ldr r11,[r8,r0,lsl #2];'
        'uxtb r6,r10;uxtb r0,r11;orr r6,r6,r0,lsl #8;'
        'ubfx r0,r10,#8,#8;ubfx r1,r11,#8,#8;add r0,r0,r1;str r0,[sp,#32];'
        'ubfx r0,r10,#16,#8;ubfx r1,r11,#16,#8;add r3,r0,r1;'
        'ldrb r0,[r12,#0];orr r0,r2,r0;ldr r10,[r8,r0,lsl #2];'
        'ldrb r0,[r12,#1];orr r0,r2,r0;ldr r11,[r8,r0,lsl #2];'
        'uxtb r0,r10;orr r6,r6,r0,lsl #16;uxtb r0,r11;orr r6,r6,r0,lsl #24;'
        'ldr r0,[sp,#32];ubfx r1,r10,#8,#8;add r0,r0,r1;ubfx r1,r11,#8,#8;add r0,r0,r1;adds r0,#2;lsrs r0,#2;'
        'ubfx r1,r10,#16,#8;add r3,r3,r1;ubfx r1,r11,#16,#8;add r3,r3,r1;adds r3,#2;lsrs r3,#2;'
        'orr r7,r0,r3,lsl #8;'
        'ldr r2,[sp,#36];cbz r2,nv12_twb;'
        'push {r12};'
        'ldrh r0,[r4];ldrh r1,[r12];orr r0,r0,r1,lsl #16;mov r1,r6;bl plut_blend_word;mov r6,r0;'
        'ldrh r0,[r5];mov r1,r7;bl plut_blend_word;mov r7,r0;'
        'pop {r12};'
        'nv12_twb:strh r6,[r4],#2;lsrs r6,r6,#16;strh r6,[r12],#2;'
        'strh r7,[r5],#2;'
        'subs r9,#2;b nv12_col;'
        'nv12_row_end:ldr r4,[sp,#16];ldr r5,[sp,#20];'
        'ldr r0,[sp,#0];add r4,r4,r0,lsl #1;ldr r0,[sp,#4];add r5,r5,r0;'
        'ldr r7,[sp,#12];subs r7,#2;str r7,[sp,#12];b nv12_row;'
        'nv12_done:ldr r1,[sp,#136];cmp r1,#512;blo nv12_exit;'
        f'movs r0,#{POP_DONE};bl plut_draw_popup;'
        'nv12_exit:movs r0,#2;add sp,#240;pop {r4-r11,pc};'
    )


def _split_asm(par_for, enabled=SPLIT_ENABLED, pipe_stage=0):
    """plut_split(r0=desc, r1=kernel index, r2=fmt, r3=stock image descriptor) -> worker strips.

    With the fused pipeline (pipe_stage, pipeline.py) the LUT is queued as a stage
    (plut_stage_fn, on whatever strip the pipeline hands it) for every image, and the result
    is the pipeline's par_for result; the kernel descriptor's word 28 (plane cacheable) goes
    into the stage flags with bit 0 (needs the chroma plane).

    Images of SPLIT_MIN_ROWS rows or more go through par_for in SPLIT_ROWS-row strips
    (plut_strip_fn); smaller ones run the kernel once as before. Strips never reach the
    kernel's popup paint (h < 512): the caller's strips paint it every 128 of their rows.
    Without par_for (no photo LUT menu state) the kernel runs once.

    plut_kcall(r0=desc, r1=index) tail-calls the kernel; the stage adds KERNEL_IN_PLACE when the
    strip says its rows are cached (pipeline.S_CACHED), for the kernels that skip the stack copies.
    """
    # Copy an aligned 48-byte call descriptor. LR is already saved in each caller.
    copy_desc = ('mov r0,r4;mov r1,sp;' +
                 'ldmia r0!,{r2,r3,r12,lr};stmia r1!,{r2,r3,r12,lr};' * 3)
    # Each participant owns its own byte. Set each bit once per image
    # to avoid a shared write on every strip when the path is unchanged.
    def note_path(label):
        return (f'add.w r1,r8,#{S_RUN};ldrb r2,[r4,r1];tst r2,r0;bne {label};'
                f'orrs r2,r0;strb r2,[r4,r1];{label}:')

    # Retain the split ABI (0..5, plus six when cached). A reduced table
    # starts with an offset directory regardless of its original file format.
    kernels = [f'plut_apply_{fmt}' + ('i_s3' if shift else suffix)
               for suffix in ('', 'i') for fmt in ('nv16', 'nv12') for shift in TABLE_SHIFTS]
    return (
        'plut_kcall:'
        + ''.join(f'cmp r1,#{i};beq.w {k};' for i, k in enumerate(kernels) if i)
        + f'b.w {kernels[0]};'

        # plut_strip_fn(r0=arg, r1=begin, r2=end, r3=who): rows [begin, end) of the image.
        'plut_strip_fn:push {r4-r8,lr};sub sp,#48;mov r4,r0;mov r5,r1;mov r8,r3;sub r6,r2,r1;'
        + copy_desc +
        'str r6,[sp,#12];ldr r3,[r4,#16];ldr r12,[r4,#0];mla r12,r5,r3,r12;str r12,[sp,#0];'
        f'mov r3,r5;ldr r0,[r4,#{S_FMT}];cmp r0,#2;it eq;lsreq r3,r3,#1;ldr r12,[r4,#20];mul r3,r3,r12;'
        f'ldr r12,[r4,#4];add r3,r3,r12;str r3,[sp,#4];mov r0,sp;ldr r1,[r4,#{S_KERNEL}];bl plut_kcall;'
        + note_path('sf_noted') +
        f'cmp r8,#0;bne sf_out;ldr r1,[r4,#{S_ROWS}];add r1,r1,r6;cmp r1,#128;blo sf_keep;'
        f'movs r1,#0;str r1,[r4,#{S_ROWS}];movs r0,#{POP_KEEP};bl plut_draw_popup;b sf_out;'
        f'sf_keep:str r1,[r4,#{S_ROWS}];sf_out:add sp,#48;pop {{r4-r8,pc}};'

        # plut_stage_fn(r0=arg, r1=strip, r2=who): the pipeline's strip (its own planes and pitches).
        'plut_stage_fn:push {r4-r8,lr};sub sp,#48;mov r4,r0;mov r5,r1;mov r8,r2;'
        # Only the last six descriptor words are unchanged. Build the
        # geometry directly from the strip, preserving the caller's width.
        'add r7,r4,#24;ldmia r7,{r0-r3,r12,lr};add r7,sp,#24;stmia r7,{r0-r3,r12,lr};'
        'ldmia r5,{r0-r3};strd r0,r1,[sp,#0];strd r2,r3,[sp,#16];'
        'ldr r6,[r5,#20];ldr r7,[r4,#8];strd r7,r6,[sp,#8];'
        f'mov r0,sp;ldr r1,[r4,#{S_KERNEL}];'
        f'ldr r2,[r5,#{pipeline.S_CACHED}];cmp r2,#0;it ne;addne r1,#{KERNEL_IN_PLACE};'
        'bl plut_kcall;'
        + note_path('sg_noted') +
        f'cmp r8,#0;bne sg_out;ldr r1,[r4,#{S_ROWS}];add r1,r1,r6;cmp r1,#128;blo sg_keep;'
        f'movs r1,#0;str r1,[r4,#{S_ROWS}];movs r0,#{POP_KEEP};bl plut_draw_popup;b sg_out;'
        f'sg_keep:str r1,[r4,#{S_ROWS}];sg_out:add sp,#48;pop {{r4-r8,pc}};'

        'plut_split:push {r4-r7,lr};sub sp,#68;mov r4,r0;mov r5,r1;mov r6,r2;mov r7,r3;'
        f'movs r1,#0;str r1,[sp,#{S_RUN}];'
        + ('' if enabled and par_for else 'b sp_one;') +
        ('' if not (enabled and pipe_stage) else
         copy_desc +
         f'str r5,[sp,#{S_KERNEL}];str r6,[sp,#{S_FMT}];movs r0,#0;str r0,[sp,#{S_ROWS}];bl plut_draw_popup;'
         'adr.w r0,plut_stage_fn;adds r0,#1;mov r1,sp;mov r2,r7;'
         'movs r3,#1;ldr r12,[r4,#28];cmp r12,#0;it ne;movne r3,#3;'
         f'cmp r12,#2;it eq;moveq r3,#{3 | pipeline.CACHED_READY};'
         + n(pipe_stage) +
         f'mov r4,r0;movs r0,#{POP_DONE};bl plut_draw_popup;mov r0,r4;b sp_out;') +
        f'ldr r0,[r4,#12];cmp r0,#{SPLIT_MIN_ROWS};blo sp_one;'
        + copy_desc +
        f'str r5,[sp,#{S_KERNEL}];str r6,[sp,#{S_FMT}];movs r0,#0;str r0,[sp,#{S_ROWS}];'
        'bl plut_draw_popup;'
        f'adr.w r0,plut_strip_fn;adds r0,#1;mov r1,sp;ldr r2,[r4,#12];movs r3,#{SPLIT_ROWS};'
        + (n(par_for) if par_for else '') +
        f'mov r4,r0;movs r0,#{POP_DONE};bl plut_draw_popup;mov r0,r4;b sp_out;'
        'sp_one:mov r0,r4;mov r1,r5;bl plut_kcall;'
        f'strb r0,[sp,#{S_RUN}];movs r0,#0;'
        f'sp_out:ldrb r1,[sp,#{S_RUN}];ldrb r2,[sp,#{S_RUN+1}];orr r1,r1,r2,lsl #2;add sp,#68;pop {{r4-r7,pc}};'
    )


def _nu_header_asm(reg, fail, skip_legacy=''):
    """Check NU20 metadata before treating its MP01 as a preview or loading its rows."""
    guard = ''
    if skip_legacy:
        # The v1 header can contain Direct ISP and/or RGB65. NU20 cannot.
        guard = (f'ldr r2,[{reg},#4];cmp r2,#{lut20.VERSION};beq {skip_legacy}_check;'
                 f'ldr r2,[{reg},#80];{c("r3", lut20.MAGIC)}cmp r2,r3;bne {skip_legacy};'
                 f'{skip_legacy}_check:')
    done = fail + '_hdr_done'
    fields = ((0, YF4_MAGIC), (4, lut20.VERSION), (8, YF4_HEADER_BYTES), (12, lut20.PAYLOAD_BYTES),
              (80, lut20.MAGIC), (84, lut20.ROWS), (88, lut20.PITCH), (92, lut20.KEYS),
              (MIPU_BLOCK_OFFSET, MIPU_MAGIC))
    return (guard + ''.join(f'ldr r2,[{reg},#{off}];{c("r3", val)}cmp r2,r3;bne {fail};'
                            for off, val in fields)
            + f'ldr r2,[{reg},#100];tst r2,#{MIPU_FLAG_VALID};beq {fail};'
            f'tst r2,#{MIPU_FLAG_DIRECT_ISP | MIPU_FLAG_RGB65};bne {fail};'
            # pack_hs01_block returns a zero block for mono or MP01-only previews.
            f'ldr r2,[{reg},#240];cmp r2,#0;it eq;ldreq r2,[{reg},#244];cmp r2,#0;beq {done};'
            f'ldr r2,[{reg},#240];{c("r3", HSL_MAGIC)}cmp r2,r3;bne {fail};{done}:'
            + (f'{skip_legacy}:' if skip_legacy else ''))


def _nu_sum_asm():
    """Update sum and prefix-of-sums on 64-byte blocks, modulo 2**32.
    Fold even/odd lanes as sum(prefix) = 2*(even_prefix + odd_prefix) - odd_sum.
    Include the incoming sum once per input word, including on the short first chunk.
    """
    assert LOAD_CHUNK % 64 == YF4_HEADER_BYTES % 64 == 0
    step = ('ldmia r0!,{r2-r7,r12,lr};' +
            ''.join(f'add r8,r8,{a};add r9,r9,{b};add r10,r10,r8;add r11,r11,r9;'
                    for a, b in (('r2', 'r3'), ('r4', 'r5'), ('r6', 'r7'), ('r12', 'lr'))))
    return ('nu_sum:sub r2,r1,r0;lsrs r2,r2,#2;mla r11,r2,r10,r11;push {r4-r11};'
            'movs r8,#0;movs r9,#0;movs r10,#0;movs r11,#0;nu_sum_loop:'
            + step * 2 + 'cmp r0,r1;blo nu_sum_loop;'
            'add r2,r8,r9;add r3,r10,r11;rsb r3,r9,r3,lsl #1;pop {r4-r11};'
            'add r10,r10,r2;add r11,r11,r3;')


def _pool_and_load_asm(mipu_buf):
    """plut_release_pool(r0=state) and plut_ensure_loaded(r0=state, r1=slot) -> 1 or error."""
    assert LOAD_CHUNK == 4 * lut20.KEYS
    return (
        'plut_release_pool:push {r4-r5,lr};mov r4,r0;'
        f'ldr r5,[r4,#{ST_WRAPPER}];cmp r5,#0;beq rel_done;'
        f'ldr r1,[r4,#{ST_POOL_IDX}];movs r2,#0;'
        f'str r2,[r4,#{ST_WRAPPER}];str r2,[r4,#{ST_TABLE}];str r2,[r4,#{ST_LOADED_SLOT}];'
        f'dmb sy;mov r0,r5;{n(POOL_FREE)}'
        'rel_done:pop {r4-r5,pc};'

        'plut_ensure_loaded:push {r4-r11,lr};sub sp,#544;'
        'mov r4,r0;mov r5,r1;'
        f'ldr r6,[r4,#{ST_TABLE}];cmp r6,#0;beq probe_file;'
        f'ldr r0,[r4,#{ST_LOADED_SLOT}];cmp r0,r5;beq load_hit;'

        # Open A:\Z30\LUT\LUT%02d.YF4 (or legacy LUT%d.YF4 for 1..9) via shared helper.
        'probe_file:'
        f'movs r0,#0;str r0,[r4,#{ST_LOADED_SLOT}];'
        f'{c("r0", MS_CLOCK)}ldr r9,[r0];'
        'mov r0,r5;bl plut_open_slot;'
        f'mov r8,r0;cmp r8,#0;bge open_ok;movs r0,#{R_FS_OPEN};b load_exit;'
        'open_ok:movs r0,#0;str r0,[sp,#536];'
        f'mov r0,r8;movs r1,#0;movs r2,#2;add r3,sp,#536;{n(FS_SEEK)}'
        'str r8,[sp,#540];str r9,[sp,#512];'
        f'ldr r0,[sp,#536];{c("r1", YF4_FILE_BYTES)}cmp r0,r1;beq size_512;'
        f'{c("r1", YF4_RGB65_FILE_BYTES)}cmp r0,r1;beq size_1024;'
        f'{c("r1", lut20.FILE_BYTES)}cmp r0,r1;beq size_nu;'
        f'mov r0,r8;{n(FS_CLOSE)}movs r0,#{R_FS_SIZE};b load_exit;'
        # A compact buffer is never reused for a legacy file or vice versa.
        f'size_nu:cmp r6,#0;beq alloc_nu;ldr r0,[r4,#{ST_SHIFT}];cmp r0,#{NU20};bne from_legacy;'
        'sub r6,r6,#512;b seek_nu;'
        'from_legacy:mov r0,r4;bl plut_release_pool;'
        f'alloc_nu:movs r0,#{NU20};str r0,[sp,#528];{c("r1", lut20.FILE_BYTES)}b tier_size;'
        f'size_512:movw r0,#{YF4_HEADER_BYTES};str r0,[sp,#508];b size_classic;'
        f'size_1024:movw r0,#{RGB65_FILE_BYTES};str r0,[sp,#508];'
        f'size_classic:cmp r6,#0;beq need_alloc;ldr r0,[r4,#{ST_SHIFT}];cmp r0,#{NU20};bne size_ok;'
        'mov r0,r4;bl plut_release_pool;'
        # Only legacy files can be downsampled by seeking to Cr planes.
        f'need_alloc:movs r0,#{MIN_TABLE_SHIFT};str r0,[sp,#528];'
        f'tier_loop:ldr r0,[sp,#528];lsls r0,r0,#1;{c("r1", YF4_PAYLOAD_BYTES)}lsrs r1,r1,r0;'
        f'cmp r0,#0;beq tier_size;{c("r2", LOAD_CHUNK)}add r1,r1,r2;'
        f'tier_size:str r1,[sp,#532];movs r7,#0;movs r9,#{R_POOL_NO_AVAIL};'
        'pool_scan:cmp r7,#0x50;bhs pool_scan_fail;'
        f'mov r0,r7;{n(POOL_INACTIVE)}cmp r0,#0;bne pool_next;'
        f'mov r0,r7;ldr r1,[sp,#532];{n(POOL_AVAIL)}cmp r0,#1;blo pool_next;'
        f'{c("r0", POOL_OWNER_TAG)}mov r1,r7;ldr r2,[sp,#532];{n(POOL_ALLOC)}'
        f'cmp r0,#0;bne got_wrapper;movs r9,#{R_POOL_ALLOC_NULL};b pool_next;'
        'got_wrapper:mov r8,r0;ldr r1,[r8,#4];cmp r1,#0;beq bad_range;'
        'ldr r6,[r1,#0];ldr r2,[r1,#4];'
        'ldr r3,[sp,#532];cmp r2,r3;blo bad_range;'
        f'{c("r3", POOL_DRAM_LO)}cmp r6,r3;blo bad_range;'
        f'{c("r3", POOL_DRAM_HI)}ldr r2,[sp,#532];subs r3,r3,r2;cmp r6,r3;bhi bad_range;'
        'tst r6,#0x3f;bne bad_range;'
        f'mov r0,r6;add r1,r0,#0x1000;ldr r2,[sp,#528];cmp r2,#{NU20};bne check_span;'
        'ldr r1,[sp,#532];add r1,r1,r0;check_span:movs r2,#0;bl plut_check_pages;'
        'cmp r0,#2;beq pool_cached;cmp r0,#3;bne bad_page;pool_cached:'
        f'ldr r0,[sp,#528];str r0,[r4,#{ST_SHIFT}];'
        f'str r8,[r4,#{ST_WRAPPER}];str r7,[r4,#{ST_POOL_IDX}];str r6,[r4,#{ST_TABLE}];dmb sy;'
        f'ldr r8,[sp,#540];ldr r9,[sp,#512];cmp r0,#{NU20};bne size_ok;'
        f'add r1,r6,#512;str r1,[r4,#{ST_TABLE}];b seek_nu;'
        f'bad_range:movs r9,#{R_POOL_RANGE};b free_try_next;'
        f'bad_page:movs r9,#{R_POOL_PAGE};'
        f'free_try_next:mov r0,r8;mov r1,r7;{n(POOL_FREE)}'
        'pool_next:adds r7,#1;b pool_scan;'
        f'pool_scan_fail:ldr r0,[sp,#528];adds r0,#1;str r0,[sp,#528];cmp r0,#{len(TABLE_SHIFTS)};blo tier_loop;'
        f'ldr r0,[sp,#540];{n(FS_CLOSE)}mov r0,r9;b load_exit;'

        'size_ok:movs r0,#0;str r0,[sp,#536];'
        f'mov r0,r8;movs r1,#0;movs r2,#0;add r3,sp,#536;{n(FS_SEEK)}'
        # Read 512-byte header into 64B-aligned pool buffer r6 with cache maintenance (FS_READ uses DMA!),
        # then extract optional 'MP01' + 'HS01' preview blocks at +0x60 before streaming the 64 MiB payload.
        f'mov r0,r6;movw r1,#{YF4_HEADER_BYTES};{n(CACHE_CLEAN_INVALIDATE)}'
        f'movs r0,#0;str r0,[sp,#536];mov r0,r8;mov r1,r6;movw r2,#{YF4_HEADER_BYTES};add r3,sp,#536;{n(FS_READ)}'
        f'cmp r0,#0;bne read_fail;ldr r0,[sp,#536];cmp r0,#{YF4_HEADER_BYTES};bne read_fail;'
        f'mov r0,r6;movw r1,#{YF4_HEADER_BYTES};{n(CACHE_CLEAN_INVALIDATE)}'
        f'ldr r0,[r6,#4];cmp r0,#{lut20.VERSION};beq read_fail;'
        f'ldr r0,[r6,#80];{c("r1", lut20.MAGIC)}cmp r0,r1;beq read_fail;'
        f'{c("r2", mipu_buf)}movs r0,#0;str r0,[r2,#0];str r0,[r2,#{MIPU_TOTAL_BYTES}];dmb sy;'
        f'ldr r0,[r6,#{MIPU_BLOCK_OFFSET}];{c("r1", MIPU_MAGIC)}cmp r0,r1;bne no_mipu_hdr;'
        f'add r0,r6,#{MIPU_BLOCK_OFFSET + 4};adds r1,r2,#4;movs r3,#{(MIPU_TOTAL_BYTES - 4) // 4};'
        'mipu_cp:ldr r7,[r0],#4;str r7,[r1],#4;subs r3,#1;bne mipu_cp;'
        f'dmb sy;{c("r0", MIPU_MAGIC)}str r0,[r2,#0];dmb sy;'
        'no_mipu_hdr:'
        # For 1024-byte RGB65 headers, read the second 512-byte block (RG01 + pad) so file offset lands at +0x400.
        f'ldr r0,[sp,#508];movw r1,#{RGB65_FILE_BYTES};cmp r0,r1;bne no_rg01_hdr;'
        f'mov r0,r6;movw r1,#{YF4_HEADER_BYTES};{n(CACHE_CLEAN_INVALIDATE)}'
        f'movs r0,#0;str r0,[sp,#536];mov r0,r8;mov r1,r6;movw r2,#{YF4_HEADER_BYTES};add r3,sp,#536;{n(FS_READ)}'
        f'cmp r0,#0;bne read_fail;ldr r0,[sp,#536];cmp r0,#{YF4_HEADER_BYTES};bne read_fail;'
        f'mov r0,r6;movw r1,#{YF4_HEADER_BYTES};{n(CACHE_CLEAN_INVALIDATE)}'
        f'ldr r0,[r6,#0];{c("r1", RGB65_MAGIC)}cmp r0,r1;bne no_rg01_hdr;'
        f'{c("r2", mipu_buf)}mov r0,r6;add r1,r2,#{MIPU_TOTAL_BYTES};movs r3,#{RGB65_BLOCK_BYTES // 4};'
        'rg01_cp:ldr r7,[r0],#4;str r7,[r1],#4;subs r3,#1;bne rg01_cp;dmb sy;'
        'no_rg01_hdr:'
        # Stream 64 MiB payload in 256 KiB chunks directly into image-pool buffer r6.
        'movs r0,#0;bl plut_draw_popup;'
        f'ldr r0,[r4,#{ST_SHIFT}];cmp r0,#0;bne small_load;'
        'movs r7,#0;'
        f'chunk_loop:{c("r0", YF4_PAYLOAD_BYTES)}cmp r7,r0;bhs chunks_done;'
        f'add r0,r6,r7;{c("r1", LOAD_CHUNK)}{n(CACHE_CLEAN_INVALIDATE)}'
        f'movs r0,#0;str r0,[sp,#536];mov r0,r8;add r1,r6,r7;{c("r2", LOAD_CHUNK)}add r3,sp,#536;{n(FS_READ)}'
        f'cmp r0,#0;bne read_fail;ldr r0,[sp,#536];{c("r1", LOAD_CHUNK)}cmp r0,r1;bne read_fail;'
        f'add r0,r6,r7;{c("r1", LOAD_CHUNK)}{n(CACHE_CLEAN_INVALIDATE)}'
        + _fold_chunk() +
        f'{c("r0", LOAD_CHUNK)}add r7,r7,r0;'
        f'movs r0,#{POP_KEEP};bl plut_draw_popup;tst r7,#0x003c0000;bne chunk_loop;movs r0,#1;{n(RTOS_SLEEP)}b chunk_loop;'
        # During downsampling use the first 256 KiB for DMA and store
        # selected rows after it. Once the last plane is read, reuse the
        # same staging block as a word-offset directory. No extra pool bytes.
        'small_load:str r0,[sp,#520];str r6,[sp,#516];'
        f'add r1,r6,#{LOAD_CHUNK};str r1,[sp,#524];movs r7,#0;'
        'sl_plane:ldr r0,[sp,#520];mov.w r1,#256;lsrs r1,r1,r0;cmp r7,r1;bhs sl_index;'
        'lsl r1,r7,r0;lsls r1,r1,#18;ldr r2,[sp,#508];add r1,r1,r2;'
        # FS_SEEK's r0 is not a status (the firmware's own reader at 0x10595570 never checks it;
        # on the camera it is nonzero after a good seek): the full-size read below checks the load.
        f'movs r0,#0;str r0,[sp,#536];mov r0,r8;movs r2,#0;add r3,sp,#536;{n(FS_SEEK)}'
        f'ldr r0,[sp,#516];{c("r1", LOAD_CHUNK)}{n(CACHE_CLEAN_INVALIDATE)}'
        f'movs r0,#0;str r0,[sp,#536];mov r0,r8;ldr r1,[sp,#516];{c("r2", LOAD_CHUNK)}add r3,sp,#536;{n(FS_READ)}'
        f'cmp r0,#0;bne read_fail;ldr r0,[sp,#536];{c("r1", LOAD_CHUNK)}cmp r0,r1;bne read_fail;'
        f'ldr r0,[sp,#516];{c("r1", LOAD_CHUNK)}{n(CACHE_CLEAN_INVALIDATE)}'
        'ldr r2,[sp,#520];mov.w r3,#256;lsrs r3,r3,r2;str r3,[sp,#512];'
        'mov.w r12,#1024;lsl r12,r12,r2;ldr r0,[sp,#516];ldr r1,[sp,#524];'
        'sl_row:mov r2,r0;add r0,r0,r12;add r3,r2,#1024;'
        # Duplicate Cr like NU20, even for legacy entries with garbage in byte 3.
        'push {r4,r5};sl_word:ldmia r2!,{r6,r10,r11,lr};'
        'lsr.w r4,r6,#16;lsr.w r5,r10,#16;bfi r6,r4,#24,#8;bfi r10,r5,#24,#8;'
        'lsr.w r4,r11,#16;lsr.w r5,lr,#16;bfi r11,r4,#24,#8;bfi lr,r5,#24,#8;'
        'stmia r1!,{r6,r10,r11,lr};cmp r2,r3;blo sl_word;pop {r4,r5};'
        'ldr r3,[sp,#512];subs r3,#1;str r3,[sp,#512];bne sl_row;'
        'str r1,[sp,#524];adds r7,#1;'
        f'movs r0,#{POP_KEEP};bl plut_draw_popup;tst r7,#15;bne sl_plane;movs r0,#1;{n(RTOS_SLEEP)}b sl_plane;'

        'sl_index:ldr r6,[sp,#516];movs r1,#0;cmp r0,#1;bne sl_dir2;'
        + ''.join(f'sl_dir{s}:ubfx r2,r1,#{s},#{8-s};lsr.w r3,r1,#{8+s};'
                  f'orr.w r2,r2,r3,lsl #{8-s};lsl.w r2,r2,#8;add.w r2,r2,#65536;'
                  f'str r2,[r6],#4;adds r1,#1;cmp r1,#65536;blo sl_dir{s};b chunks_done;'
                  for s in (1, 2)) +

        # NU20 reads exactly 80 aligned chunks including the header. Keep both
        # checksums in callee-saved registers. No directory entry is used until
        # range, row alignment, metadata and payload checks have passed.
        'seek_nu:movs r0,#0;str r0,[sp,#536];'
        f'mov r0,r8;movs r1,#0;movs r2,#0;add r3,sp,#536;{n(FS_SEEK)}'
        'movs r0,#0;bl plut_draw_popup;movs r7,#0;mov.w r10,#0;mov.w r11,#0;'
        f'nu_read:add r0,r6,r7;{c("r1", LOAD_CHUNK)}{n(CACHE_CLEAN_INVALIDATE)}'
        f'movs r0,#0;str r0,[sp,#536];mov r0,r8;add r1,r6,r7;{c("r2", LOAD_CHUNK)}add r3,sp,#536;{n(FS_READ)}'
        f'cmp r0,#0;bne read_fail;ldr r0,[sp,#536];{c("r1", LOAD_CHUNK)}cmp r0,r1;bne read_fail;'
        f'add r0,r6,r7;{c("r1", LOAD_CHUNK)}{n(CACHE_CLEAN_INVALIDATE)}'
        f'add r0,r6,r7;add.w r1,r0,#{LOAD_CHUNK};cmp r7,#0;bne nu_sum;'
        + _nu_header_asm('r6', 'read_fail') +
        'add r0,r0,#512;'
        + _nu_sum_asm() +
        f'add.w r7,r7,#{LOAD_CHUNK};movs r0,#{POP_KEEP};bl plut_draw_popup;'
        f'tst r7,#0x003c0000;bne nu_read;movs r0,#1;{n(RTOS_SLEEP)}'
        f'cmp r7,#{lut20.FILE_BYTES};blo nu_read;'
        'ldr r0,[r6,#504];cmp r10,r0;bne read_fail;ldr r0,[r6,#508];cmp r11,r0;bne read_fail;'
        # 257 is odd. Its inverse mod 2**32 maps valid offsets uniquely
        # to 0..ROWS-1, rejecting out-of-range and misaligned rows in one compare.
        f'add r0,r6,#512;add r1,r0,#{lut20.KEYS*4};movw r10,#{lut20.ROWS};'
        f'{c("r11", pow(lut20.PITCH, -1, 1 << 32))}'
        f'nu_map:ldr r2,[r0],#4;sub.w r2,r2,#{lut20.KEYS};'
        'mul r3,r2,r11;cmp r3,r10;bhs read_fail;'
        'cmp r0,r1;blo nu_map;'
        # Publish the new classic preview only when the complete file is ready.
        f'{c("r2", mipu_buf)}movs r0,#0;str r0,[r2];str r0,[r2,#{MIPU_TOTAL_BYTES}];dmb sy;'
        f'add r0,r6,#{MIPU_BLOCK_OFFSET+4};adds r1,r2,#4;movs r3,#{(MIPU_TOTAL_BYTES-4)//4};'
        'nu_mp:ldr r7,[r0],#4;str r7,[r1],#4;subs r3,#1;bne nu_mp;'
        f'dmb sy;{c("r0",MIPU_MAGIC)}str r0,[r2];'
        'chunks_done:'
        f'movs r0,#{POP_DONE};bl plut_draw_popup;'
        f'mov r0,r8;{n(FS_CLOSE)}'
        f'dmb sy;str r5,[r4,#{ST_LOADED_SLOT}];'
        f'{c("r0", MS_CLOCK)}ldr r0,[r0];subs r0,r0,r9;str r0,[r4,#{ST_LOAD_MS}];'
        # Also return the residency flag. Never infer it from elapsed ms.
        'movs r1,#0;b load_ok;load_hit:movs r1,#64;load_ok:movs r0,#1;b load_exit;'
        f'read_fail:movs r0,#{POP_DONE};bl plut_draw_popup;mov r0,r8;{n(FS_CLOSE)}mov r0,r4;bl plut_release_pool;movs r0,#{R_FS_READ};'
        'load_exit:add sp,#544;pop {r4-r11,pc};'
    )


def _slot_cache_and_hud_asm(mipu_buf, cache_addr, hdr_buf, off_str, empty_str,
                            font_addr, hud_state, ensure, plut_get, is_card, stock_snap,
                            hud_pixels=0, hud_desc=0, picker_desc=0):
    """Shared slot open/scan/preview/name/step helpers + flicker-free OpenVG live-view HUD & Picker."""
    hx, hy, hw, hh = hud_art.HUD_X, hud_art.HUD_Y, hud_art.HUD_W, hud_art.HUD_H
    htx, hty = hud_art.HUD_TEXT_X, hud_art.HUD_TEXT_Y
    px, py, pw, ph = hud_art.PICKER_X, hud_art.PICKER_Y, hud_art.PICKER_W, hud_art.PICKER_H
    ptx, pty, p_max = hud_art.PICKER_TEXT_X, hud_art.PICKER_TEXT_Y, hud_art.PICKER_MAX_CHARS
    pt_x0, pt_y, pt_w, pt_h = hud_art.PICKER_TILE_X0, hud_art.PICKER_TILE_Y, hud_art.PICKER_TILE_W, hud_art.PICKER_TILE_H
    pt_step, pt_n = hud_art.PICKER_TILE_STEP, hud_art.PICKER_TILES
    g_step, g_h = hud_art.GLYPH_STEP, hud_art.GLYPH_H
    first_ch, max_ch = hud_art.FIRST_CHAR, hud_art.HUD_MAX_CHARS
    timeout_ms = hud_art.HUD_TIMEOUT_MS
    # RGBA8888 (little-endian 0xAABBGGRR, same as ready_banner_image.py):
    bg_rgba = 0xE2121212
    pk_bot_rgba = 0xE8101010
    bd_rgba = 0xFFD0D0D0
    fg_rgba = 0xFFFFFFFF
    sel_bg_rgba = 0xFF00D2FF   # Nikon yellow (R=0xFF, G=0xD2, B=0x00, A=0xFF)
    sel_fg_rgba = 0xFF101010
    tile_bg_rgba = 0xFF282828
    tile_bd_rgba = 0xFF787878

    # Direct builds: once, BOOT_LOAD_AFTER_MS into the UI, load the saved LUT's preview; until
    # then draw nothing. Once boot_done (+8) is set, go on to the HUD / picker drawing.
    flash_boot = '' if is_card else (
        f'ldr r0,[r4,#8];cmp r0,#0;bne ht_vg;'
        f'{c("r0", MS_CLOCK)}ldr r0,[r0];{c("r1", BOOT_LOAD_AFTER_MS)}cmp r0,r1;blo ht_done;'
        f'{c("r0", VG_UI_PHASE)}ldrb r0,[r0];cmp r0,#1;beq ht_fb_ph;cmp r0,#2;bne ht_done;'
        'ht_fb_ph:add r5,r4,#8;ldrex r0,[r5];cmp r0,#0;bne ht_fb_clrex;'
        'movs r1,#1;strex r2,r1,[r5];cmp r2,#0;bne ht_done;dmb sy;'
        f'{n(ensure)}cmp r0,#0;beq ht_done;'
        # Fill the slot cache here (IMU task) so no UI path ever scans the card.
        'movs r0,#0;bl plut_scan_slots;'
        f'{n(plut_get)}cmp r0,#0;beq ht_done;'
        'mov r5,r0;ldr r1,[r5,#0];cmp r1,#0;beq ht_done;'
        f'cmp r1,#{LUT_SLOTS};bhi ht_done;'
        'mov r0,r5;movs r2,#0;bl plut_apply_preview;b ht_done;'
        'ht_fb_clrex:clrex;b ht_done;'
    )

    return (
        # Share the header guard with boot, which has a tight 640-byte slot.
        'plut_check_header:'
        + _nu_header_asm('r0', 'ph_bad', 'ph_ok') +
        'movs r0,#1;bx lr;ph_bad:movs r0,#0;bx lr;'

        # plut_open_slot(r0=slot 1..16) -> r0=fd (<0 on failure).
        # Tries A:\Z30\LUT\LUT%02d.YF4 first; falls back to legacy LUT%d.YF4 for 1..9.
        'plut_open_slot:push {r4,lr};sub sp,#24;mov r4,r0;'
        f'cmp r4,#1;blo os_fail;cmp r4,#{LUT_SLOTS};bhi os_fail;'
        'mov r0,sp;'
        + c('r1', int.from_bytes(b'A:\\Z', 'little')) + 'str r1,[r0,#0];'
        + c('r1', int.from_bytes(b'30\\L', 'little')) + 'str r1,[r0,#4];'
        + c('r1', int.from_bytes(b'UT\\L', 'little')) + 'str r1,[r0,#8];'
        + c('r1', int.from_bytes(b'UT00', 'little')) + 'str r1,[r0,#12];'
        + c('r1', int.from_bytes(b'.YF4', 'little')) + 'str r1,[r0,#16];'
        'movs r1,#0;strb r1,[r0,#20];'
        'movs r1,#10;udiv r2,r4,r1;mls r3,r2,r1,r4;'
        'adds r2,#48;strb r2,[r0,#14];adds r3,#48;strb r3,[r0,#15];'
        f'movs r1,#0;movs r2,#0x20;{n(FS_OPEN)}'
        'cmp r0,#0;bge os_done;'
        'cmp r4,#9;bhi os_done;'
        'mov r0,sp;'
        + c('r1', int.from_bytes(b'UT0.', 'little')) + 'str r1,[r0,#12];'
        + c('r1', int.from_bytes(b'YF4\x00', 'little')) + 'str r1,[r0,#16];'
        'add r1,r4,#48;strb r1,[r0,#14];'
        f'movs r1,#0;movs r2,#0x20;{n(FS_OPEN)}b os_done;'
        'os_fail:mvn r0,#0;'
        'os_done:add sp,#24;pop {r4,pc};'

        # plut_scan_slots(r0=force) -> r0=found_count.
        # Bit 1 of cache_addr[0] is an atomic CAS lock preventing concurrent DMA into hdr_buf.
        'plut_scan_slots:push {r4-r10,lr};sub sp,#16;'
        f'{c("r4", cache_addr)}'
        'cmp r0,#0;bne sc_try_lock;'
        'ldr r1,[r4,#0];tst r1,#1;beq sc_try_lock;'
        'lsrs r0,r1,#8;b sc_ret;'
        'sc_try_lock:ldrex r1,[r4];tst r1,#2;bne sc_busy;'
        'orr r2,r1,#2;strex r3,r2,[r4];cmp r3,#0;bne sc_try_lock;dmb sy;'
        'cmp r0,#0;bne sc_start;'
        'tst r1,#1;beq sc_start;'
        'str r1,[r4];dmb sy;lsrs r0,r1,#8;b sc_ret;'
        'sc_busy:clrex;ldr r0,[r4,#0];lsrs r0,r0,#8;b sc_ret;'
        'sc_start:movs r5,#1;movs r10,#0;'
        f'sc_loop:cmp r5,#{LUT_SLOTS};bhi sc_done;'
        f'subs r0,r5,#1;movw r1,#{CACHE_ENTRY_BYTES};mul r0,r0,r1;adds r0,#4;add r6,r4,r0;'
        'movs r0,#0;str r0,[r6,#0];str r0,[r6,#36];'
        f'str r0,[r6,#{36 + MIPU_TOTAL_BYTES}];'
        'mov r0,r5;bl plut_open_slot;mov r7,r0;cmp r7,#0;blt sc_empty;'
        f'{c("r8", hdr_buf)}mov r0,r8;movw r1,#{YF4_HEADER_BYTES};{n(CACHE_CLEAN_INVALIDATE)}'
        f'movs r0,#0;str r0,[sp,#0];mov r0,r7;mov r1,r8;movw r2,#{YF4_HEADER_BYTES};mov r3,sp;{n(FS_READ)}'
        f'cmp r0,#0;bne sc_close_empty;ldr r0,[sp,#0];cmp r0,#{YF4_HEADER_BYTES};bne sc_close_empty;'
        f'mov r0,r8;movw r1,#{YF4_HEADER_BYTES};{n(CACHE_CLEAN_INVALIDATE)}'
        f'ldr r0,[r8,#0];{c("r1", YF4_MAGIC)}cmp r0,r1;bne sc_close_empty;'
        'mov r0,r8;bl plut_check_header;cmp r0,#0;beq sc_close_empty;'
        # Valid YF4 header: copy up to 31 printable ASCII chars from +48..+78 into entry+4.
        'movs r9,#1;add r0,r8,#48;adds r1,r6,#4;movs r2,#0;'
        'sc_ncp:ldrb r3,[r0,r2];cmp r3,#0;beq sc_nend;'
        'cmp r3,#0x20;blo sc_nend;cmp r3,#0x7e;bhi sc_nend;'
        'strb r3,[r1,r2];adds r2,#1;cmp r2,#31;blo sc_ncp;'
        # Trim trailing spaces so padded header fields do not trigger font truncation.
        'sc_nend:cmp r2,#0;beq sc_nterm;subs r3,r2,#1;ldrb r3,[r1,r3];cmp r3,#0x20;bne sc_nterm;subs r2,#1;b sc_nend;'
        'sc_nterm:movs r3,#0;strb r3,[r1,r2];'
        'cmp r2,#0;bne sc_mipu;'
        # Empty header title: fill default "LUT XX".
        + c('r0', int.from_bytes(b'LUT ', 'little')) + 'str r0,[r1,#0];'
        'movs r2,#10;udiv r3,r5,r2;mls r0,r3,r2,r5;'
        'adds r3,#48;strb r3,[r1,#4];adds r0,#48;strb r0,[r1,#5];movs r0,#0;strb r0,[r1,#6];'
        # Optional MP01 (144 B) + HS01 (264 B) preview blocks at +0x60 (408 bytes total).
        f'sc_mipu:ldr r0,[r8,#{MIPU_BLOCK_OFFSET}];{c("r1", MIPU_MAGIC)}cmp r0,r1;bne sc_close_ok;'
        f'add r0,r8,#{MIPU_BLOCK_OFFSET};adds r1,r6,#36;movs r2,#{MIPU_TOTAL_BYTES // 4};'
        'sc_mcp:ldr r3,[r0],#4;str r3,[r1],#4;subs r2,#1;bne sc_mcp;'
        'orr r9,r9,#2;'
        # Optional RG01 (400 B, 3x65-pt RGB curve) at file offset +0x200 when MIPU_FLAG_RGB65 is set.
        f'ldr r0,[r8,#{MIPU_BLOCK_OFFSET + 4}];tst r0,#{MIPU_FLAG_RGB65};beq sc_close_ok;'
        f'mov r0,r8;movw r1,#{RGB65_BLOCK_BYTES};{n(CACHE_CLEAN_INVALIDATE)}'
        f'movs r0,#0;str r0,[sp,#0];mov r0,r7;mov r1,r8;movw r2,#{RGB65_BLOCK_BYTES};mov r3,sp;{n(FS_READ)}'
        f'cmp r0,#0;bne sc_close_ok;ldr r0,[sp,#0];cmp r0,#{RGB65_BLOCK_BYTES};bne sc_close_ok;'
        f'mov r0,r8;movw r1,#{RGB65_BLOCK_BYTES};{n(CACHE_CLEAN_INVALIDATE)}'
        f'ldr r0,[r8,#0];{c("r1", RGB65_MAGIC)}cmp r0,r1;bne sc_close_ok;'
        f'mov r0,r8;add r1,r6,#{36 + MIPU_TOTAL_BYTES};movs r2,#{RGB65_BLOCK_BYTES // 4};'
        'sc_rcp:ldr r3,[r0],#4;str r3,[r1],#4;subs r2,#1;bne sc_rcp;'
        f'sc_close_ok:mov r0,r7;{n(FS_CLOSE)}'
        'sc_store:str r9,[r6,#0];adds r10,#1;b sc_next;'
        f'sc_close_empty:mov r0,r7;{n(FS_CLOSE)}'
        # Missing/invalid file: store "(Empty)" in name field.
        f'sc_empty:{c("r0", empty_str)}adds r1,r6,#4;movs r2,#0;'
        'sc_ecp:ldrb r3,[r0,r2];strb r3,[r1,r2];adds r2,#1;cmp r3,#0;bne sc_ecp;'
        'sc_next:adds r5,#1;b sc_loop;'
        'sc_done:lsls r0,r10,#8;orr r0,r0,#1;str r0,[r4,#0];dmb sy;mov r0,r10;'
        'sc_ret:add sp,#16;pop {r4-r10,pc};'

        # plut_apply_preview(r0=state, r1=slot, r2=flags) -> r0=1 if applied/OFF, 0 if empty/invalid.
        # Instant (<1ms) MIPU preview update from RAM cache + LV_REFRESH/LV_COMMIT; never loads 64 MiB.
        # flags bit 0 (UI callers: menu page, i menu, Fn+dial): never touch the card, sleep or
        # call PROP_SET; LV_REFRESH + LV_COMMIT push the bumped mipu_gen to the live view.
        'plut_apply_preview:push {r3-r9,lr};mov r4,r0;mov r5,r1;mov r9,r2;'
        f'{c("r8", mipu_buf)}'
        'cmp r5,#0;bne ap_slot;'
        'movs r0,#0;str r0,[r8,#0];dmb sy;'
        'tst r9,#1;bne ap_ref_ok;'
        'cmp r4,#0;beq ap_ref_ok;'
        f'ldr r0,[r4,#{ST_WRAPPER}];cmp r0,#0;beq ap_ref_ok;'
        f'add r6,r4,#{ST_BUSY};ldrex r0,[r6];cmp r0,#0;bne ap_clrex;'
        'movs r1,#1;strex r2,r1,[r6];cmp r2,#0;bne ap_ref_ok;dmb sy;'
        'mov r0,r4;bl plut_release_pool;dmb sy;movs r0,#0;str r0,[r6];b ap_ref_ok;'
        'ap_clrex:clrex;'
        'ap_ref_ok:movs r7,#1;b ap_refresh;'
        f'ap_slot:cmp r5,#{LUT_SLOTS};bhi ap_fail;'
        f'{c("r6", cache_addr)}ldr r0,[r6,#0];tst r0,#1;bne ap_cached;'
        'tst r9,#1;bne ap_fail;'
        'movs r0,#0;bl plut_scan_slots;'
        f'ap_cached:subs r0,r5,#1;movw r1,#{CACHE_ENTRY_BYTES};mul r0,r0,r1;adds r0,#4;add r6,r6,r0;'
        'ldr r7,[r6,#0];movs r0,#0;str r0,[r8,#0];dmb sy;'
        'tst r7,#2;beq ap_clr_done;'
        f'adds r0,r6,#40;adds r1,r8,#4;movs r2,#{(MIPU_EXT_TOTAL_BYTES - 4) // 4};'
        'ap_cp:ldr r3,[r0],#4;str r3,[r1],#4;subs r2,#1;bne ap_cp;'
        f'dmb sy;{c("r0", MIPU_MAGIC)}str r0,[r8,#0];dmb sy;'
        'ap_clr_done:and r7,r7,#1;'
        # Bump mipu_gen. Never sleep or call PROP_SET(0x0526) during standby/early boot
        # (VG_UI_PHASE not in {1, 2}) or while inside the i-menu (VG_VIEW_KIND == 3, where
        # calling PROP_SET from the UI task can re-enter/stall the i-menu; 60Hz LV MIPU picks
        # up mipu_gen on the very next frame with zero stall).
        f'ap_refresh:{c("r4", stock_snap)}ldr r0,[r4,#{SNAP_GEN}];adds r0,#1;str r0,[r4,#{SNAP_GEN}];'
        f'{c("r1", stock_snap + STOCK_SNAP_BYTES)}str r0,[r1,#{SNAP_GEN}];dmb sy;mov r5,r0;'
        f'{c("r0", VG_UI_PHASE)}ldrb r0,[r0];cmp r0,#1;beq ap_ph_ok;cmp r0,#2;bne ap_ret;'
        # UI callers (i-menu dial, picker, Fn+dial, menu page) in live view: the stock Picture
        # Control nudge right away (user choice 2026-12-09). The tone / chroma tables only take
        # when the live view's own reconfigure writes them (device counters: tables written
        # during a running live view, ours or the stock's inside its apply, never showed; the
        # CMAT register did). LV_REFRESH / LV_COMMIT from the UI task raced the live-view task
        # (odd colours, freezes), so only the property changes here.
        'ap_ph_ok:tst r9,#1;bne ap_nudge;'
        'ap_task:'
        f'{c("r0", VG_VIEW_KIND)}ldrb r0,[r0];cmp r0,#{IMENU_VIEW};beq ap_ret;'
        f'ldr r0,[r4,#{SNAP_FLAGS}];tst r0,#1;beq ap_nudge;'
        'movs r6,#3;'
        f'ap_wait:movs r0,#6;{n(RTOS_SLEEP)}'
        f'ldr r0,[r4,#{SNAP_APPLIED}];cmp r0,r5;beq ap_ret;'
        'subs r6,#1;bne ap_wait;'
        f'ap_nudge:{c("r0", PICTURE_CONTROL_KEY)}{n(PROP_GET)}mov r6,r0;'
        f'movs r1,#1;cmp r6,#1;it eq;moveq r1,#2;{c("r0", PICTURE_CONTROL_KEY)}{n(PROP_SET)}'
        f'movs r0,#20;{n(RTOS_SLEEP)}'
        f'{c("r0", PICTURE_CONTROL_KEY)}mov r1,r6;{n(PROP_SET)}'
        'ap_ret:mov r0,r7;pop {r3-r9,pc};'
        'ap_fail:movs r0,#0;pop {r3-r9,pc};'


        # plut_slot_name(r0=slot) -> r0=char* (NUL-terminated ASCII). Never scans SD on UI task.
        'plut_slot_name:push {r4-r5,lr};mov r4,r0;'
        f'cmp r4,#0;beq sn_off;cmp r4,#{LUT_SLOTS};bhi sn_off;'
        f'{c("r5", cache_addr)}ldr r0,[r5,#0];tst r0,#1;beq sn_unscanned;'
        f'sn_ok:subs r0,r4,#1;movw r1,#{CACHE_ENTRY_BYTES};mul r0,r0,r1;adds r0,#8;add r0,r5,r0;'
        'pop {r4-r5,pc};'
        f'sn_unscanned:{c("r0", empty_str)}pop {{r4-r5,pc}};'
        f'sn_off:{c("r0", off_str)}pop {{r4-r5,pc}};'

        # plut_next_slot(r0=cur_slot, r1=delta) -> r0=next_slot (skips empty slots when any exist).
        # Never scans SD on UI task: an unscanned cache steps 0..16 without card I/O.
        'plut_next_slot:push {r4-r7,lr};mov r4,r0;movs r5,#1;cmp r1,#0;it lt;mvnlt r5,#0;'
        f'{c("r6", cache_addr)}ldr r0,[r6,#0];tst r0,#1;it eq;moveq r0,#0;'
        f'ns_ready:lsrs r7,r0,#8;movs r2,#{LUT_SLOTS + 1};'
        'ns_step:adds r4,r4,r5;'
        f'cmp r4,#0;it lt;movlt r4,#{LUT_SLOTS};'
        f'cmp r4,#{LUT_SLOTS};it gt;movgt r4,#0;'
        'cmp r4,#0;beq ns_done;cmp r7,#0;beq ns_done;'
        f'subs r0,r4,#1;movw r1,#{CACHE_ENTRY_BYTES};mul r0,r0,r1;adds r0,#4;ldr r0,[r6,r0];'
        'tst r0,#1;bne ns_done;'
        'subs r2,#1;bne ns_step;movs r4,#0;'
        'ns_done:mov r0,r4;pop {r4-r7,pc};'

        # plut_draw_hud(r0=slot; <0 requests erase).
        # Renders 384x32 RGBA8888 dark pill + 1px border + native 12x24 pure-white text into
        # 256B-aligned hud_pixels, cleans D-cache, and arms OpenVG drawing via ready_banner's hook.
        'plut_draw_hud:push {r4-r11,lr};sub sp,#48;mov r4,r0;'
        f'{c("r5", hud_state)}'
        'cmp r4,#0;bge hud_paint;'
        f'movs r0,#{HUD_ERASE};str r0,[r5,#0];dmb sy;b hud_out;'

        # Format "LUT: OFF" or "LUT XX: <name>" at sp+0..sp+35.
        'hud_paint:mov r0,sp;'
        + c('r1', int.from_bytes(b'LUT ', 'little')) + 'str r1,[r0,#0];'
        'cmp r4,#0;bne hud_fmt_slot;'
        + c('r1', int.from_bytes(b'LUT:', 'little')) + 'str r1,[r0,#0];'
        + c('r1', int.from_bytes(b' OFF', 'little')) + 'str r1,[r0,#4];'
        'movs r1,#0;strb r1,[r0,#8];b hud_fill;'
        'hud_fmt_slot:movs r1,#10;udiv r2,r4,r1;mls r3,r2,r1,r4;'
        'adds r2,#48;strb r2,[r0,#4];adds r3,#48;strb r3,[r0,#5];'
        'movs r1,#58;strb r1,[r0,#6];movs r1,#32;strb r1,[r0,#7];'
        'mov r0,r4;bl plut_slot_name;mov r1,r0;add r0,sp,#8;movs r2,#0;'
        f'hud_scp:ldrb r3,[r1,r2];strb r3,[r0,r2];cmp r3,#0;beq hud_fill;adds r2,#1;cmp r2,#{max_ch - 8};blo hud_scp;'
        'movs r3,#0;strb r3,[r0,r2];'

        # Fill 384x32 RGBA8888 buffer (hud_pixels) with dark pill + 1px bright border.
        f'hud_fill:{c("r6", hud_pixels)}cmp r6,#0;beq hud_out;'
        'mov r7,r6;movs r8,#0;'
        f'hud_bg_row:cmp r8,#{hh};bhs hud_draw_text;'
        f'movs r0,#0;cmp r8,#0;beq hud_is_bd;cmp r8,#{hh - 1};bne hud_fill_ln;'
        'hud_is_bd:movs r0,#1;'
        f'hud_fill_ln:cmp r0,#0;bne hud_bd_val;{c("r2", bg_rgba)}b hud_fill_go;'
        f'hud_bd_val:{c("r2", bd_rgba)}'
        f'hud_fill_go:mov r9,r7;movw r10,#{hw};'
        'hud_fl:str r2,[r9],#4;subs r10,#1;bne hud_fl;'
        f'{c("r2", bd_rgba)}str r2,[r7,#0];movw r1,#{(hw - 1) * 4};str r2,[r7,r1];'
        f'add r7,r7,#{hw * 4};adds r8,#1;b hud_bg_row;'

        # Rasterize native 12x24 pure-white glyphs into hud_pixels (RGBA8888).
        f'hud_draw_text:add r6,r6,#{hty * hw * 4};movs r8,#0;'
        f'hud_ch_loop:cmp r8,#{max_ch};bhs hud_clean;'
        'ldrb r0,[sp,r8];cmp r0,#0;beq hud_clean;'
        f'subs r0,r0,#{first_ch};cmp r0,#{hud_art.CHAR_COUNT};bhs hud_ch_next;'
        f'movs r2,#{hud_art.GLYPH_BYTES};mul r0,r0,r2;{c("r1", font_addr)}add r9,r1,r0;'
        f'movs r1,#{g_step};mul r10,r8,r1;adds r10,#{htx};'
        'movs r11,#0;'
        f'hud_gr:cmp r11,#{g_h};bhs hud_ch_next;'
        'ldrh r3,[r9,r11,lsl #1];cbz r3,hud_gr_next;'
        f'movw r0,#{hw * 4};mul r1,r11,r0;add r1,r6,r1;'
        'movs r0,#0;'
        'hud_gb:movw r12,#0x8000;lsrs r12,r12,r0;tst r3,r12;beq hud_gb_next;'
        f'add r2,r10,r0;{c("r4", fg_rgba)}str r4,[r1,r2,lsl #2];'
        'hud_gb_next:adds r0,#1;cmp r0,#12;blo hud_gb;'
        'hud_gr_next:adds r11,#1;b hud_gr;'
        'hud_ch_next:adds r8,#1;b hud_ch_loop;'

        f'hud_clean:{c("r0", hud_pixels)}{c("r1", hud_art.HUD_PIXEL_BYTES)}{n(CACHE_CLEAN)}dsb sy;'
        f'{c("r0", MS_CLOCK)}ldr r0,[r0];str r0,[r5,#4];'
        f'movs r0,#{HUD_SHOWING};str r0,[r5,#0];dmb sy;'
        'hud_out:add sp,#48;pop {r4-r11,pc};'

        # plut_blit_str(r0=str_ptr, r1=dst_xy_ptr, r2=stride_bytes, r3=fg_rgba):
        # Rasterizes a NUL-terminated ASCII string in native 12x24 glyphs into an RGBA8888 buffer.
        'plut_blit_str:push {r4-r11,lr};mov r4,r0;mov r5,r1;mov r6,r2;mov r7,r3;movs r8,#0;'
        'bs_loop:ldrb r0,[r4,r8];cmp r0,#0;beq bs_done;'
        f'subs r0,r0,#{first_ch};cmp r0,#{hud_art.CHAR_COUNT};bhs bs_next;'
        f'movs r1,#{hud_art.GLYPH_BYTES};mul r0,r0,r1;{c("r1", font_addr)}add r9,r1,r0;'
        f'movs r1,#{g_step};mul r10,r8,r1;movs r11,#0;'
        f'bs_gr:cmp r11,#{g_h};bhs bs_next;'
        'ldrh r3,[r9,r11,lsl #1];cbz r3,bs_grn;'
        'mul r1,r11,r6;add r1,r5,r1;movs r0,#0;'
        'bs_gb:movw r12,#0x8000;lsrs r12,r12,r0;tst r3,r12;beq bs_gbn;'
        'add r2,r10,r0;str r7,[r1,r2,lsl #2];'
        'bs_gbn:adds r0,#1;cmp r0,#12;blo bs_gb;'
        'bs_grn:adds r11,#1;b bs_gr;'
        'bs_next:adds r8,#1;b bs_loop;'
        'bs_done:pop {r4-r11,pc};'

        # plut_draw_picker(r0=slot; <0 requests erase):
        # Renders the Nikon Picture-Control-style 576x64 i-menu LUT picker (full custom LUT name on top,
        # horizontal 9-tile slot strip with Nikon-yellow active highlight on bottom) into hud_pixels.
        'plut_draw_picker:push {r4-r11,lr};sub sp,#80;mov r4,r0;'
        f'{c("r5", hud_state)}'
        'cmp r4,#0;bge pk_scan;'
        f'movs r0,#{HUD_ERASE_PICKER};str r0,[r5,#0];dmb sy;b pk_out;'
        f'pk_scan:{c("r6", cache_addr)}ldr r0,[r6,#0];tst r0,#1;bne pk_fmt;'
        'movs r0,#0;bl plut_scan_slots;'
        # Format full title "LUT: OFF" or "LUT XX: <custom name>" (up to 42 chars) at sp+0..47.
        'pk_fmt:mov r0,sp;'
        + c('r1', int.from_bytes(b'LUT ', 'little')) + 'str r1,[r0,#0];'
        'cmp r4,#0;bne pk_fmt_slot;'
        + c('r1', int.from_bytes(b'LUT:', 'little')) + 'str r1,[r0,#0];'
        + c('r1', int.from_bytes(b' OFF', 'little')) + 'str r1,[r0,#4];'
        'movs r1,#0;strb r1,[r0,#8];b pk_bg;'
        'pk_fmt_slot:movs r1,#10;udiv r2,r4,r1;mls r3,r2,r1,r4;'
        'adds r2,#48;strb r2,[r0,#4];adds r3,#48;strb r3,[r0,#5];'
        'movs r1,#58;strb r1,[r0,#6];movs r1,#32;strb r1,[r0,#7];'
        'mov r0,r4;bl plut_slot_name;mov r1,r0;add r0,sp,#8;movs r2,#0;'
        f'pk_scp:ldrb r3,[r1,r2];strb r3,[r0,r2];cmp r3,#0;beq pk_bg;adds r2,#1;cmp r2,#{p_max - 8};blo pk_scp;'
        'movs r3,#0;strb r3,[r0,r2];'
        # Fill 576x64 RGBA8888 background + border + horizontal divider at y=31.
        f'pk_bg:{c("r6", hud_pixels)}cmp r6,#0;beq pk_out;'
        'mov r7,r6;movs r8,#0;'
        f'pk_bg_row:cmp r8,#{ph};bhs pk_title;'
        f'cmp r8,#0;beq pk_ln_bd;cmp r8,#31;beq pk_ln_bd;cmp r8,#{ph - 1};beq pk_ln_bd;'
        f'cmp r8,#31;blo pk_ln_top;{c("r2", pk_bot_rgba)}b pk_ln_go;'
        f'pk_ln_top:{c("r2", bg_rgba)}b pk_ln_go;'
        f'pk_ln_bd:{c("r2", bd_rgba)}'
        f'pk_ln_go:mov r9,r7;movw r10,#{pw};'
        'pk_fl:str r2,[r9],#4;subs r10,#1;bne pk_fl;'
        f'{c("r2", bd_rgba)}str r2,[r7,#0];movw r1,#{(pw - 1) * 4};str r2,[r7,r1];'
        f'add r7,r7,#{pw * 4};adds r8,#1;b pk_bg_row;'
        # Blit full custom LUT title on upper half (x=12, y=4).
        f'pk_title:mov r0,sp;{c("r1", (pty * pw + ptx) * 4)}add r1,r6,r1;'
        f'movw r2,#{pw * 4};{c("r3", fg_rgba)}bl plut_blit_str;'
        # Build avail[] list at sp+48..64 (0=OFF + installed slots 1..16) and find sel_idx (r9).
        'add r7,sp,#48;movs r0,#0;strb r0,[r7,#0];movs r8,#1;movs r9,#0;'
        f'movs r10,#1;{c("r11", cache_addr)}'
        f'pk_av:cmp r10,#{LUT_SLOTS};bhi pk_win;'
        f'subs r0,r10,#1;movw r1,#{CACHE_ENTRY_BYTES};mul r0,r0,r1;adds r0,#4;ldr r0,[r11,r0];'
        'tst r0,#1;beq pk_av_n;'
        'cmp r10,r4;it eq;moveq r9,r8;'
        'strb r10,[r7,r8];adds r8,#1;'
        'pk_av_n:adds r10,#1;b pk_av;'
        # Sliding window: win_start (sp+72), vis (sp+76).
        f'pk_win:cmp r8,#{pt_n};bhi pk_win_sc;'
        'movs r0,#0;str r0,[sp,#72];str r8,[sp,#76];b pk_tiles;'
        f'pk_win_sc:movs r0,#{pt_n};str r0,[sp,#76];'
        'subs r0,r9,#4;cmp r0,#0;it lt;movlt r0,#0;'
        f'subs r1,r8,#{pt_n};cmp r0,r1;it gt;movgt r0,r1;str r0,[sp,#72];'
        # Draw vis tiles across bottom strip.
        'pk_tiles:movs r8,#0;'                              # r8 = tile index t (0..vis-1)
        'pk_tl:ldr r0,[sp,#76];cmp r8,r0;bhs pk_clean;'
        'ldr r0,[sp,#72];add r0,r0,r8;add r1,sp,#48;ldrb r9,[r1,r0];'  # r9 = slot_num
        f'movs r0,#{pt_step};mul r10,r8,r0;adds r10,#{pt_x0};'         # r10 = tx
        # Pick tile colors based on (slot_num == active_slot).
        f'cmp r9,r4;beq pk_tsel;{c("r11", tile_bg_rgba)}{c("r12", tile_bd_rgba)}b pk_tfill;'
        f'pk_tsel:{c("r11", sel_bg_rgba)}{c("r12", fg_rgba)}'
        # Fill 60x26 tile at (r10, pt_y).
        f'pk_tfill:movs r0,#0;{c("r1", pt_y * pw * 4)}add r1,r6,r1;add r1,r1,r10,lsl #2;'
        f'pk_tr:cmp r0,#{pt_h};bhs pk_tstr;'
        f'mov r2,r1;movs r3,#{pt_w};cmp r0,#0;beq pk_tbd;cmp r0,#{pt_h - 1};beq pk_tbd;mov r7,r11;b pk_tc;'
        'pk_tbd:mov r7,r12;'
        'pk_tc:str r7,[r2],#4;subs r3,#1;bne pk_tc;'
        f'str r12,[r1,#0];str r12,[r1,#{(pt_w - 1) * 4}];'
        f'add r1,r1,#{pw * 4};adds r0,#1;b pk_tr;'
        # Format tile label ("OFF" or "01".."16") at sp+68 and blit centered inside tile.
        'pk_tstr:add r0,sp,#68;cmp r9,#0;bne pk_tnum;'
        + c('r1', int.from_bytes(b'OFF\x00', 'little')) + 'str r1,[r0,#0];movs r7,#11;b pk_tblit;'
        'pk_tnum:movs r1,#10;udiv r2,r9,r1;mls r3,r2,r1,r9;'
        'adds r2,#48;strb r2,[r0,#0];adds r3,#48;strb r3,[r0,#1];movs r2,#0;strb r2,[r0,#2];movs r7,#17;'
        f'pk_tblit:add r1,r10,r7;lsls r1,r1,#2;{c("r2", (pt_y + 1) * pw * 4)}add r1,r1,r2;add r1,r6,r1;'
        f'movw r2,#{pw * 4};cmp r9,r4;beq pk_tfg_s;{c("r3", fg_rgba)}b pk_tgo;'
        f'pk_tfg_s:{c("r3", sel_fg_rgba)}'
        'pk_tgo:bl plut_blit_str;adds r8,#1;b pk_tl;'
        f'pk_clean:{c("r0", hud_pixels)}{c("r1", hud_art.PICKER_PIXEL_BYTES)}{n(CACHE_CLEAN)}dsb sy;'
        f'movs r0,#{HUD_PICKER};str r0,[r5,#0];dmb sy;'
        'pk_out:add sp,#80;pop {r4-r11,pc};'

        # plut_hud_tick(): OpenVG draw callback invoked inside ready_banner's 0x103BC4D0 hook!
        # Draws either the 384x32 top Fn+dial HUD (3s timeout) or the 576x64 i-menu LUT picker.
        'plut_hud_tick:push {r4-r7,lr};sub sp,#0x60;'
        'bl plut_popup_tick;'
        f'{c("r4", hud_state)}'
        + flash_boot +
        'ht_vg:ldr r6,[r4,#0];cmp r6,#0;beq ht_done;'
        f'cmp r6,#{HUD_PICKER};beq ht_pk;cmp r6,#{HUD_ERASE_PICKER};beq ht_pk;'
        f'{c("r0", VG_TARGET)}ldrb r0,[r0];cmp r0,#{VG_OSD_TARGET};bne ht_away;'
        f'{c("r0", VG_VIEW_KIND)}ldrb r0,[r0];cmp r0,#0;bne ht_away;'
        f'{c("r0", VG_UI_PHASE)}ldrb r0,[r0];cmp r0,#1;beq ht_ph_ok;cmp r0,#2;bne ht_away;'
        f'ht_ph_ok:{c("r0", VG_BUSY0)}ldr r0,[r0];cmp r0,#0;bne ht_away;'
        f'{c("r0", VG_BUSY1)}ldr r0,[r0];cmp r0,#0;bne ht_away;'
        f'cmp r6,#{HUD_ERASE};beq ht_erase;'
        f'{c("r0", MS_CLOCK)}ldr r5,[r0];ldr r7,[r4,#4];subs r7,r5,r7;'
        f'{c("r0", timeout_ms)}cmp r7,r0;bhs ht_erase;'
        f'mov r0,sp;{c("r1", hud_desc)}movs r2,#0x5c;{n(0x10199BDC, thumb=False)}'
        f'{c("r0", hud_pixels)}str r0,[sp,#8];'
        f'mov r0,sp;{n(VG_IMAGE)}b ht_done;'
        # The i-menu picker: drawn on the screen layer while the photo i-menu grid shows (view 3,
        # sub-state 0, grid navigation); anywhere else it is erased once and the state goes idle.
        f'ht_pk:{c("r0", VG_TARGET)}ldrb r0,[r0];cmp r0,#{VG_OSD_TARGET};bne ht_done;'
        f'cmp r6,#{HUD_ERASE_PICKER};beq ht_erase_pk;'
        f'{c("r0", VG_VIEW_KIND)}ldrb r0,[r0];cmp r0,#{IMENU_VIEW};bne ht_erase_pk;'
        f'{c("r0", IMENU_SUBSTATE)}ldrb r0,[r0];cmp r0,#0;bne ht_erase_pk;'
        f'{c("r0", IMENU_NAV_STATE)}ldrb r0,[r0];cmp r0,#0;bne ht_erase_pk;'
        'ht_picker:'
        f'mov r0,sp;{c("r1", picker_desc)}movs r2,#0x5c;{n(0x10199BDC, thumb=False)}'
        f'{c("r0", hud_pixels)}str r0,[sp,#8];'
        f'mov r0,sp;{n(VG_IMAGE)}b ht_done;'
        'ht_erase:'
        f'movw r0,#{VG_BLEND};{n(VG_GETI)}mov r6,r0;'
        f'movw r0,#{VG_BLEND};movw r1,#{VG_BLEND_SRC};{n(VG_SETI)}'
        f'movw r0,#{hx};str r0,[sp,#0];movw r0,#{480 - hy - hh};str r0,[sp,#4];'
        f'movw r0,#{hw};str r0,[sp,#8];movs r0,#{hh};str r0,[sp,#12];'
        'movs r0,#0;str r0,[sp,#16];str r0,[sp,#20];str r0,[sp,#24];'
        f'mov r0,sp;{n(VG_RECT)}'
        f'movw r0,#{VG_BLEND};mov r1,r6;{n(VG_SETI)}'
        f'movs r0,#{HUD_IDLE};str r0,[r4,#0];dmb sy;b ht_done;'
        'ht_erase_pk:'
        f'movw r0,#{VG_BLEND};{n(VG_GETI)}mov r6,r0;'
        f'movw r0,#{VG_BLEND};movw r1,#{VG_BLEND_SRC};{n(VG_SETI)}'
        f'movw r0,#{px};str r0,[sp,#0];movw r0,#{480 - py - ph};str r0,[sp,#4];'
        f'movw r0,#{pw};str r0,[sp,#8];movs r0,#{ph};str r0,[sp,#12];'
        'movs r0,#0;str r0,[sp,#16];str r0,[sp,#20];str r0,[sp,#24];'
        f'mov r0,sp;{n(VG_RECT)}'
        f'movw r0,#{VG_BLEND};mov r1,r6;{n(VG_SETI)}'
        f'movs r0,#{HUD_IDLE};str r0,[r4,#0];dmb sy;b ht_done;'
        f'ht_away:cmp r6,#{HUD_SHOWING};bne ht_done;movs r0,#{HUD_ERASE};str r0,[r4,#0];'
        'ht_done:add sp,#0x60;pop {r4-r7,pc};'

        # plut_picker_on() -> 1 while the picker is up (drawn, or waiting for the next draw).
        'plut_picker_on:'
        f'{c("r0", hud_state)}ldr r0,[r0,#0];subs r0,#{HUD_PICKER};clz r0,r0;lsrs r0,r0,#5;bx lr;'
    )


def _boot_preview_asm(ensure, plut_get, open_slot_fn, hdr_buf, mipu_buf, stock_snap, scan_fn=None, dev_path=0):
    """Load-time (IMU task): if a LUT is selected, read ONLY its 512-byte header (fast,
    no 16-slot scan at boot), populate mipu_buf, bump mipu_gen, and nudge Picture Control
    (0x0526) with a 40ms gap so Nikon's live-view task rebuilds fresh CMAT + TONE + Y2C
    and populates stock_snap + applies the boot LUT cleanly. Always returns 1.

    With scan_fn (the core's plut_scan_slots) the 16 slot headers are cached here first, in
    the loader's task, so the i menu, the LUT page and Fn+dial never scan the card from the
    UI task (a scan there can block it behind other card I/O until the watchdog resets)."""
    scan = f'movs r0,#0;{n(scan_fn)}' if scan_fn else ''
    dev = ''
    if dev_path:
        from ..card import loader as cl
        # Create A:\Z30\WL.DEV (empty) the way the loader creates WL.LOG: enables ReadMem.
        dev = (
            f'sub sp,#48;mov r0,sp;movs r1,#48;{n(cl.MEMSET)}mvn r0,#0;str r0,[sp,#8];'
            f'mov r0,sp;{c("r1", dev_path)}{n(cl.SET_PATH)}'
            f'mov r0,sp;{c("r1", cl.CREATE)}movs r2,#0;{n(cl.OPEN)}{c("r1", cl.SUCCESS)}cmp r0,r1;bne dev_fd;'
            f'mov r0,sp;{n(cl.CLOSE)}b dev_out;'
            f'dev_fd:ldr r0,[sp,#8];cmp r0,#0;blt dev_out;{n(cl.FD_CLOSE)}'
            'dev_out:add sp,#48;'
        )
    return (
        'push {r4-r8,lr};'
        f'{dev}sub sp,#16;'
        f'{scan}{n(ensure)}cmp r0,#0;beq boot_done;{n(plut_get)}cmp r0,#0;beq boot_done;'
        f'ldr r5,[r0,#{ST_SLOT}];cmp r5,#0;beq boot_done;cmp r5,#{LUT_SLOTS};bhi boot_done;'
        f'mov r0,r5;{n(open_slot_fn)}mov r8,r0;cmp r8,#0;blt boot_done;'
        f'{c("r6", hdr_buf)}mov r0,r6;movw r1,#{YF4_HEADER_BYTES};{n(CACHE_CLEAN_INVALIDATE)}'
        f'movs r0,#0;str r0,[sp,#0];mov r0,r8;mov r1,r6;movw r2,#{YF4_HEADER_BYTES};mov r3,sp;{n(FS_READ)}'
        f'cmp r0,#0;bne boot_close_done;ldr r0,[sp,#0];cmp r0,#{YF4_HEADER_BYTES};bne boot_close_done;'
        f'mov r0,r6;movw r1,#{YF4_HEADER_BYTES};{n(CACHE_CLEAN_INVALIDATE)}'
        f'mov r0,r6;{n(open_slot_fn - ENTRY_OPEN + ENTRY_CHECK_HEADER)}cmp r0,#0;beq boot_close_done;'
        f'ldr r0,[r6,#{MIPU_BLOCK_OFFSET}];{c("r1", MIPU_MAGIC)}cmp r0,r1;bne boot_close_done;'
        f'{c("r2", mipu_buf)}movs r0,#0;str r0,[r2,#0];str r0,[r2,#{MIPU_TOTAL_BYTES}];dmb sy;'
        f'add r0,r6,#{MIPU_BLOCK_OFFSET + 4};adds r1,r2,#4;movs r3,#{(MIPU_TOTAL_BYTES - 4) // 4};'
        'boot_cp:ldr r7,[r0],#4;str r7,[r1],#4;subs r3,#1;bne boot_cp;'
        f'ldr r0,[r6,#{MIPU_BLOCK_OFFSET + 4}];tst r0,#{MIPU_FLAG_RGB65};beq boot_rg_done;'
        f'mov r0,r6;movw r1,#{RGB65_BLOCK_BYTES};{n(CACHE_CLEAN_INVALIDATE)}'
        f'movs r0,#0;str r0,[sp,#0];mov r0,r8;mov r1,r6;movw r2,#{RGB65_BLOCK_BYTES};mov r3,sp;{n(FS_READ)}'
        f'cmp r0,#0;bne boot_rg_done;ldr r0,[sp,#0];cmp r0,#{RGB65_BLOCK_BYTES};bne boot_rg_done;'
        f'mov r0,r6;movw r1,#{RGB65_BLOCK_BYTES};{n(CACHE_CLEAN_INVALIDATE)}'
        f'ldr r0,[r6,#0];{c("r1", RGB65_MAGIC)}cmp r0,r1;bne boot_rg_done;'
        f'{c("r2", mipu_buf)}mov r0,r6;add r1,r2,#{MIPU_TOTAL_BYTES};movs r3,#{RGB65_BLOCK_BYTES // 4};'
        'boot_rcp:ldr r7,[r0],#4;str r7,[r1],#4;subs r3,#1;bne boot_rcp;'
        f'boot_rg_done:mov r0,r8;{n(FS_CLOSE)}'
        f'{c("r2", mipu_buf)}dmb sy;{c("r0", MIPU_MAGIC)}str r0,[r2,#0];dmb sy;'
        f'{c("r4", stock_snap)}ldr r0,[r4,#{SNAP_GEN}];adds r0,#1;str r0,[r4,#{SNAP_GEN}];'
        f'{c("r1", stock_snap + STOCK_SNAP_BYTES)}str r0,[r1,#{SNAP_GEN}];dmb sy;'
        # Never call PROP_SET(0x0526) or RTOS_SLEEP from the IMU task during on_load:
        # calling the UI/property setter 0.5 s into boot can deadlock the shooting/UI
        # controller before WL.PATCH finishes loading. mipu_lv_hit picks up mipu_gen safely.
        'b boot_done;'
        f'boot_close_done:mov r0,r8;{n(FS_CLOSE)}'
        'boot_done:movs r0,#1;add sp,#16;pop {r4-r8,pc};'
    )


BOOT_NUDGE_BYTES = 320
BOOT_NUDGE_AFTER_MS = 2000  # 2 s after boot: WL.PATCH loaded and camera settled in live view


def _boot_nudge_tick_asm(mipu_buf, stock_snap, done_addr):
    """One-shot IMU-task tick (card builds): once the camera settles in live view
    (>= BOOT_NUDGE_AFTER_MS, VG_UI_PHASE in {1, 2}, VG_VIEW_KIND == 0, AF idle), if a boot
    LUT is loaded in mipu_buf and stock_snap still lacks TONE_LUT (SNAP_FLAGS bit 0 == 0),
    nudge Picture Control (0x0526) once so live view rebuilds and applies the boot LUT.
    """
    return (
        'push {r4-r6,lr};'
        f'{c("r4", done_addr)}ldr r0,[r4];cmp r0,#0;bne bn_done;'
        f'{c("r0", MS_CLOCK)}ldr r0,[r0];{c("r1", BOOT_NUDGE_AFTER_MS)}cmp r0,r1;blo bn_done;'
        f'{c("r0", VG_UI_PHASE)}ldrb r0,[r0];cmp r0,#1;beq bn_ph_ok;cmp r0,#2;bne bn_done;'
        f'bn_ph_ok:{c("r0", VG_VIEW_KIND)}ldrb r0,[r0];cmp r0,#0;bne bn_done;'
        f'{c("r0", AF_WORKING)}ldr r0,[r0];cmp r0,#0;bne bn_done;'
        f'{c("r5", mipu_buf)}ldr r0,[r5,#0];{c("r1", MIPU_MAGIC)}cmp r0,r1;bne bn_mark;'
        f'{c("r5", stock_snap)}ldr r0,[r5,#{SNAP_FLAGS}];tst r0,#1;bne bn_mark;'
        'ldrex r0,[r4];cmp r0,#0;bne bn_clrex;'
        'movs r1,#1;strex r2,r1,[r4];cmp r2,#0;bne bn_done;dmb sy;'
        f'ldr r0,[r5,#{SNAP_GEN}];adds r0,#1;str r0,[r5,#{SNAP_GEN}];'
        f'{c("r1", stock_snap + STOCK_SNAP_BYTES)}str r0,[r1,#{SNAP_GEN}];dmb sy;'
        f'{c("r0", PICTURE_CONTROL_KEY)}{n(PROP_GET)}mov r6,r0;'
        f'movs r1,#1;cmp r6,#1;it eq;moveq r1,#2;{c("r0", PICTURE_CONTROL_KEY)}{n(PROP_SET)}'
        f'movs r0,#20;{n(RTOS_SLEEP)}'
        f'{c("r0", PICTURE_CONTROL_KEY)}mov r1,r6;{n(PROP_SET)}'
        'b bn_done;'
        'bn_clrex:clrex;b bn_done;'
        'bn_mark:movs r0,#1;str r0,[r4];dmb sy;'
        'bn_done:pop {r4-r6,pc};'
    )


def _hook_asm(get, state_offset, mipu_buf=0):
    """photo_lut_hook(r0=args, r1=ctx, r2=site): called from 0x10096EE6 gate."""
    direct_isp_skip = '' if not mipu_buf else (
        f'{c("r0", mipu_buf)}ldr r1,[r0,#0];{c("r2", MIPU_MAGIC)}cmp r1,r2;bne slot_cpu;'
        f'ldr r1,[r0,#4];tst r1,#{MIPU_FLAG_DIRECT_ISP};bne slot_off_rel;'
        'slot_cpu:'
    )
    return (
        'photo_lut_hook:push {r4-r11,lr};sub sp,#64;'
        'mov r4,r0;mov r5,r1;mov r6,r2;'
        f'{n(get)}cmp r0,#0;beq hook_out;'
        f'{c("r1", state_offset)}add r7,r0,r1;'
        f'ldr r8,[r7,#{ST_SLOT}];cmp r8,#0;bne slot_active;'
        # Slot is OFF (or Direct-ISP): if we still hold a 64 MiB lease and are not busy, release it.
        f'slot_off_rel:ldr r0,[r7,#{ST_WRAPPER}];cmp r0,#0;beq hook_out;'
        f'add r0,r7,#{ST_BUSY};ldrex r1,[r0];cmp r1,#0;bne hook_clrex;'
        'movs r2,#1;strex r3,r2,[r0];cmp r3,#0;bne hook_out;dmb sy;'
        'mov r0,r7;bl plut_release_pool;'
        f'dmb sy;movs r0,#0;str r0,[r7,#{ST_BUSY}];b hook_out;'
        'hook_clrex:clrex;b hook_out;'

        f'slot_active:cmp r8,#{LUT_SLOTS};bhi hook_out;'
        + direct_isp_skip +
        f'ldr.w r0,[r5,#{INFO_FIELD}];cmp r0,#0;beq hook_out;'
        f'ldrb.w r1,[r0,#{KIND_OFFSET}];movs r9,#0;'
        f'{c("r0", SITE_MAIN)}cmp r6,r0;bne chk_second;'
        f'cmp r1,#{KIND_JPEG};beq site_ok;cmp r1,#{KIND_RAW_JPEG};beq site_ok;b hook_out;'
        f'chk_second:{c("r0", SITE_SECOND)}cmp r6,r0;bne chk_prev_a;'
        f'cmp r1,#{KIND_RAW};beq site_ok;'
        f'cmp r1,#{KIND_RAW_JPEG};bne hook_out;'
        # RAW+JPEG at SITE_SECOND (NEF full-size preview): stock encodes [ctx+0x310] when
        # non-null, else falls back to [ctx+0x30C] (already LUT-processed at SITE_MAIN).
        f'ldr.w r0,[r5,#{SECOND_PLANE_FIELD}];cmp r0,#0;beq hook_out;'
        f'ldr.w r2,[r5,#{MAIN_PLANE_FIELD}];cmp r0,r2;beq hook_out;'
        'movs r9,#1;b site_ok;'
        # Previews: SITE_PREV_A runs once for JPEG / RAW+JPEG; SITE_PREV_B/C run for JPEG,
        # RAW+JPEG (twice on the same plane: r5=0 sets [out+0x14/0x18]=1, then r5=1), and RAW.
        f'chk_prev_a:{c("r0", SITE_PREV_A)}cmp r6,r0;bne chk_prev_b;'
        f'cmp r1,#{KIND_JPEG};beq prev_ok;cmp r1,#{KIND_RAW_JPEG};beq prev_ok;b hook_out;'
        f'chk_prev_b:{c("r0", SITE_PREV_B)}cmp r6,r0;bne chk_prev_c;'
        f'movs r2,#{PREV_B_DONE_OFFSET};b chk_prev_bc;'
        f'chk_prev_c:{c("r0", SITE_PREV_C)}cmp r6,r0;bne hook_out;'
        f'movs r2,#{PREV_C_DONE_OFFSET};'
        f'chk_prev_bc:cmp r1,#{KIND_JPEG};beq prev_ok;cmp r1,#{KIND_RAW};beq prev_ok;'
        f'cmp r1,#{KIND_RAW_JPEG};bne hook_out;'
        f'ldr.w r0,[r5,#{OUT_BLOCK_FIELD}];cmp r0,#0;beq prev_ok;'
        'ldr r0,[r0,r2];cmp r0,#0;bne hook_out;'
        'prev_ok:movs r9,#1;'

        # Acquire busy guard so pool teardown cannot free our table mid-frame.
        f'site_ok:add r0,r7,#{ST_BUSY};ldrex r1,[r0];cmp r1,#0;bne hook_clrex;'
        'movs r2,#1;strex r3,r2,[r0];cmp r3,#0;bne hook_out;dmb sy;'
        f'{c("r0", MS_CLOCK)}ldr r0,[r0];str r0,[sp,#32];'
        f'ldr r0,[r7,#{ST_CALLS}];adds r0,#1;str r0,[r7,#{ST_CALLS}];'

        # Validate image descriptor at args[0].
        'ldr r10,[r4,#0];cmp r10,#0;beq err_desc;'
        'ldrb r11,[r10,#0];cmp r11,#1;beq fmt_ok;cmp r11,#2;bne err_desc;'
        'fmt_ok:ldrh r0,[r10,#2];str r0,[sp,#16];'   # ys
        'ldrh r1,[r10,#4];str r1,[sp,#20];'          # cs
        'ldrh r2,[r10,#10];str r2,[sp,#8];'          # width
        'ldrh r3,[r10,#12];str r3,[sp,#12];'         # rows
        'cmp r9,#0;bne no_rec_size;'
        f'orr r1,r2,r3,lsl #16;str r1,[r7,#{ST_SIZE}];str r6,[r7,#{ST_SITE}];'
        'no_rec_size:cmp r2,#16;blo err_desc;cmp r2,#8192;bhi err_desc;'
        'tst r2,#1;bne err_desc;'
        'cmp r3,#8;blo err_desc;cmp r3,#8192;bhi err_desc;'
        'cmp r11,#2;bne no_even_h;tst r3,#1;bne err_desc;'
        'no_even_h:ldr r0,[sp,#16];cmp r0,r2;blo err_desc;'
        'ldr r1,[sp,#20];cmp r1,r2;blo err_desc;'
        # Word-misaligned rows use the halfword pair loop when no scratch buffer exists.
        'orr r0,r0,r1;tst r0,#1;bne err_desc;'
        'ldr r0,[r10,#20];str r0,[sp,#0];'           # yb
        'ldr r1,[r10,#24];str r1,[sp,#4];'           # cb
        'cmp r0,#0;beq err_desc;cmp r1,#0;beq err_desc;'
        'orr r2,r0,r1;tst r2,#3;bne err_desc;'

        # Check Y plane pages via ATS1CPW and save plane span in [sp,#36].
        'ldr r0,[sp,#0];ldr r1,[sp,#12];subs r1,#1;ldr r2,[sp,#16];mla r1,r1,r2,r0;ldr r2,[sp,#8];add r1,r1,r2;'
        'cmp r1,r0;bls err_desc;subs r2,r1,r0;str r2,[sp,#36];'
        'ldr r2,[sp,#4];cmp r2,r0;bls no_ov1;cmp r1,r2;bhi err_desc;'
        f'no_ov1:add r2,r7,#{ST_PAR};bl plut_check_pages;'
        'cmp r0,#0;beq err_mode;cmp r0,#0x100;beq err_trans;cmp r0,#0x200;beq err_mem;'
        'subs r0,#1;str r0,[sp,#28];'                # 0 uncached, 1 cache maintenance, 2 WBWA

        # Check UV plane pages via ATS1CPW and save plane span in [sp,#40].
        'ldr r0,[sp,#4];ldr r1,[sp,#12];cmp r11,#2;it eq;lsreq r1,r1,#1;'
        'subs r1,#1;ldr r2,[sp,#20];mla r1,r1,r2,r0;ldr r2,[sp,#8];add r1,r1,r2;'
        'cmp r1,r0;bls err_desc;subs r2,r1,r0;str r2,[sp,#40];'
        # UV starts at/below Y: reject equal bases and overlap in this order, too.
        'ldr r2,[sp,#0];cmp r0,r2;bhi uv_disjoint;cmp r1,r2;bhi err_desc;'
        'uv_disjoint:movs r2,#0;bl plut_check_pages;'
        'cmp r0,#0;beq err_mode;cmp r0,#0x100;beq err_trans;cmp r0,#0x200;beq err_mem;'
        # Retain WBWA only when both planes passed every page. Mixed planes
        # still get full-span cache maintenance and the conservative fallback.
        'subs r0,#1;ldr r1,[sp,#28];cmp r0,r1;beq uv_cache_done;movs r0,#1;str r0,[sp,#28];'

        # Ensure the selected layout for slot r8 is resident in the image pool.
        'uv_cache_done:mov r0,r7;mov r1,r8;bl plut_ensure_loaded;mov r4,r1;'
        'cmp r0,#1;bne err_code;'
        f'{c("r0", MS_CLOCK)}ldr r0,[r0];str r0,[sp,#48];'
        f'ldr r0,[r7,#{ST_TABLE}];str r0,[sp,#24];'

        # Batch plane cache clean+invalidate once before LUT transform (in 256 KiB chunks).
        'ldr r0,[sp,#28];cbz r0,no_pre_ci;'
        f'ldr r0,[sp,#0];ldr r1,[sp,#36];{c("r2", CACHE_CLEAN_INVALIDATE | 1)}bl plut_cache_range;'
        f'ldr r0,[sp,#4];ldr r1,[sp,#40];{c("r2", CACHE_CLEAN_INVALIDATE | 1)}bl plut_cache_range;'

        # Apply YF4 transform in place, with the kernel for the loaded table size.
        f'no_pre_ci:{c("r0", MS_CLOCK)}ldr r0,[r0];str r0,[sp,#52];'
        f'ldr r0,[r7,#{ST_STRENGTH}];cmp r0,#3;it hi;movhi r0,#0;str r0,[sp,#44];'
        # Shift 3 uses the same mapped dispatcher as shift 1. Preserve the actual type in state.
        f'ldr r1,[r7,#{ST_SHIFT}];cmp r1,#{NU20};bhi err_desc;it eq;moveq r1,#1;'
        'cmp r11,#2;it eq;addeq r1,#3;'
        'mov r0,sp;mov r2,r11;mov r3,r10;bl plut_split;str r0,[sp,#60];'
        # Mode bits: valid, warm, timeout, caller on core 1, worker and caller
        # dispatch masks. Preserve the original worker result in ST_PEER.
        'orr r4,r4,r1;lsr.w r2,r0,#30;orr r4,r4,r2,lsl #4;orr r4,r4,#128;'
        # Batch plane cache clean once after LUT transform (in 256 KiB chunks).
        f'apply_done:{c("r0", MS_CLOCK)}ldr r0,[r0];str r0,[sp,#56];'
        'ldr r0,[sp,#28];cbz r0,no_post_cl;'
        f'ldr r0,[sp,#0];ldr r1,[sp,#36];{c("r2", CACHE_CLEAN | 1)}bl plut_cache_range;'
        f'ldr r0,[sp,#4];ldr r1,[sp,#40];{c("r2", CACHE_CLEAN | 1)}bl plut_cache_range;'
        f'no_post_cl:movs r0,#{R_OK};b record_done;'

        f'err_desc:movs r0,#{R_DESCRIPTOR};b record_done;'
        f'err_mode:movs r0,#{R_MODE};b record_done;'
        f'err_trans:movs r0,#{R_TRANSLATION};b record_done;'
        f'err_mem:movs r0,#{R_MEMORY};b record_done;'
        'err_code:'
        'record_done:cmp r9,#0;bne release_busy;'
        f'str r0,[r7,#{ST_CODE}];cmp r0,#{R_OK};bne release_busy;'
        f'ldr r2,[r7,#{ST_HIST_POS}];and r2,r2,#{HIST_ENTRIES - 1};add r2,r7,r2;strb r4,[r2,#{ST_RUN}];'
        f'{c("r1", RUN_MAGIC | PROFILES.index(PROFILE))}str r1,[r7,#{ST_RUN_TAG}];'
        # Only r7 is needed past this point: r4-r6, r8, r10, r11 are free. r0 = mode word.
        f'ldr r0,[sp,#44];ldr r2,[r7,#{ST_SHIFT}];orr r0,r0,r2,lsl #8;orr r0,r0,r8,lsl #16;'
        # Bits 24..31: strips the worker did (saturated; ST_PEER keeps the flags).
        f'ldr r2,[sp,#60];str r2,[r7,#{ST_PEER}];ubfx r2,r2,#0,#16;usat r2,#8,r2;orr r0,r0,r2,lsl #24;'
        f'{c("r1", MS_CLOCK)}ldr r1,[r1];'
        # Segments from the four timestamps [sp,#32] start, #48 loaded, #52 pre, #56 kernel; r1 = now.
        'ldr r3,[sp,#32];ldr r2,[sp,#48];subs r4,r2,r3;'     # r4 load
        'ldr r5,[sp,#52];subs r6,r5,r2;'                     # r6 pre-cache
        'ldr r2,[sp,#56];subs r8,r2,r5;'                     # r8 kernel
        'subs r10,r1,r2;subs r11,r1,r3;'                     # r10 post-cache, r11 total
        f'str r4,[r7,#{ST_T_LOAD}];str r6,[r7,#{ST_T_PRE}];str r8,[r7,#{ST_T_KERNEL}];'
        f'str r10,[r7,#{ST_T_POST}];str r11,[r7,#{ST_MS}];'
        f'ldr r1,[r7,#{ST_COUNT}];adds r1,#1;str r1,[r7,#{ST_COUNT}];'
        f'ldr r2,[r7,#{ST_HIST_POS}];and r2,r2,#{HIST_ENTRIES - 1};add r3,r7,r2,lsl #5;'
        f'adds r2,#1;and r2,r2,#{HIST_ENTRIES - 1};str r2,[r7,#{ST_HIST_POS}];add r3,r3,#{ST_HIST};'
        f'ldr r2,[r7,#{ST_SIZE}];str r1,[r3,#0];str r2,[r3,#4];str r0,[r3,#8];str r11,[r3,#12];'
        'str r4,[r3,#16];str r6,[r3,#20];str r8,[r3,#24];str r10,[r3,#28];'
        f'release_busy:dmb sy;movs r0,#0;str r0,[r7,#{ST_BUSY}];'
        'hook_out:add sp,#64;pop {r4-r11,pc};'
    )


def _gate_asm(hooks):
    if isinstance(hooks, int):
        hooks = (hooks,)
    sites = ''.join(c('r1', site + 5) + 'cmp r5,r1;beq gate_hit;' for site in date_stamp.CALL_SITES)
    calls = ''.join(f'ldr r0,[sp];mov r1,r4;mov r2,r5;{n(h)}' for h in hooks)
    return (
        f'push {{r0-r3,r5,lr}};mov r5,lr;{sites}b gate_out;'
        f'gate_hit:{calls}'
        f'gate_out:pop {{r0-r3,r5,lr}};push.w {{r4-r8,lr}};movs r6,#1;mov r5,r0;movs r1,#0;'
        f'.balign 4;ldr.w pc,[pc,#0];.word {date_stamp.RESUME | 1};'
    )


def _is_empty_gate_asm(get, state_offset, release_fn):
    """Hook at 0x100CC704 (post-check unlock, r0=is_empty, r5=pool_idx): if not empty,
    unlock, release our 64 MiB lease if held in r5, and re-check emptiness."""
    return (
        f'mov r4,r0;mov r0,r5;{n(0x100CC878)}'
        'cmp r4,#0;bne emp_out;'
        f'{n(get)}cmp r0,#0;beq emp_out;'
        f'{c("r1", state_offset)}add r1,r0,r1;'
        f'ldr r2,[r1,#{ST_WRAPPER}];cmp r2,#0;beq emp_out;'
        f'ldr r2,[r1,#{ST_POOL_IDX}];cmp r2,r5;bne emp_out;'
        f'add r2,r1,#{ST_BUSY};ldrex r3,[r2];cmp r3,#0;bne emp_clrex;'
        'movs r0,#1;strex r3,r0,[r2];cmp r3,#0;bne emp_out;dmb sy;'
        f'push {{r1,r2}};mov r0,r1;{n(release_fn)}pop {{r1,r2}};'
        'dmb sy;movs r0,#0;str r0,[r2];'
        f'mov r0,r5;{n(0x100CC890)}mov r0,r5;{n(0x100CC6B6)}mov r4,r0;mov r0,r5;{n(0x100CC878)}'
        'b emp_out;'
        'emp_clrex:clrex;'
        'emp_out:'
        f'.balign 4;ldr.w pc,[pc,#0];.word {POOL_IS_EMPTY_RESUME | 1};'
    )


def _teardown_gate_asm(get, state_offset, release_fn):
    """Hook at 0x100CC710(r0=pool_idx): release our 64 MiB lease before pool deactivation."""
    return (
        'push {r0-r3,r4,lr};mov r4,r0;'
        f'{n(get)}cmp r0,#0;beq td_out;'
        f'{c("r1", state_offset)}add r1,r0,r1;'
        f'ldr r2,[r1,#{ST_WRAPPER}];cmp r2,#0;beq td_out;'
        f'ldr r2,[r1,#{ST_POOL_IDX}];cmp r2,r4;bne td_out;'
        f'add r2,r1,#{ST_BUSY};ldrex r3,[r2];cmp r3,#0;bne td_clrex;'
        'movs r0,#1;strex r3,r0,[r2];cmp r3,#0;bne td_out;dmb sy;'
        f'push {{r1,r2}};mov r0,r1;{n(release_fn)}pop {{r1,r2}};'
        'dmb sy;movs r0,#0;str r0,[r2];b td_out;'
        'td_clrex:clrex;'
        'td_out:pop {r0-r3,r4,lr};'
        f'push {{r4,r5,r6,lr}};movs r4,#1;mov r6,r0;{n(0x100CC890)}'
        f'.balign 4;ldr.w pc,[pc,#0];.word {POOL_TEARDOWN_RESUME | 1};'
    )


def _pool_listener_asm(get, state_offset, release_fn):
    """Core pool listener(r0=pool_idx): the teardown gate's release logic without the stock prologue."""
    return (
        'push {r4,lr};mov r4,r0;'
        f'{n(get)}cmp r0,#0;beq pl_out;'
        f'{c("r1", state_offset)}add r1,r0,r1;'
        f'ldr r2,[r1,#{ST_WRAPPER}];cmp r2,#0;beq pl_out;'
        f'ldr r2,[r1,#{ST_POOL_IDX}];cmp r2,r4;bne pl_out;'
        f'add r2,r1,#{ST_BUSY};ldrex r3,[r2];cmp r3,#0;bne pl_clrex;'
        'movs r0,#1;strex r3,r0,[r2];cmp r3,#0;bne pl_out;dmb sy;'
        f'push {{r1,r2}};mov r0,r1;{n(release_fn)}pop {{r1,r2}};'
        'dmb sy;movs r0,#0;str r0,[r2];b pl_out;'
        'pl_clrex:clrex;'
        'pl_out:pop {r4,pc};'
    )


def _mipu_hook_asm(get, state_offset, mipu_buf, stock_snap, hud_state=None, tick_fn=None, popup_tick=None):
    """Hook at 0x100C93B6(r0=mipu_handle, r1=param_struct, r2, r3) for 60fps MIPU Live View LUT preview.

    Only intercepts the 5 Live View / Video return addresses (MIPU0/1 init 0x42180802 and
    per-frame refresh 0x100C9FBE/0x100C9FD2). Still photo capture (0x42180801) passes
    straight through untouched so the exact 64 MiB .YF4 3D LUT runs cleanly at 0x10096EE6.
    Snapshots stock TONE_LUT and Y2C_GAIN whenever LV_START or a Picture Control refresh passes
    them non-null, so steady AWB LV_REFRESH frames (where stock clears +0x5C/+0x78) can still
    compose or restore all 3 tables (CMAT + TONE + Y2C) identically to LV_START!
    """
    def cur(reg):
        """reg = the snapshot block of the instance being served (per-call stack slot in plut_mipu_overlay)."""
        return f'ldr {reg},[sp,#536];'

    lv_checks = ''.join(f'{c("r12", site)}cmp lr,r12;beq mipu_lv_hit;' for site in MIPU_LV_RETURN_SITES)
    still_checks = ''.join(f'{c("r12", site)}cmp lr,r12;beq mipu_still_chk;' for site in MIPU_STILL_RETURN_SITES)
    hud_check = ''
    if hud_state and tick_fn:
        hud_check = (
            f'{c("r0", hud_state)}ldr r1,[r0,#8];cbz r1,mipu_hud_ok;'
            f'{n(tick_fn)}'
            'mipu_hud_ok:'
        )
    # Every MIPU call (live view runs it each frame) first lets the capture dialog time out.
    popup = f'push {{r0-r5,r12,lr}};{n(popup_tick)}pop {{r0-r5,r12,lr}};' if popup_tick else ''
    return (
        f'mipu_gate:{popup}{lv_checks}{still_checks}'
        # Diagnostics (block 1 +SNAP_DIAG): stock parameter applies from other sites:
        # +0 calls passing TONE, +4 last such caller, +8 all calls, +12 last caller.
        'mipu_other:push {r0-r3};'
        f'{c("r3", stock_snap + STOCK_SNAP_BYTES + SNAP_DIAG)}ldr r2,[r3,#8];adds r2,#1;str r2,[r3,#8];str lr,[r3,#12];'
        'ldr r2,[r1,#0x5c];cbz r2,ng_skip;ldr r2,[r3];adds r2,#1;str r2,[r3];str lr,[r3,#4];'
        'ng_skip:pop {r0-r3};'
        'mipu_call_stock:'
        'push.w {r4-r8,lr};mov r5,r1;mov r4,r0;mov.w r7,#0;'
        f'.balign 4;ldr.w pc,[pc,#0];.word {MIPU_APPLY_RESUME | 1};'

        # Still Capture (0x42180801) gate: only intercept when a 512 B Direct-ISP preset is active.
        'mipu_still_chk:push {r0,r1};'
        f'{c("r0", mipu_buf)}ldr r1,[r0,#0];{c("r12", MIPU_MAGIC)}cmp r1,r12;bne still_no;'
        f'ldr r1,[r0,#4];tst r1,#{MIPU_FLAG_DIRECT_ISP};bne still_go;'
        'still_no:pop {r0,r1};b mipu_other;'
        'still_go:pop {r0,r1};'
        'mipu_still_hit:push {r4-r8,lr};mov r4,r0;mov r5,r1;'
        'bl mipu_call_stock;'
        'mov r6,r0;cmp r6,#0;bne still_ret;'
        'ldrb r0,[r4,#4];cmp r0,#1;bne still_go2;ldr r0,[r5,#0xcc];cmp r0,#0;bne still_ret;'
        f'still_go2:{c("r0", mipu_buf)}ldr r1,[r0,#0];{c("r2", MIPU_MAGIC)}cmp r1,r2;bne still_ret;'
        f'ldr r1,[r0,#4];tst r1,#{MIPU_FLAG_DIRECT_ISP};beq still_ret;'
        f'{n(get)}cmp r0,#0;beq still_ret;'
        f'{c("r1", state_offset)}add r0,r0,r1;'
        f'ldr r1,[r0,#{ST_SLOT}];cmp r1,#0;beq still_ret;cmp r1,#{LUT_SLOTS};bhi still_ret;'
        f'ldr r2,[r0,#{ST_STRENGTH}];cmp r2,#3;it hi;movhi r2,#0;'
        'mov r0,r4;mov r1,r5;movs r3,#1;bl plut_mipu_overlay;'
        'still_ret:mov r0,r6;pop {r4-r8,pc};'

        # A new generation (LUT switched) on a frame that passes no TONE / Y2C / HSL: hand the
        # stock this instance's snapshot tables, as a Picture Control change does, so the stock
        # writes them inside its own apply and the overlay below composes on top. Tables written
        # only after the apply do not take (device 2026-12-09: the LV-start compose, where the
        # stock passed TONE in the same call, showed the full LUT; an i-menu switch, composed
        # from the snapshot after the apply, only showed the CMAT change). The stock walks 22
        # HSL slots (0x100C969C), our snapshot keeps 12: those go through a 22-entry array on
        # this frame. r8 = injected mask; the pointers are cleared again after the overlay.
        'mipu_lv_hit:push {r4-r8,lr};sub sp,#96;mov r4,r0;mov r5,r1;movs r8,#0;push {r2,r3};'
        f'ldrb r0,[r4,#4];cmp r0,#1;bhi inj_done;{c("r1", stock_snap)}bne inj_k0;{c("r2", STOCK_SNAP_BYTES)}add r1,r1,r2;'
        f'inj_k0:ldr r2,[r1,#{SNAP_APPLIED}];ldr r3,[r1,#{SNAP_GEN}];cmp r2,r3;beq inj_done;'
        f'ldr r2,[r1,#{SNAP_FLAGS}];'
        f'tst r2,#1;beq inj_y;ldr r0,[r5,#0x5c];cbnz r0,inj_y;add r0,r1,#{SNAP_TONE_PTRS};str r0,[r5,#0x5c];orr r8,r8,#1;'
        f'inj_y:tst r2,#2;beq inj_h;ldr r0,[r5,#0x78];cbnz r0,inj_h;add r0,r1,#{SNAP_Y2C_PTRS};str r0,[r5,#0x78];orr r8,r8,#2;'
        f'inj_h:tst r2,#4;beq inj_rg;ldr r0,[r5,#0x68];cmp r0,#0;bne inj_rg;{c("r0", SNAP_HSL_PTRS)}add r0,r1,r0;'
        'add r3,sp,#8;movs r2,#0;'
        'inj_hc:ldr r12,[r0,r2,lsl #2];str r12,[r3,r2,lsl #2];adds r2,#1;cmp r2,#12;blo inj_hc;'
        'mov r12,#0;'
        'inj_hz:str r12,[r3,r2,lsl #2];adds r2,#1;cmp r2,#22;blo inj_hz;'
        'str r3,[r5,#0x68];orr r8,r8,#4;'
        f'inj_rg:ldr r2,[r1,#{SNAP_FLAGS}];tst r2,#0x10;beq inj_done;ldr r0,[r5,#0x64];cmp r0,#0;bne inj_done;'
        f'{c("r0", SNAP_RGB65_PTRS)}add r0,r1,r0;str r0,[r5,#0x64];orr r8,r8,#8;'
        'inj_done:pop {r2,r3};mov r0,r4;mov r1,r5;dmb sy;'
        'bl mipu_call_stock;'
        'mov r6,r0;cmp r6,#0;bne mipu_ret;'
        'ldrb r0,[r4,#4];cmp r0,#1;bne mipu_lv_go;ldr r0,[r5,#0xcc];cmp r0,#0;bne mipu_ret;'
        'mipu_lv_go:'
        f'{n(get)}cmp r0,#0;beq mipu_ret;'
        + hud_check +
        # Select this instance's snapshot block (handle byte +4) in per-call stack slot [sp,#88].
        f'ldrb r0,[r4,#4];{c("r1", stock_snap)}cmp r0,#1;bne mipu_k0;{c("r2", STOCK_SNAP_BYTES)}add r1,r1,r2;'
        'mipu_k0:str r1,[sp,#88];'
        f'{c("r2", SNAP_DIAG)}ldr r0,[r1,r2];adds r0,#1;str r0,[r1,r2];'
        'mov r0,r5;bl plut_snap_stock;'
        f'{c("r0", mipu_buf)}ldr r0,[r0,#0];{c("r1", MIPU_MAGIC)}cmp r0,r1;bne mipu_chk_off;'
        f'{n(get)}cmp r0,#0;beq mipu_chk_off;'
        f'{c("r1", state_offset)}add r0,r0,r1;'
        f'ldr r1,[r0,#{ST_SLOT}];cmp r1,#0;beq mipu_chk_off;cmp r1,#{LUT_SLOTS};bhi mipu_chk_off;'
        f'ldr r2,[r0,#{ST_STRENGTH}];cmp r2,#3;it hi;movhi r2,#0;'
        'mov r0,r4;mov r1,r5;movs r3,#0;bl plut_mipu_overlay;b mipu_ret;'
        # LUT is OFF: if mipu_gen != applied_gen, restore stock TONE + Y2C from stock_snap!
        f'mipu_chk_off:ldr r0,[sp,#88];ldr r1,[r0,#{SNAP_APPLIED}];ldr r2,[r0,#{SNAP_GEN}];cmp r1,r2;beq mipu_ret;'
        'mov r1,r0;mov r0,r4;bl plut_restore_stock;'
        'mipu_ret:cmp r8,#0;beq mipu_ret2;movs r0,#0;'
        'tst r8,#1;it ne;strne r0,[r5,#0x5c];tst r8,#2;it ne;strne r0,[r5,#0x78];'
        'tst r8,#4;it ne;strne r0,[r5,#0x68];tst r8,#8;it ne;strne r0,[r5,#0x64];'
        'mipu_ret2:mov r0,r6;add sp,#96;pop {r4-r8,pc};'

        # plut_snap_stock(r0=param_struct, r1=snap_ptr): snapshot any non-null stock TONE/Y2C tables into snap_ptr.
        'plut_snap_stock:push {r4-r9,lr};mov r4,r0;mov r5,r1;'
        'ldr r6,[r4,#0x5c];cmp r6,#0;beq sn_y2c;'
        f'{c("r1", SNAP_DIAG + 4)}ldr r0,[r5,r1];adds r0,#1;str r0,[r5,r1];'
        'movs r7,#0;'
        'sn_tn:ldr r8,[r6,r7,lsl #2];cmp r8,#0;beq sn_tn_n;'
        f'movw r0,#412;mul r0,r7,r0;add r9,r5,r0;add r9,r9,#{SNAP_TONE_DATA};'
        f'add r0,r5,#{SNAP_TONE_PTRS};str r9,[r0,r7,lsl #2];'
        'mov r0,r8;mov r1,r9;movs r2,#103;'
        'sn_tcp:ldr r3,[r0],#4;str r3,[r1],#4;subs r2,#1;bne sn_tcp;'
        f'ldr r0,[r5,#{SNAP_FLAGS}];orr r0,r0,#1;str r0,[r5,#{SNAP_FLAGS}];'
        'sn_tn_n:adds r7,#1;cmp r7,#6;blo sn_tn;'
        'sn_y2c:ldr r6,[r4,#0x78];cmp r6,#0;beq sn_hsl;'
        'movs r7,#0;'
        'sn_y2:adds r0,r7,#2;ldr r8,[r6,r0,lsl #2];cmp r8,#0;beq sn_y2_n;'
        f'movw r0,#516;mul r0,r7,r0;{c("r1", SNAP_Y2C_DATA)}add r9,r5,r1;add r9,r9,r0;'
        f'add r0,r5,#{SNAP_Y2C_PTRS + 8};str r9,[r0,r7,lsl #2];'
        'mov r0,r8;mov r1,r9;movs r2,#129;'
        'sn_ycp:ldr r3,[r0],#4;str r3,[r1],#4;subs r2,#1;bne sn_ycp;'
        f'ldr r0,[r5,#{SNAP_FLAGS}];orr r0,r0,#2;str r0,[r5,#{SNAP_FLAGS}];'
        'sn_y2_n:adds r7,#1;cmp r7,#2;blo sn_y2;'
        # Snapshot non-null stock 32-sector HSL matrices (param+0x68 slots 0..11, 12 x 64 B).
        'sn_hsl:ldr r6,[r4,#0x68];cmp r6,#0;beq sn_cmat;'
        'movs r7,#0;'
        'sn_hs:ldr r8,[r6,r7,lsl #2];cmp r8,#0;beq sn_hs_n;'
        f'lsls r0,r7,#6;{c("r1", SNAP_HSL_DATA)}add r9,r5,r1;add r9,r9,r0;'
        f'{c("r0", SNAP_HSL_PTRS)}add r0,r5,r0;str r9,[r0,r7,lsl #2];'
        'mov r0,r8;mov r1,r9;movs r2,#16;'
        'sn_hcp:ldr r3,[r0],#4;str r3,[r1],#4;subs r2,#1;bne sn_hcp;'
        f'ldr r0,[r5,#{SNAP_FLAGS}];orr r0,r0,#4;str r0,[r5,#{SNAP_FLAGS}];'
        'sn_hs_n:adds r7,#1;cmp r7,#12;blo sn_hs;'
        # Snapshot the stock CMAT (param+0x54, 10 x s16) when the frame passes one.
        'sn_cmat:ldr r6,[r4,#0x54];cmp r6,#0;beq sn_rgb;'
        f'{c("r1", SNAP_DIAG + 8)}ldr r0,[r5,r1];adds r0,#1;str r0,[r5,r1];'
        f'{c("r1", SNAP_CMAT)}add r1,r5,r1;movs r2,#10;'
        'sn_ccp:ldrh r3,[r6],#2;strh r3,[r1],#2;subs r2,#1;bne sn_ccp;'
        f'ldr r0,[r5,#{SNAP_FLAGS}];orr r0,r0,#8;str r0,[r5,#{SNAP_FLAGS}];'
        # Snapshot non-null stock 65/129-pt RGB curves (param+0x64 slots 0..5, 6 x 132 B).
        'sn_rgb:ldr r6,[r4,#0x64];cmp r6,#0;beq sn_done;'
        'movs r7,#0;'
        'sn_rg:ldr r8,[r6,r7,lsl #2];cmp r8,#0;beq sn_rg_n;'
        f'movs r0,#132;mul r0,r7,r0;{c("r1", SNAP_RGB65_DATA)}add r9,r5,r1;add r9,r9,r0;'
        f'{c("r0", SNAP_RGB65_PTRS)}add r0,r5,r0;str r9,[r0,r7,lsl #2];'
        'mov r0,r8;mov r1,r9;movs r2,#33;'
        'sn_rcp:ldr r3,[r0],#4;str r3,[r1],#4;subs r2,#1;bne sn_rcp;'
        f'ldr r0,[r5,#{SNAP_FLAGS}];orr r0,r0,#0x10;str r0,[r5,#{SNAP_FLAGS}];'
        'sn_rg_n:adds r7,#1;cmp r7,#6;blo sn_rg;'
        'sn_done:dmb sy;pop {r4-r9,pc};'

        # plut_restore_stock(r0=mipu_handle, r1=snap_ptr): restore raw stock TONE + Y2C + HSL when switching LUT to OFF.
        'plut_restore_stock:push {r4-r7,lr};mov r4,r0;mov r5,r1;'
        f'ldr r6,[r5,#{SNAP_FLAGS}];'
        f'tst r6,#8;beq rs_tone;mov r0,r4;{c("r1", SNAP_CMAT)}add r1,r5,r1;{n(MIPU_WRITE_CMAT)}'
        'rs_tone:tst r6,#1;beq rs_y2c;'
        'movs r7,#0;'
        f'rs_tn:add r0,r5,#{SNAP_TONE_PTRS};ldr r3,[r0,r7,lsl #2];cmp r3,#0;beq rs_tn_n;'
        f'mov r0,r4;and r1,r7,#1;lsrs r2,r7,#1;{n(MIPU_WRITE_TONE)}'
        'rs_tn_n:adds r7,#1;cmp r7,#6;blo rs_tn;'
        'rs_y2c:tst r6,#2;beq rs_hsl;'
        'movs r7,#0;'
        f'rs_y2:add r0,r5,#{SNAP_Y2C_PTRS + 8};ldr r3,[r0,r7,lsl #2];cmp r3,#0;beq rs_y2_n;'
        f'mov r0,r4;mov r1,r7;movs r2,#1;{n(MIPU_WRITE_Y2C)}'
        'rs_y2_n:adds r7,#1;cmp r7,#2;blo rs_y2;'
        'rs_hsl:tst r6,#4;beq rs_rgb;'
        'movs r7,#0;'
        f'rs_hs:{c("r0", SNAP_HSL_PTRS)}add r0,r5,r0;ldr r2,[r0,r7,lsl #2];cmp r2,#0;beq rs_hs_n;'
        f'mov r0,r4;mov r1,r7;{n(MIPU_WRITE_HSL)}'
        'rs_hs_n:adds r7,#1;cmp r7,#12;blo rs_hs;'
        'rs_rgb:tst r6,#0x10;beq rs_done;'
        'movs r7,#0;'
        f'rs_rg:{c("r0", SNAP_RGB65_PTRS)}add r0,r5,r0;ldr r3,[r0,r7,lsl #2];cmp r3,#0;beq rs_rg_n;'
        f'mov r0,r4;and r1,r7,#1;lsrs r2,r7,#1;{n(MIPU_WRITE_RGB65)}'
        'rs_rg_n:adds r7,#1;cmp r7,#6;blo rs_rg;'
        f'rs_done:{c("r1", SNAP_DIAG + 20)}ldr r0,[r5,r1];adds r0,#1;str r0,[r5,r1];'
        f'ldr r0,[r5,#{SNAP_GEN}];str r0,[r5,#{SNAP_APPLIED}];dmb sy;pop {{r4-r7,pc}};'

        # plut_mipu_overlay(r0=mipu_handle, r1=param_struct, r2=strength 0..3, r3=is_still 0|1):
        # Composes compiled CMAT + 3x205 TONE_LUT + 257 Y2C_GAIN + HS01 onto stock tables,
        # blended by strength weight w = 4 - strength (4=100%, 3=75%, 2=50%, 1=25%).
        # When MIPU_FLAG_DIRECT_ISP is set in mipu_buf+4, uses full strength weight and 1.00x
        # chroma gain (no preview mix / trim) so Live View, Video, and Still Capture match 1:1.
        # When is_still (sp+528) is 1, never reads or mutates Live View's stock_snap block.
        'plut_mipu_overlay:push {r4-r11,lr};sub sp,#544;'
        'mov r4,r0;mov r5,r1;str r3,[sp,#528];'
        f'ldrb r0,[r4,#4];{c("r1", stock_snap)}cmp r0,#1;bne ov_k0;{c("r0", STOCK_SNAP_BYTES)}add r1,r1,r0;'
        'ov_k0:str r1,[sp,#536];'
        # Only Direct-ISP (1 KiB .NP3) uses full-strength / RGB65 mode; 64 MiB .YF4 always uses
        # the classic v0.8.1 MP01+HS01 preview path (even if the file carries a 1024 B RG01 header).
        f'{c("r6", mipu_buf)}ldr r0,[r6,#4];and r0,r0,#{MIPU_FLAG_DIRECT_ISP};str r0,[sp,#532];'
        'rsb r2,r2,#4;cmp r0,#0;bne ov_w_ok;'
        f'movs r3,#{PREVIEW_MIX_QUARTERS};mul r2,r2,r3;adds r2,#2;lsrs r2,r2,#2;'
        'cmp r2,#1;it lo;movlo r2,#1;'
        'ov_w_ok:str r2,[sp,#524];'

        # 1. CMAT (3x3 Q10 left-multiply: out = our_cmat * stock_cmat, blended with stock by w/4)
        # No CMAT in this frame (settings refresh): use the snapshot when the LUT changed (LV only).
        'ldr r7,[r5,#0x54];cmp r7,#0;bne cm_have;'
        'ldr r0,[sp,#528];cmp r0,#0;bne ov_tone;'
        f'{cur("r0")}ldr r1,[r0,#{SNAP_APPLIED}];ldr r2,[r0,#{SNAP_GEN}];cmp r1,r2;beq ov_tone;'
        f'ldr r1,[r0,#{SNAP_FLAGS}];tst r1,#8;beq ov_tone;{c("r1", SNAP_CMAT)}add r7,r0,r1;'
        'cm_have:'
        'add r8,r6,#8;'          # r8 = our_cmat[0..8] (int16)
        'movs r9,#0;'            # r9 = row (0..2)
        'cm_row:movs r10,#0;'    # r10 = col (0..2)
        'cm_col:'
        'add r0,r9,r9,lsl #1;lsls r0,r0,#1;add r0,r8,r0;'  # &our[row*3]
        'lsls r1,r10,#1;add r1,r7,r1;'                     # &stock[col]
        'ldrsh r2,[r0,#0];ldrsh r3,[r1,#0];mul r11,r2,r3;'
        'ldrsh r2,[r0,#2];ldrsh r3,[r1,#6];mla r11,r2,r3,r11;'
        'ldrsh r2,[r0,#4];ldrsh r3,[r1,#12];mla r11,r2,r3,r11;'
        'add r11,r11,#512;asrs r11,r11,#10;ssat r11,#13,r11;'
        'add r0,r9,r9,lsl #1;add r0,r0,r10;'
        'ldr r2,[sp,#524];cmp r2,#4;beq cm_st;'
        'ldrsh r3,[r7,r0,lsl #1];rsb r1,r2,#4;'
        'mul r11,r11,r2;mla r11,r3,r1,r11;add r11,r11,#2;asrs r11,r11,#2;ssat r11,#13,r11;'
        'cm_st:strh r11,[sp,r0,lsl #1];'
        'adds r10,#1;cmp r10,#3;blo cm_col;'
        'adds r9,#1;cmp r9,#3;blo cm_row;'
        'ldrh r0,[r7,#18];strh r0,[sp,#18];'
        f'mov r0,r4;mov r1,sp;{n(MIPU_WRITE_CMAT)}'
        'ldr r0,[sp,#528];cmp r0,#0;bne ov_tone;'
        f'{cur("r0")}{c("r1", SNAP_DIAG + 16)}ldr r2,[r0,r1];adds r2,#1;str r2,[r0,r1];'

        # 2. TONE_LUT R/G/B: skipped only for Direct-ISP RGB65 when RG01 is actually valid
        # (uses param+0x64 65/129-pt instead); otherwise falls back to 17-pt MP01 TONE_LUT.
        f'ov_tone:ldr r0,[sp,#532];cmp r0,#0;beq tn_use_mp01;'
        f'ldr r0,[r6,#4];tst r0,#{MIPU_FLAG_RGB65};beq tn_use_mp01;'
        f'ldr r0,[r6,#{MIPU_TOTAL_BYTES}];{c("r1", RGB65_MAGIC)}cmp r0,r1;bne tn_use_mp01;'
        f'ldr r0,[r6,#{MIPU_TOTAL_BYTES + 4}];tst r0,#{RGB65_FLAG_VALID};bne tn_skip_rgb65;'
        'tn_use_mp01:'
        'ldr r7,[r5,#0x5c];cmp r7,#0;bne tn_have;'
        'ldr r0,[sp,#528];cmp r0,#0;bne ov_rgb65;'
        f'{cur("r0")}ldr r1,[r0,#{SNAP_APPLIED}];ldr r2,[r0,#{SNAP_GEN}];cmp r1,r2;beq ov_rgb65;'
        f'ldr r1,[r0,#{SNAP_FLAGS}];tst r1,#1;beq ov_rgb65;add r7,r0,#{SNAP_TONE_PTRS};'
        'tn_have:movs r8,#0;'    # r8 = slot (0..5)
        'tn_slot:ldr r9,[r7,r8,lsl #2];cmp r9,#0;beq tn_next;'
        'ldrh r10,[r9,#408];cmp r10,#256;blo tn_next;'     # r10 = M = stock[204]
        'mvn r0,#0;udiv r0,r0,r10;adds r0,#1;str r0,[sp,#516];'  # inv_M = ceil(2^32 / M)
        'lsrs r0,r8,#1;movs r1,#34;mul r0,r0,r1;add r0,r6,r0;adds r0,#28;str r0,[sp,#520];'  # curve ptr
        'movs r11,#0;'           # r11 = prev (monotonicity floor)
        'movs r3,#0;'            # r3 = i (0..204)
        'tn_i:ldrh r0,[r9,r3,lsl #1];'
        'ldr r12,[sp,#516];umull r1,r2,r0,r12;'
        'lsrs r1,r1,#16;orr r0,r1,r2,lsl #16;'             # pos in [0..65536]
        'ldr r12,[sp,#520];'
        'cmp r0,#65536;blo tn_interp;'
        'ldrh r0,[r12,#32];b tn_scale;'
        'tn_interp:lsrs r1,r0,#12;ubfx r2,r0,#0,#12;'      # idx = 0..15, frac = 0..4095
        'ldrh r0,[r12,r1,lsl #1];adds r1,#1;ldrh r1,[r12,r1,lsl #1];'
        'subs r1,r1,r0;mul r1,r1,r2;asrs r1,r1,#12;add r0,r0,r1;'
        'tn_scale:mul r0,r0,r10;add r0,r0,#2048;lsrs r0,r0,#12;'
        'ldr r2,[sp,#524];cmp r2,#4;beq tn_clamp;'
        'ldrh r1,[r9,r3,lsl #1];rsb r12,r2,#4;'
        'mul r0,r0,r2;mla r0,r1,r12,r0;add r0,r0,#2;lsrs r0,r0,#2;'
        'tn_clamp:cmp r0,r11;it lo;movlo r0,r11;'
        'cmp r0,r10;it hi;movhi r0,r10;'
        'mov r11,r0;strh r0,[sp,r3,lsl #1];'
        'adds r3,#1;cmp r3,#205;blo tn_i;'
        'movs r0,#0;strh r0,[sp,#410];'
        f'mov r0,r4;and r1,r8,#1;lsrs r2,r8,#1;mov r3,sp;{n(MIPU_WRITE_TONE)}'
        'ldr r0,[sp,#528];cmp r0,#0;bne tn_next;'
        f'{cur("r0")}{c("r1", SNAP_DIAG + 12)}ldr r2,[r0,r1];adds r2,#1;str r2,[r0,r1];'
        'tn_next:adds r8,#1;cmp r8,#6;blo tn_slot;b ov_rgb65;'
        'tn_skip_rgb65:ldr r0,[sp,#528];cmp r0,#0;bne ov_rgb65;'
        f'{cur("r0")}ldr r1,[r0,#{SNAP_APPLIED}];ldr r2,[r0,#{SNAP_GEN}];cmp r1,r2;beq ov_rgb65;'
        f'ldr r1,[r0,#{SNAP_FLAGS}];tst r1,#1;beq ov_rgb65;'
        f'add r7,r0,#{SNAP_TONE_PTRS};movs r8,#0;'
        'tn_rs:ldr r3,[r7,r8,lsl #2];cmp r3,#0;beq tn_rsn;'
        f'mov r0,r4;and r1,r8,#1;lsrs r2,r8,#1;{n(MIPU_WRITE_TONE)}'
        'tn_rsn:adds r8,#1;cmp r8,#6;blo tn_rs;'

        # 2b. 65/129-pt RGB curve (RG01 at mipu_buf+408 -> param+0x64 via MIPU_WRITE_RGB65):
        # Active only for Direct-ISP RGB65 (.NP3); 64 MiB .YF4 falls through to rgb65_no so
        # legacy 1024 B preview headers take the same v0.8.1 MP01+HS01 path as 512 B files.
        f'ov_rgb65:ldr r0,[sp,#532];cmp r0,#0;beq rgb65_no;'
        f'ldr r0,[r6,#{MIPU_TOTAL_BYTES}];{c("r1", RGB65_MAGIC)}cmp r0,r1;bne rgb65_no;'
        f'ldr r0,[r6,#{MIPU_TOTAL_BYTES + 4}];tst r0,#{RGB65_FLAG_VALID};beq rgb65_no;'
        'ldr r7,[r5,#0x64];cmp r7,#0;bne rg_have;'
        'ldr r0,[sp,#528];cmp r0,#0;bne ov_y2c;'
        f'{cur("r0")}ldr r1,[r0,#{SNAP_APPLIED}];ldr r2,[r0,#{SNAP_GEN}];cmp r1,r2;beq ov_y2c;'
        f'ldr r1,[r0,#{SNAP_FLAGS}];tst r1,#0x10;beq ov_y2c;{c("r1", SNAP_RGB65_PTRS)}add r7,r0,r1;'
        'rg_have:movs r8,#0;'
        'rg_slot:ldr r9,[r7,r8,lsl #2];cmp r9,#0;beq rg_next;'
        'ldrh r0,[r9,#130];ldrh r1,[r9,#128];'             # r0=stock[65], r1=stock[64]
        'cmp r0,#0;beq rg_chk65;cmp r0,r1;blo rg_chk65;movs r10,#66;b rg_cnt_ok;'
        'rg_chk65:cmp r1,#0;beq rg_chk63;ldrh r2,[r9,#126];cmp r1,r2;blo rg_chk63;movs r10,#65;b rg_cnt_ok;'
        'rg_chk63:cmp r0,#0;bne rg_next;cmp r1,#0;bne rg_next;ldrh r2,[r9,#124];cmp r2,#0;beq rg_next;movs r10,#63;'
        f'rg_cnt_ok:lsrs r0,r8,#1;movs r1,#130;mul r0,r0,r1;add r0,r6,r0;add r0,r0,#{MIPU_TOTAL_BYTES + 8};str r0,[sp,#520];'
        'movs r11,#0;movs r3,#0;'
        'rg_i:ldrh r0,[r9,r3,lsl #1];ldr r12,[sp,#520];'
        'movw r1,#4095;cmp r0,r1;blo rg_interp;'
        'ldrh r0,[r12,#128];b rg_blend;'
        'rg_interp:lsrs r1,r0,#6;and r2,r0,#63;'
        'ldrh r0,[r12,r1,lsl #1];adds r1,#1;ldrh r1,[r12,r1,lsl #1];'
        'subs r1,r1,r0;mul r1,r1,r2;adds r1,#32;asrs r1,r1,#6;add r0,r0,r1;'
        'rg_blend:ldr r2,[sp,#524];cmp r2,#4;beq rg_clamp;'
        'ldrh r1,[r9,r3,lsl #1];rsb r12,r2,#4;'
        'mul r0,r0,r2;mla r0,r1,r12,r0;adds r0,#2;lsrs r0,r0,#2;'
        'rg_clamp:cmp r0,r11;it lo;movlo r0,r11;'
        'movw r1,#4095;cmp r0,r1;it hi;movhi r0,r1;'
        'mov r11,r0;strh r0,[sp,r3,lsl #1];'
        'adds r3,#1;cmp r3,r10;blo rg_i;'
        'movs r0,#0;'
        'rg_pad:cmp r3,#66;bhs rg_wr;strh r0,[sp,r3,lsl #1];adds r3,#1;b rg_pad;'
        f'rg_wr:mov r0,r4;and r1,r8,#1;lsrs r2,r8,#1;mov r3,sp;{n(MIPU_WRITE_RGB65)}'
        'rg_next:adds r8,#1;cmp r8,#6;blo rg_slot;b ov_y2c;'
        'rgb65_no:ldr r0,[sp,#528];cmp r0,#0;bne ov_y2c;'
        f'{cur("r0")}ldr r1,[r0,#{SNAP_APPLIED}];ldr r2,[r0,#{SNAP_GEN}];cmp r1,r2;beq ov_y2c;'
        f'ldr r1,[r0,#{SNAP_FLAGS}];tst r1,#0x10;beq ov_y2c;'
        f'{c("r1", SNAP_RGB65_PTRS)}add r7,r0,r1;movs r8,#0;'
        'rg_rs:ldr r3,[r7,r8,lsl #2];cmp r3,#0;beq rg_rsn;'
        f'mov r0,r4;and r1,r8,#1;lsrs r2,r8,#1;{n(MIPU_WRITE_RGB65)}'
        'rg_rsn:adds r8,#1;cmp r8,#6;blo rg_rs;'

        # 3. Y2C_GAIN A/B: use [r5,#0x78] if non-null, else stock_snap when mipu_gen changed (LV only)!
        'ov_y2c:ldr r7,[r5,#0x78];cmp r7,#0;bne y2_have;'
        'ldr r0,[sp,#528];cmp r0,#0;bne ov_hsl;'
        f'{cur("r0")}ldr r1,[r0,#{SNAP_APPLIED}];ldr r2,[r0,#{SNAP_GEN}];cmp r1,r2;beq ov_hsl;'
        f'ldr r1,[r0,#{SNAP_FLAGS}];tst r1,#2;beq ov_hsl;add r7,r0,#{SNAP_Y2C_PTRS};'
        'y2_have:movs r8,#0;'    # r8 = bank (0..1)
        'y2_bank:adds r0,r8,#2;ldr r9,[r7,r0,lsl #2];cmp r9,#0;beq y2_next;'
        'ldr r0,[r6,#4];tst r0,#2;beq y2_color;'
        # B&W mode: at 100% zero all 129 words; at <100% scale stock chroma by (4-w)/4!
        'ldr r2,[sp,#524];cmp r2,#4;bne y2_bw_blend;'
        'mov r0,sp;movs r1,#0;movs r2,#129;'
        'y2_z:str r1,[r0],#4;subs r2,#1;bne y2_z;b y2_write;'
        'y2_bw_blend:rsb r2,r2,#4;movs r3,#0;'
        'y2_bwl:ldrh r0,[r9,r3,lsl #1];mul r0,r0,r2;add r0,r0,#2;lsrs r0,r0,#2;'
        'strh r0,[sp,r3,lsl #1];adds r3,#1;movw r1,#257;cmp r3,r1;blo y2_bwl;'
        'movs r0,#0;strh r0,[sp,#514];b y2_write;'
        'y2_color:add r10,r6,#0x82;movs r3,#0;'             # r10 = y2c[0..4], r3 = i (0..256)
        'y2_i:cmp r3,#32;bhi y2_s1;ldrh r0,[r10,#0];b y2_mul;'
        'y2_s1:cmp r3,#64;bhi y2_s2;ldrh r0,[r10,#0];ldrh r1,[r10,#2];subs r1,r1,r0;subs r2,r3,#32;mul r1,r1,r2;add r0,r0,r1,asr #5;b y2_mul;'
        'y2_s2:cmp r3,#128;bhi y2_s3;ldrh r0,[r10,#2];ldrh r1,[r10,#4];subs r1,r1,r0;subs r2,r3,#64;mul r1,r1,r2;add r0,r0,r1,asr #6;b y2_mul;'
        'y2_s3:cmp r3,#192;bhi y2_s4;ldrh r0,[r10,#4];ldrh r1,[r10,#6];subs r1,r1,r0;subs r2,r3,#128;mul r1,r1,r2;add r0,r0,r1,asr #6;b y2_mul;'
        'y2_s4:cmp r3,#224;bhi y2_s5;ldrh r0,[r10,#6];ldrh r1,[r10,#8];subs r1,r1,r0;subs r2,r3,#192;mul r1,r1,r2;add r0,r0,r1,asr #5;b y2_mul;'
        'y2_s5:ldrh r0,[r10,#8];'
        'y2_mul:ldr r1,[sp,#532];cmp r1,#0;bne y2_notrim;'
        f'movw r1,#{PREVIEW_CHROMA_TRIM_Q10};mul r0,r0,r1;add r0,r0,#512;lsrs r0,r0,#10;'
        'y2_notrim:ldr r2,[sp,#524];cmp r2,#4;beq y2_m2;'
        'rsb r1,r2,#4;lsls r1,r1,#10;mla r0,r0,r2,r1;add r0,r0,#2;lsrs r0,r0,#2;'
        'y2_m2:ldrh r1,[r9,r3,lsl #1];mul r0,r0,r1;add r0,r0,#512;lsrs r0,r0,#10;'
        f'movw r1,#{MIPU_Y2C_MAX};cmp r0,r1;it hi;movhi r0,r1;'
        'strh r0,[sp,r3,lsl #1];adds r3,#1;movw r1,#257;cmp r3,r1;blo y2_i;'
        'movs r0,#0;strh r0,[sp,#514];'
        f'y2_write:mov r0,r4;mov r1,r8;movs r2,#1;mov r3,sp;{n(MIPU_WRITE_Y2C)}'
        'ldr r0,[sp,#528];cmp r0,#0;bne y2_next;'
        f'{cur("r0")}{c("r1", SNAP_DIAG + 24)}ldr r2,[r0,r1];adds r2,#1;str r2,[r0,r1];'
        'y2_next:adds r8,#1;cmp r8,#2;blo y2_bank;'

        # 4. 32-sector per-hue HSL (HS01 at mipu_buf+144): left-multiply Q8 3x3 YCbCr matrix onto
        # stock param+0x68 slots 0..11 (bank 0 = even slots, bank 1 = odd slots). If HS01 is absent,
        # restore stock HSL when mipu_gen changed so switching from HS01 -> MP01 resets cleanly.
        f'ov_hsl:ldr r0,[r6,#{MIPU_BLOCK_BYTES}];{c("r1", HSL_MAGIC)}cmp r0,r1;bne hsl_no;'
        f'ldr r0,[r6,#{MIPU_BLOCK_BYTES + 4}];tst r0,#{HSL_FLAG_VALID};beq hsl_no;'
        'ldr r7,[r5,#0x68];cmp r7,#0;bne hsl_have;'
        'ldr r0,[sp,#528];cmp r0,#0;bne ov_mark;'
        f'{cur("r0")}ldr r1,[r0,#{SNAP_APPLIED}];ldr r2,[r0,#{SNAP_GEN}];cmp r1,r2;beq ov_mark;'
        f'ldr r1,[r0,#{SNAP_FLAGS}];tst r1,#4;beq ov_mark;{c("r1", SNAP_HSL_PTRS)}add r7,r0,r1;'
        'hsl_have:movs r0,#0;str r0,[sp,#520];'            # sp+520 = bank (0..1)
        'hsl_bank:ldr r0,[sp,#520];movs r1,#0;'
        'hsl_chk:add r2,r0,r1,lsl #1;ldr r3,[r7,r2,lsl #2];cmp r3,#0;beq hsl_bnext;'
        'add r2,sp,#400;str r3,[r2,r1,lsl #2];adds r1,#1;cmp r1,#6;blo hsl_chk;'
        'movs r8,#0;'                                       # r8 = sector k (0..31)
        f'add r9,r6,#{MIPU_BLOCK_BYTES + 8};'               # r9 = &hs01.sectors[k]
        'hsl_k:ldrsh r10,[r9,#0];ldrsh r11,[r9,#2];'        # r10 = A, r11 = B
        'ldr r2,[sp,#524];cmp r2,#4;beq hsl_ab_ok;'
        'rsb r3,r2,#4;lsls r3,r3,#8;mla r10,r10,r2,r3;add r10,r10,#2;asrs r10,r10,#2;'
        'mul r11,r11,r2;add r11,r11,#2;asrs r11,r11,#2;'
        'hsl_ab_ok:'
        # a' = ssat12((A*a + B*c + 128) >> 8), c' = ssat12((A*c - B*a + 128) >> 8)
        'ldr r0,[sp,#400];ldrsh r0,[r0,r8,lsl #1];'         # a
        'ldr r1,[sp,#408];ldrsh r1,[r1,r8,lsl #1];'         # c
        'mul r2,r10,r0;mla r2,r11,r1,r2;add r2,r2,#128;asrs r2,r2,#8;ssat r2,#12,r2;'
        'add r3,sp,#0;strh r2,[r3,r8,lsl #1];'
        'mul r2,r10,r1;mls r2,r11,r0,r2;add r2,r2,#128;asrs r2,r2,#8;ssat r2,#12,r2;'
        'add r3,sp,#128;strh r2,[r3,r8,lsl #1];'
        # e' = ssat12(e + ((E*a + F*c + 128) >> 8))
        'ldrsh r12,[r9,#4];ldrsh r3,[r9,#6];'               # E, F
        'ldr r2,[sp,#524];cmp r2,#4;beq hsl_ef1;'
        'mul r12,r12,r2;add r12,r12,#2;asrs r12,r12,#2;mul r3,r3,r2;add r3,r3,#2;asrs r3,r3,#2;'
        'hsl_ef1:mul r2,r12,r0;mla r2,r3,r1,r2;add r2,r2,#128;asrs r2,r2,#8;'
        'ldr r0,[sp,#416];ldrsh r0,[r0,r8,lsl #1];add r2,r2,r0;ssat r2,#12,r2;'
        'add r3,sp,#256;strh r2,[r3,r8,lsl #1];'
        # b' = ssat12((A*b + B*d + 128) >> 8), d' = ssat12((A*d - B*b + 128) >> 8)
        'ldr r0,[sp,#404];ldrsh r0,[r0,r8,lsl #1];'         # b
        'ldr r1,[sp,#412];ldrsh r1,[r1,r8,lsl #1];'         # d
        'mul r2,r10,r0;mla r2,r11,r1,r2;add r2,r2,#128;asrs r2,r2,#8;ssat r2,#12,r2;'
        'add r3,sp,#64;strh r2,[r3,r8,lsl #1];'
        'mul r2,r10,r1;mls r2,r11,r0,r2;add r2,r2,#128;asrs r2,r2,#8;ssat r2,#12,r2;'
        'add r3,sp,#192;strh r2,[r3,r8,lsl #1];'
        # f' = ssat12(f + ((E*b + F*d + 128) >> 8))
        'ldrsh r12,[r9,#4];ldrsh r3,[r9,#6];'
        'ldr r2,[sp,#524];cmp r2,#4;beq hsl_ef2;'
        'mul r12,r12,r2;add r12,r12,#2;asrs r12,r12,#2;mul r3,r3,r2;add r3,r3,#2;asrs r3,r3,#2;'
        'hsl_ef2:mul r2,r12,r0;mla r2,r3,r1,r2;add r2,r2,#128;asrs r2,r2,#8;'
        'ldr r0,[sp,#420];ldrsh r0,[r0,r8,lsl #1];add r2,r2,r0;ssat r2,#12,r2;'
        'add r3,sp,#320;strh r2,[r3,r8,lsl #1];'
        'adds r9,#8;adds r8,#1;cmp r8,#32;blo hsl_k;'
        # Write 6 composed tables for this bank to hardware via MIPU_WRITE_HSL.
        'movs r8,#0;'
        'hsl_wr:ldr r1,[sp,#520];add r1,r1,r8,lsl #1;lsls r2,r8,#6;add r2,sp,r2;'
        f'mov r0,r4;{n(MIPU_WRITE_HSL)}'
        'adds r8,#1;cmp r8,#6;blo hsl_wr;'
        'hsl_bnext:ldr r0,[sp,#520];adds r0,#1;str r0,[sp,#520];cmp r0,#2;blo hsl_bank;b ov_mark;'
        # No HS01 block: restore stock HSL if mipu_gen changed and stock HSL was snapped (LV only).
        'hsl_no:ldr r0,[sp,#528];cmp r0,#0;bne ov_mark;'
        f'{cur("r0")}ldr r1,[r0,#{SNAP_APPLIED}];ldr r2,[r0,#{SNAP_GEN}];cmp r1,r2;beq ov_mark;'
        f'ldr r1,[r0,#{SNAP_FLAGS}];tst r1,#4;beq ov_mark;'
        f'{c("r1", SNAP_HSL_PTRS)}add r7,r0,r1;movs r8,#0;'
        'hsl_rs:ldr r2,[r7,r8,lsl #2];cmp r2,#0;beq hsl_rsn;'
        f'mov r0,r4;mov r1,r8;{n(MIPU_WRITE_HSL)}'
        'hsl_rsn:adds r8,#1;cmp r8,#12;blo hsl_rs;'

        # Mark mipu_gen applied once stock TONE is known (LV only; never mutate LV snap on still capture).
        'ov_mark:ldr r0,[sp,#528];cmp r0,#0;bne ov_done;'
        f'{cur("r0")}ldr r1,[r0,#{SNAP_APPLIED}];ldr r2,[r0,#{SNAP_GEN}];cmp r1,r2;beq ov_mk2;'
        f'{c("r1", SNAP_DIAG + 28)}ldr r2,[r0,r1];adds r2,#1;str r2,[r0,r1];'
        f'ov_mk2:ldr r1,[r0,#{SNAP_FLAGS}];tst r1,#1;beq ov_done;'
        f'ldr r1,[r0,#{SNAP_GEN}];str r1,[r0,#{SNAP_APPLIED}];dmb sy;'
        'ov_done:add sp,#544;pop {r4-r11,pc};'
    )


def build_core(address, get, state_offset, bitmap_addr, palette_addr, banks_addr, mipu_buf,
               cache_addr, hdr_buf, off_str, empty_str, font_addr, hud_state, ensure, plut_get, is_card, stock_snap,
               hud_pixels=0, hud_desc=0, picker_desc=0, popup_state=0, ram_offset=None, portrait_offset=None,
               par_for=0, pipe_stage=0, popup_check=0):
    """Assemble the Photo LUT hook + loader + NV16/NV12 kernels + cache/HUD as one block.

    Entry table:
      +0:  photo_lut_hook(args, ctx, site)
      +4:  plut_release_pool(state)
      +8:  plut_ensure_loaded(state, slot)
      +12: plut_scan_slots(force)
      +16: plut_apply_preview(state, slot, flags)  (flags bit 0: UI caller, no I/O / waits)
      +20: plut_slot_name(slot)
      +24: plut_next_slot(cur_slot, delta)
      +28: plut_draw_hud(slot)    (<0 erases)
      +32: plut_hud_tick()        (OpenVG draw callback at 0x103BC4D0)
      +36: plut_open_slot(slot)
      +40: plut_draw_picker(slot) (<0 erases)
      +44: plut_picker_on()       (1 while the i-menu picker is shown or pending)
      +48: plut_popup_tick()      (erase the capture dialog once the shot's LUT work is over)
      +52: plut_draw_popup(mode)  (the shared effects dialog; parallel.par_busy calls it)
      +56: plut_check_header(header)
    """
    entries = ('photo_lut_hook', 'plut_release_pool', 'plut_ensure_loaded', 'plut_scan_slots',
               'plut_apply_preview', 'plut_slot_name', 'plut_next_slot', 'plut_draw_hud', 'plut_hud_tick',
               'plut_open_slot', 'plut_draw_picker', 'plut_picker_on', 'plut_popup_tick', 'plut_draw_popup',
               'plut_check_header')
    if ram_offset is None:
        table, guards = ''.join(f'b.w {e};' for e in entries), ''
    else:
        # Flash builds: the buffers are in the menu block, so nothing runs before it exists.
        # Without it each entry returns its "nothing" value (the slot name: "OFF"; the file:
        # -1); the IMU tick creates the block itself after BOOT_LOAD_AFTER_MS as before.
        nothing = dict(plut_slot_name=f'{c("r0", off_str)}', plut_open_slot='mvn r0,#0;')
        table = ''.join(f'b.w g_{e};' for e in entries)
        guards = ''
        for e in entries:
            early = ''
            if e == 'plut_hud_tick':
                early = (f'{c("r0", MS_CLOCK)}ldr r0,[r0];{c("r1", BOOT_LOAD_AFTER_MS)}cmp r0,r1;blo g_{e}_no;'
                         f'{c("r0", VG_UI_PHASE)}ldrb r0,[r0];cmp r0,#1;beq g_{e}_ph;cmp r0,#2;bne g_{e}_no;'
                         f'g_{e}_ph:{n(ensure)}')
            guards += (f'g_{e}:push {{r0-r5,r12,lr}};{n(get)}cmp r0,#0;bne g_{e}_go;{early}'
                       f'g_{e}_no:{n(get)}cmp r0,#0;bne g_{e}_go;pop {{r0-r5,r12,lr}};'
                       f'{nothing.get(e, "movs r0,#0;")}bx lr;'
                       f'g_{e}_go:pop {{r0-r5,r12,lr}};b.w {e};')
    src = (
        table + guards
        + _hook_asm(get, state_offset, mipu_buf)
        + _pool_and_load_asm(mipu_buf)
        + _slot_cache_and_hud_asm(
            mipu_buf, cache_addr, hdr_buf, off_str, empty_str,
            font_addr, hud_state, ensure, plut_get, is_card, stock_snap,
            hud_pixels=hud_pixels, hud_desc=hud_desc, picker_desc=picker_desc,
        )
        + _split_asm(par_for, pipe_stage=pipe_stage)
        + _blend_asm()
        + kernels_asm()
        + _popup_asm(bitmap_addr, palette_addr, banks_addr, popup_state, get=get, portrait_offset=portrait_offset,
                     check=popup_check)
        + _check_pages_asm()
    )
    if ram_offset is not None:
        src = ramify(src, ram_offset)
    return assemble(src, address, CORE_BYTES)


def gate_call(hook):
    """Gate fragment matching film_grain.gate_call: r4 = ctx, r5 = lr, [sp] = args."""
    return f'ldr r0,[sp];mov r1,r4;mov r2,r5;{n(hook)}'


def add(plan, downstream=False):
    """Install Photo LUT hook (and pool teardown safety hook).

    When film-grain or date-stamp is also in the build (`downstream=True`), they
    own the 0x10096EE6 gate and call this hook FIRST so LUT runs before grain
    and date stamp. Otherwise this module installs the 0x10096EE6 gate itself.
    """
    for site in date_stamp.CALL_SITES:
        if plan.image.read(site, 4) != date_stamp._thumb_bl(site, date_stamp.ENCODE_GATEWAY):
            raise ValueError(f'Unexpected stock encode call at {site:#x}')
    if plan.image.read(POOL_IS_EMPTY, len(POOL_IS_EMPTY_EXPECTED)) != POOL_IS_EMPTY_EXPECTED:
        raise ValueError(f'Unexpected stock pool is-empty entry at {POOL_IS_EMPTY:#x}')
    if plan.image.read(POOL_TEARDOWN, len(POOL_TEARDOWN_EXPECTED)) != POOL_TEARDOWN_EXPECTED:
        raise ValueError(f'Unexpected stock pool teardown entry at {POOL_TEARDOWN:#x}')
    if plan.image.read(MIPU_APPLY, len(MIPU_APPLY_EXPECTED)) != MIPU_APPLY_EXPECTED:
        raise ValueError(f'Unexpected stock MIPU apply entry at {MIPU_APPLY:#x}')

    control = plan.features['photo_lut_control']
    get = int(plan.features['menu_framework']['functions']['get'], 16)
    ensure = int(plan.features['menu_framework']['functions']['ensure'], 16) & ~1
    plut_get = int(control['functions']['plut_get'], 16) & ~1
    is_card = bool(getattr(plan, 'card', False))

    sprite, palette = popup_art.sprite_and_palette(plan.image)
    bitmap_addr = plan.alloc(sprite)
    palette_addr = plan.alloc(palette)
    check = popup_art.check_table(sprite, palette)
    popup_check = plan.alloc(check) if check else 0
    ram_offset = control.get('ram_offset')
    if ram_offset is not None:
        # Flash builds: markers for the RAM area in the menu block (ramify, ram_layout).
        ram, _ = ram_layout()
        banks_addr, popup_state = RAM_MARK + ram['banks'], RAM_MARK + ram['popup_state']
        mipu_buf, cache_addr = RAM_MARK + ram['mipu_buf'], RAM_MARK + ram['cache']
        hdr_buf = RAM_MARK + ram['hdr_buf']          # 64-byte aligned: FS_READ uses DMA
    else:
        banks_addr = plan.alloc(bytes(8))
        popup_state = plan.alloc(bytes(POPUP_STATE_BYTES))
        mipu_buf = plan.alloc(bytes(MIPU_EXT_TOTAL_BYTES))
        cache_addr = plan.alloc(bytes(CACHE_BYTES))
        hdr_raw = plan.alloc(bytes(YF4_HEADER_BYTES + 64))
        hdr_buf = (hdr_raw + 63) & ~63  # 64-byte aligned: FS_READ uses DMA
    off_str = plan.alloc(b'OFF\0')
    empty_str = plan.alloc(b'(Empty)\0')
    font_addr = plan.alloc(hud_art.build_font_bitmap(plan.image))
    from ..card.ready_banner import descriptor as vg_descriptor
    if ram_offset is not None:
        hud_state, stock_snap = RAM_MARK + ram['hud_state'], RAM_MARK + ram['stock_snap']
        hud_pixels = RAM_MARK + ram['hud_pixels']      # aligned to 256 at run time (ramify)
    else:
        hud_state = plan.alloc(bytes(HUD_STATE_BYTES))
        stock_snap = plan.alloc(bytes(SNAP_INSTANCES * STOCK_SNAP_BYTES))
        # 256-byte aligned shared RGBA8888 sprite buffer (576x64 bottom picker / 384x32 top HUD).
        plan.alloc(bytes((-plan.address) % hud_art.HUD_PIXEL_ALIGN))
        hud_pixels = plan.alloc(bytes(hud_art.PICKER_PIXEL_BYTES))
    hud_desc = plan.alloc(vg_descriptor(hud_pixels, hud_art.HUD_W, hud_art.HUD_H, hud_art.HUD_X, hud_art.HUD_Y))
    picker_desc = plan.alloc(vg_descriptor(hud_pixels, hud_art.PICKER_W, hud_art.PICKER_H, hud_art.PICKER_X, hud_art.PICKER_Y))

    portrait_ctrl = plan.features.get('portrait_ui_control')
    portrait_offset = portrait_ctrl['state_offset'] if portrait_ctrl else None
    # Both may allocate on their first call: before core_addr is taken.
    par_for, pipe_stage = parallel.ensure(plan), pipeline.ensure(plan)
    core_addr = plan.address
    core_code = build_core(
        core_addr, get, control['state_offset'], bitmap_addr, palette_addr, banks_addr, mipu_buf,
        cache_addr, hdr_buf, off_str, empty_str, font_addr, hud_state, ensure, plut_get, is_card, stock_snap,
        hud_pixels=hud_pixels, hud_desc=hud_desc, picker_desc=picker_desc, popup_state=popup_state,
        ram_offset=ram_offset, portrait_offset=portrait_offset,
        par_for=par_for, pipe_stage=pipe_stage,
        popup_check=popup_check,
    )
    plan.alloc(core_code)
    # The other effects reach the dialog through parallel.par_busy's cell.
    parallel.set_popup(plan, core_addr + ENTRY_POPUP)
    hook_addr = core_addr + ENTRY_HOOK
    release_addr = core_addr + ENTRY_RELEASE
    scan_addr = core_addr + ENTRY_SCAN
    preview_addr = core_addr + ENTRY_PREVIEW
    name_addr = core_addr + ENTRY_NAME
    next_addr = core_addr + ENTRY_NEXT
    hud_addr = core_addr + ENTRY_HUD
    tick_addr = core_addr + ENTRY_TICK
    picker_addr = core_addr + ENTRY_PICKER
    if 'core_cell' in control:
        import struct
        plan.put(int(control['core_cell'], 16), struct.pack('<I', core_addr))

    # Install 60fps MIPU Live View / Video preview hook at 0x100C93B6 (Still Capture untouched).
    mipu_addr = plan.address
    mipu_src = _mipu_hook_asm(get, control['state_offset'], mipu_buf, stock_snap, popup_tick=core_addr + ENTRY_POPUP_TICK)
    if ram_offset is not None:
        mipu_src = ramify(mipu_src, ram_offset)
    mipu_code = assemble(mipu_src, mipu_addr, MIPU_HOOK_BYTES)
    plan.alloc(mipu_code)
    plan.edit(MIPU_APPLY, jump(MIPU_APPLY, mipu_addr, len(MIPU_APPLY_EXPECTED)),
              'Photo LUT: 60fps MIPU hardware Live View preview', MIPU_APPLY_EXPECTED)
    # Register flicker-free OpenVG HUD draw callback for ready_banner's 0x103BC4D0 hook.
    plan.overlay_draw_extras = list(getattr(plan, 'overlay_draw_extras', ())) + [tick_addr]

    from ..card import core_api
    core_owned = core_api.owns_gates(plan)
    if core_owned:
        # Core owns 0x100CC6F6 / 0x100CC710 and the 0x10096EE6 gate: release as a Core pool listener.
        td_addr = plan.address
        plan.alloc(assemble(_pool_listener_asm(get, control['state_offset'], release_addr), td_addr,
                            TEARDOWN_GATE_BYTES))
        core_api.add_pool_listener(plan, td_addr)
    else:
        # Install automatic release gate at 0x100CC6F6 (is_pool_empty) and 0x100CC710 (teardown).
        emp_addr = plan.address
        emp_code = assemble(_is_empty_gate_asm(get, control['state_offset'], release_addr), emp_addr,
                            TEARDOWN_GATE_BYTES)
        plan.alloc(emp_code)
        plan.edit(POOL_IS_EMPTY, jump(POOL_IS_EMPTY, emp_addr, len(POOL_IS_EMPTY_EXPECTED)),
                  'Photo LUT: release 64 MiB pool lease when stock checks pool emptiness', POOL_IS_EMPTY_EXPECTED)

        td_addr = plan.address
        td_code = assemble(_teardown_gate_asm(get, control['state_offset'], release_addr), td_addr,
                           TEARDOWN_GATE_BYTES)
        plan.alloc(td_code)
        plan.edit(POOL_TEARDOWN, jump(POOL_TEARDOWN, td_addr, len(POOL_TEARDOWN_EXPECTED)),
                  'Photo LUT: release 64 MiB pool lease before mode-switch teardown', POOL_TEARDOWN_EXPECTED)

    info = dict(
        hook=hex(hook_addr | 1),
        release=hex(release_addr | 1),
        scan=hex(scan_addr | 1),
        preview=hex(preview_addr | 1),
        slot_name=hex(name_addr | 1),
        next_slot=hex(next_addr | 1),
        draw_hud=hex(hud_addr | 1),
        draw_picker=hex(picker_addr | 1),
        hud_tick=hex(tick_addr | 1),
        popup_tick=hex((core_addr + ENTRY_POPUP_TICK) | 1),
        popup=hex((core_addr + ENTRY_POPUP) | 1),
        popup_state=hex(popup_state),
        table_shifts=list(TABLE_SHIFTS),
        core_bytes=len(core_code),
        teardown_site=hex(POOL_TEARDOWN),
        teardown_gate=hex(td_addr | 1) + (' (Core pool listener)' if core_owned else ''),
        mipu_site=hex(MIPU_APPLY),
        mipu_gate=hex(mipu_addr | 1),
        mipu_buf=hex(mipu_buf),
        cache_addr=hex(cache_addr),
        hud_state=hex(hud_state),
        hud_pixels=hex(hud_pixels),
        hud_desc=hex(hud_desc),
        slots=LUT_SLOTS,
        state_offset=control['state_offset'],
        call_sites=[hex(site) for site in date_stamp.CALL_SITES],
        pool_candidates=[hex(i) for i in POOL_CANDIDATES],
        yf4_file_bytes=YF4_FILE_BYTES, nu20_file_bytes=lut20.FILE_BYTES,
        camera_verified=False,
    )
    plan.jpeg_encode_hooks = list(getattr(plan, 'jpeg_encode_hooks', ())) + [encode_timing.wrap(plan, hook_addr, 'photo LUT')]
    if core_owned:
        info['gate'] = 'Core pre-JPEG bus (priority 30)'
    elif not downstream:
        gate_addr = plan.address
        gate_code = assemble(_gate_asm(pipeline.gate_hooks(plan, plan.jpeg_encode_hooks)), gate_addr, GATE_BYTES)
        plan.alloc(gate_code)
        address, expected, _ = date_stamp.GATE
        plan.edit(address, jump(address, gate_addr, len(expected)),
                  'Photo LUT gate at the stock JPEG encode gateway', expected)
        info.update(gate=hex(address), gate_entry=hex(gate_addr | 1),
                    resume=hex(date_stamp.RESUME | 1))
    if is_card:
        # Card builds: at load, restore the extension settings and read ONLY the selected slot's
        # 512-byte header (fast, 0 SD I/O when OFF). Never call PROP_SET/RTOS_SLEEP during on_load;
        # instead schedule a one-shot deferred boot nudge on plan.imu_extras once live view settles.
        open_addr = core_addr + ENTRY_OPEN
        boot = plan.alloc(bytes(BOOT_BYTES))
        dev_path = plan.alloc(DEV_PATH) if DEV_PROBE else 0
        plan.put(boot, assemble(_boot_preview_asm(ensure, plut_get, open_addr, hdr_buf, mipu_buf, stock_snap,
                                             scan_fn=core_addr + ENTRY_SCAN, dev_path=dev_path), boot, BOOT_BYTES))
        plan.on_load(boot)
        nudge_done = plan.alloc(bytes(4))
        nudge_addr = plan.alloc(bytes(BOOT_NUDGE_BYTES))
        plan.put(nudge_addr, assemble(_boot_nudge_tick_asm(mipu_buf, stock_snap, nudge_done),
                                      nudge_addr, BOOT_NUDGE_BYTES))
        plan.imu_extras = list(getattr(plan, 'imu_extras', ())) + [nudge_addr]
        info.update(boot_preview=hex(boot | 1), boot_nudge=hex(nudge_addr | 1),
                    boot_buffer=hex(hdr_buf), slot_cache=hex(cache_addr),
                    stock_snap=hex(stock_snap), mipu_buf=hex(mipu_buf))
    else:
        # Flash builds: run plut_hud_tick from the IMU task (applies boot preview once after 3 s
        # and auto-clears the live-view HUD after 2 s).
        plan.imu_extras = list(getattr(plan, 'imu_extras', ())) + [tick_addr]
        info.update(boot_preview=hex(tick_addr | 1) + ' (IMU task, 3 s after boot)', boot_buffer=hex(hdr_buf))
    plan.features['photo_lut'] = info
