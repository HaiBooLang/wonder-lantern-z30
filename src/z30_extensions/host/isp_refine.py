# SPDX-License-Identifier: LicenseRef-Wonder-Lantern-Community
# Copyright (c) 2026 Wonder Lantern Z30 contributors
"""Optional, host-only HS01 refinement after RGB65 quantization. No image or preset profiles."""
import numpy as np
from . import photo_lut as hl


def delta_e2000(lab1, lab2):
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cm = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180, dhp - 360, np.where(dhp < -180, dhp + 360, dhp))
    dhp = np.where(C1p * C2p == 0, 0, dhp)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp / 2))
    Lpm, Cpm = (L1 + L2) / 2, (C1p + C2p) / 2
    hsum = h1p + h2p
    hpm = np.where(C1p * C2p == 0, hsum, np.where(np.abs(h1p - h2p) <= 180, hsum / 2,
                   np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2)))
    T = (1 - 0.17 * np.cos(np.radians(hpm - 30)) + 0.24 * np.cos(np.radians(2 * hpm))
         + 0.32 * np.cos(np.radians(3 * hpm + 6)) - 0.20 * np.cos(np.radians(4 * hpm - 63)))
    Sl = 1 + 0.015 * (Lpm - 50) ** 2 / np.sqrt(20 + (Lpm - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cpm, 1 + 0.015 * Cpm * T
    Rt = (-2 * np.sqrt(Cpm ** 7 / (Cpm ** 7 + 25 ** 7))
          * np.sin(np.radians(60 * np.exp(-((hpm - 275) / 25) ** 2))))
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


def _samples(seed, n):
    # Invert stock B16 and A6 to sample the entire display gamut, including
    # saturated colours absent from the original pre-ISP training lattice.
    rng = np.random.default_rng(seed)
    x = rng.random((n, 3))
    x[:n//4] = 0.18*x[:n//4] + 0.82*rng.random((n//4, 1))
    x[-n//8:] = np.linspace(.001, .999, n//8)[:, None]
    knots = np.linspace(0., 1., 33)
    y = x @ np.array([.299, .587, .114])
    end = np.argmax(np.array(hl.Z30_STD_B16_33) >= 1.) + 1
    raw = np.interp(y, hl.Z30_STD_B16_33[:end], knots[:end]) * hl.Z30_STD_Y_SCALE_IN
    gain = np.interp(raw, knots, hl.Z30_STD_A6_33)
    pre = np.clip(raw[:, None] + (x-y[:, None])/gain[:, None], 0., 1.) ** 2.2
    return x, pre


def _context(grid, mp, rg, seed, n):
    x, pre = _samples(seed, n)
    coeff = hl._mipu_params(mp)
    curves = np.array([rg['rgb_'+c] for c in 'rgb']) / 4095.
    y, u, v = hl._b16_stage12_ycc(pre, curves, coeff[:6], hl.Z30_STD_Y_SCALE_OUT)
    angle = (np.arctan2(v, u) % (2*np.pi)) * (16/np.pi)
    i = angle.astype(int)
    frac = angle - i
    phi = np.zeros((n, 32))
    phi[np.arange(n), i % 32] = 1-frac
    phi[np.arange(n), (i+1) % 32] = frac
    gains = coeff[-5:]
    ref = hl._srgb_to_lab(hl.trilinear_cube_numpy(grid, x))
    w = hl.photo_weight(x)
    # Keep the full RGB volume represented even when mid-tones are weighted highly.
    w = .45 + .55*w/w.mean()

    def lab(local):
        a, b, e, f = local.T
        yy = y + hl.HSL_EF_GAIN * (e*u + f*v)
        scale = np.interp(yy, [.125, .25, .5, .75, .875], gains)
        cb, cr = (a*u + b*v)*scale, (a*v - b*u)*scale
        return hl._srgb_to_lab(np.column_stack((yy+1.402*cr, yy-.344136*cb-.714136*cr, yy+1.772*cb)))
    return phi, lab, ref, w


def refine(grid65_u16, tables):
    """Robust joint sector fit. Keep original quantized parameters unless validation improves."""
    mp, hs, rg = tables
    grid = grid65_u16.astype(float)/65535.
    order = np.array(hl.HSL_HUE_TO_HW)
    orig = np.array(hs['sectors'], dtype=float)[order]/256.
    mono = bool(mp['flags'] & hl.MIPU_FLAG_BW)
    phi, lab, ref, weight = _context(grid, mp, rg, 1429, 6144)
    cv_phi, cv_lab, cv_ref, cw = _context(grid, mp, rg, 7559, 3072)

    def score(q):
        d = delta_e2000(cv_ref, cv_lab(cv_phi @ q))
        return np.average(d, weights=cw), np.percentile(d, 95), np.mean(d[-len(d)//8:])

    # Chroma and hue residuals have different scales. Differentiate just
    # four interpolated parameters and distribute through the linear hue basis.
    l, a, b = ref.T
    c = np.hypot(a, b)
    ca = np.divide(a, c, out=np.ones_like(c), where=c > 1e-6)
    sa = np.divide(b, c, out=np.zeros_like(c), where=c > 1e-6)
    sl = 1 + .015*(l-50)**2/np.sqrt(20+(l-50)**2)

    def residual(local):
        dl, da, db = (lab(local)-ref).T
        return np.column_stack((dl/sl, (ca*da+sa*db)/(1+.045*c), (ca*db-sa*da)/(1+.015*c)))

    d = np.eye(32)-np.roll(np.eye(32), 1, axis=0)
    smooth = np.kron(d.T@d, np.eye(4))*150.
    anchor = 35.*np.eye(128)
    incumbent = orig
    baseline, p95, gray = score(orig)
    best = baseline
    q = orig.copy()
    for _ in range(5):
        values = phi @ q
        err = residual(values)
        jac = np.stack([(residual(values + e/1024.) - err)*1024. for e in np.eye(4)], axis=2)
        scale = np.sqrt(weight / np.hypot(np.linalg.norm(err, axis=1), 1.25))
        jac = ((jac*scale[:, None, None])[:, :, None, :]*phi[:, None, :, None]).reshape(-1, 128)
        rhs = jac.T @ (err*scale[:, None]).ravel() + smooth @ q.ravel() + anchor @ (q-orig).ravel()
        step = np.linalg.solve(jac.T @ jac + smooth + anchor, -rhs).reshape(32, 4)
        q = np.clip(q + .8*step, [.25, -1, -.75, -.75], [2, 1, .75, .75])
        if mono:
            q[:, :2] = orig[:, :2]
        proposal = np.rint(q*256.)/256.
        mean, tail, neutral = score(proposal)
        if (mean < best and mean < baseline*.99 and tail <= p95*1.02
                and neutral <= gray+.05 and np.all(np.isfinite(proposal))):
            best, incumbent = mean, proposal
    if incumbent is orig:
        return tables
    sectors = np.empty((32, 4), dtype=int)
    sectors[order] = np.rint(incumbent*256.).astype(int)
    return mp, dict(flags=hl.HSL_FLAG_VALID, sectors=[tuple(row) for row in sectors.tolist()]), rg


def refine_curves(grid65_u16, tables):
    """Optional second step. Fit smooth corrections in RG01 after HS01 quantization.
    Keep black, white, MP01, HS01 and the original monochrome treatment unchanged.
    """
    mp, hs, rg = tables
    if mp['flags'] & hl.MIPU_FLAG_BW:
        return tables
    grid = grid65_u16.astype(float) / 65535.
    orig = np.array([rg['rgb_' + ch] for ch in 'rgb'], dtype=float) / 4095.
    p = hl._mipu_params(mp)
    sec = np.asarray(hs['sectors']) if hs['flags'] else None
    line = np.linspace(0., 1., 65)

    def simulate(pre, curves, w=1.):
        sectors = None if sec is None else w * sec + (1-w) * np.array([256, 0, 0, 0])
        return hl._b16_forward_rgb65_hsl(pre, w * curves + (1-w) * line, w * p[:6],
                                         w * p[-5:] + (1-w), sectors, y_scale=hl.Z30_STD_Y_SCALE_OUT)

    # The three curve inputs only depend on the fixed colour matrix.
    x, pre = _samples(17749, 6144)
    a, b, d, e, f, g = p[:6]
    matrix = np.array([[1-a-b, a, b], [d, 1-d-e, e], [f, g, 1-f-g]])
    t = np.clip(pre @ matrix.T, 0., 1.) ** (1/2.2)
    knots = np.arange(1, 16)
    basis = np.maximum(1 - np.abs(16*t[..., None] - knots), 0.)
    output = np.maximum(1 - np.abs(16*line[:, None] - knots), 0.)
    ref = hl._srgb_to_lab(hl.trilinear_cube_numpy(grid, x))
    l, a, b = ref.T
    chroma = np.hypot(a, b)
    ca = np.divide(a, chroma, out=np.ones_like(a), where=chroma > 1e-6)
    sa = np.divide(b, chroma, out=np.zeros_like(b), where=chroma > 1e-6)
    sl = 1 + .015*(l-50)**2/np.sqrt(20+(l-50)**2)

    def residual(curves):
        dl, da, db = (hl._srgb_to_lab(simulate(pre, curves)) - ref).T
        return np.column_stack((dl/sl, (ca*da+sa*db)/(1+.045*chroma), (ca*db-sa*da)/(1+.015*chroma)))

    cv, cp = _samples(40289, 3072)
    target = hl.trilinear_cube_numpy(grid, cv)

    def score(curves):
        def error(w):
            est = simulate(cp, curves, w)
            return delta_e2000(hl._srgb_to_lab(w*target+(1-w)*cv), hl._srgb_to_lab(est))
        full = error(1.)
        return np.array([full.mean(), np.percentile(full, 95), full[-len(full)//8:].mean(),
                         *(error(w).mean() for w in (.75, .5, .25))])

    prior = score(orig)
    best, selected = prior[0], None
    weights = np.zeros((3, 15))
    second = np.diff(np.eye(17), 2, axis=0)[:, 1:-1]
    penalty = np.kron(np.eye(3), 2e5 * (second.T @ second) + 5e4 * np.eye(15))
    curves = orig
    for _ in range(3):
        resid = residual(curves)
        # Each sample touches two neighbouring knots per channel. Differentiate
        # the downstream transform only three times, then distribute using the basis.
        grad = np.stack([(residual(curves + channel[:, None]/4095.) - resid) * 4095.
                         for channel in np.eye(3)], axis=2)
        scale = 1 / np.sqrt(np.hypot(np.linalg.norm(resid, axis=1), 1.25))
        j = (grad[..., None] * basis[:, None, :, :] * scale[:, None, None, None]).reshape(-1, 45)
        rhs = j.T @ (resid * scale[:, None]).ravel() + penalty @ weights.ravel()
        step = np.linalg.solve(j.T @ j + penalty, -rhs).reshape(3, 15)
        weights = np.clip(weights + .75 * step, -.012, .012)
        curves = np.maximum.accumulate(np.clip(orig + weights @ output.T, orig[:, :1], orig[:, -1:]), axis=1)
        quant = np.rint(curves * 4095.)
        if not np.isfinite(quant).all():
            return tables
        test = score(quant / 4095.)
        if (test[0] < min(best, prior[0]*.99) and test[1] <= prior[1]*1.01
                and test[2] <= prior[2]+.02 and np.all(test[3:] <= prior[3:]+.01)):
            best, selected = test[0], quant.astype(int)
    if selected is None:
        return tables
    adjusted = dict(rg)
    for ch, values in zip('rgb', selected):
        adjusted['rgb_' + ch] = values.tolist()
    return mp, hs, adjusted


def build(text, path, title=None, source='<cube>', curves=False):
    from pathlib import Path
    size, rows = hl.parse_cube_text(text)
    grid = hl.resample_to_65_u16(size, rows)
    initial = hl.compile_grid65_to_rgb65_isp(grid)
    sectors = refine(grid, initial)
    result = refine_curves(grid, sectors) if curves else sectors
    info = hl.build_rgb65_isp_yf4_from_tables(*result, out_path=path, title=title or Path(source).stem, source=source)
    info.update(source_size=size, hs01_refined=sectors is not initial, rgb65_refined=result is not sectors)
    return info
