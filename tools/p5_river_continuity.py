#!/usr/bin/env python3
"""p5-fix regression check: river connection on real generated blocks (.vr2b dumps).

usage: river_continuity.py <dump-dir | file.vr2b ...> [--json OUT] [--samples N] [--lips N]
                           [--focus "name:x:z:r;..."] [--chains DIR]

--chains DIR: DIR/<name>.chains.tsv per dump, from `vr2_tool chains --seed S --rect x0,z0,x1,z1`
(the model's river centre lines; the p5-fix fixes do not move them, so one export serves the
before and after dumps). Enables DRY_PATH.

--focus counts, per dump named `name`, only columns within r (Chebyshev) of (x, z): the spot's
diagnosed target. Without it the whole dump is counted.
Needs polish3/check_gates.py (vr2b reader): found next to this file's ../.., or via $POLISH3.

Columns are read with polish3/check_gates.py (`load_vr2b`, `scan_tile`): a column is *wet* if its
surface block (topmost water/ice above the top solid block, snow/plants/leaves/logs skipped) is
water or ice; `wy` is that block's Y; a dry column's `top` is its top solid block.

  a) DRY_PATH (with --chains): walk every river chain's centre line (vertices in their own L1
     tile only, so a halo copy of the same river is not walked twice) in 1 m steps; a column on
     the line that is dry while the same chain has wet columns both before and after it (inside
     the dump and the focus window) is a dry river cell between wet ones along a river path.
     Counted once per column.
  a') DRY_GAP: a dry column D that breaks a river path and is not higher than the water: along one
     of the 4 axis / 4 diagonal directions, the nearest wet column on each side (a, b) is at most
     GAP (24) steps away, every column of the run between them is dry, the highest top on the run
     is <= max(wy_a, wy_b), and a and b are in DIFFERENT 4-connected water components of the dump
     (water that is connected elsewhere is not broken: a bank, bar or island beside connected water
     is not a gap). Such a column is a dry stretch of river bed or a dam at the water's level
     between two pieces of water that should be one (Ethan: "dry riverbed", "dry spot in a river",
     "dry gaps", "blocks damming a river"). Ground higher than both surfaces is a real divide.
  b) LIP_DAM: a dry column that blocks the higher water (a dam): on such a run (same run and
     component test) its top is >= the higher surface max(wy_a, wy_b) and the highest top on the
     run is <= max(wy_a, wy_b) + 2 (a low dam, not a ridge or a cliff between two levels), within
     LIPS (12) blocks (Chebyshev) of a waterfall drop. A drop is a wet column next to a wet column whose surface is >= 4 blocks
     lower, or a falling-water (level 8) surface. N = 12: the integrate caprock rule removed water
     up to 8 m upstream of the brink along the fall's axis, the curved brink adds up to 2.4 m,
     plus 1 block of diagonal slack -> 12 covers every column that rule could reach.
  c) EDGE_WALL: a river ending at a vertical wall on a chunk edge: a wet column W whose
     4-neighbour across a chunk border (x or z multiple of 16) is dry with top >= wy + 3, the next
     column beyond it is dry with top >= wy + 3 too (a wall, not a 1-block bank), and on W's side
     the water runs >= 3 columns straight toward the border (the river flows into the edge).

Counts are per dump. Exit 0 always (report tool); the counts are the result.
"""
import sys, os, glob, json, math

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.environ.get('POLISH3', ''), os.path.join(HERE, '..', '..'),
           ):
    if _p and os.path.exists(os.path.join(_p, 'check_gates.py')):
        sys.path.insert(0, os.path.abspath(_p))
        break
import check_gates as cg  # noqa: E402

GAP = 24
LIPS = 12
DIRS = [(1, 0), (0, 1), (1, 1), (1, -1)]


def chain_paths(tsv):
    """{(tile_x, tile_z, chain): [(x, z), ...]} from a `vr2_tool chains` export, owner tile only."""
    paths = {}
    size = 512.0
    for ln in open(tsv):
        f = ln.rstrip('\n').split('\t')
        if f[0] == 'tile_x':
            continue
        tx, tz, ci, k = int(f[0]), int(f[1]), int(f[2]), int(f[3])
        x, z = float(f[4]), float(f[5])
        if not (tx * size <= x < (tx + 1) * size and tz * size <= z < (tz + 1) * size):
            continue
        paths.setdefault((tx, tz, ci), []).append((k, x, z))
    return {key: [(x, z) for _, x, z in sorted(v)] for key, v in paths.items()}


def dry_path(paths, wy, dry, inside):
    hits, samples = set(), []
    for pts in paths.values():
        seq = []
        for (xa, za), (xb, zb) in zip(pts, pts[1:]):
            n = max(1, int(((xb - xa) ** 2 + (zb - za) ** 2) ** 0.5))
            for i in range(n):
                t = i / n
                c = (math.floor(xa + t * (xb - xa)), math.floor(za + t * (zb - za)))
                if not seq or seq[-1] != c:
                    seq.append(c)
        seq = [c for c in seq if (c in wy or c in dry) and inside(*c)]
        wet_idx = [i for i, c in enumerate(seq) if c in wy]
        if len(wet_idx) < 2:
            continue
        for c in seq[wet_idx[0]:wet_idx[-1] + 1]:
            if c in dry and c not in hits:
                hits.add(c)
                samples.append(c)
    return hits, samples


def analyze(path, nsamples=6, lips_n=LIPS, focus=None, chains=None):
    g = cg.load_vr2b(path)
    wat, dry = cg.scan_tile(g)
    x0, z0, w, d = g['x0'], g['z0'], g['w'], g['d']
    wy = {k: v[0] for k, v in wat.items()}
    falling = {k for k, v in wat.items() if v[2] == 'water' and v[1] == 8}

    def top(k):
        v = dry.get(k)
        if v is None:
            return None
        return v[0] if isinstance(v, (tuple, list)) else v

    def nearest_wet(x, z, dx, dz):
        run = []
        for s in range(1, GAP + 1):
            k = (x + dx * s, z + dz * s)
            if k in wy:
                return k, run
            if top(k) is None:
                return None, run
            run.append(k)
        return None, run

    # 4-connected water components (union-find over wet columns).
    parent = {k: k for k in wy}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    for (x, z) in wy:
        for n in ((x + 1, z), (x, z + 1)):
            if n in wy:
                ra, rb = find((x, z)), find(n)
                if ra != rb:
                    parent[ra] = rb
    drops = set()
    for (x, z), y in wy.items():
        if (x, z) in falling:
            drops.add((x, z))
            continue
        for ddx, ddz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (x + ddx, z + ddz)
            if n in wy and wy[n] <= y - 4:
                drops.add((x, z))
                break
    def inside(x, z):
        return focus is None or (abs(x - focus[0]) <= focus[2] and abs(z - focus[1]) <= focus[2])
    gaps, dams, samples_a, samples_b = set(), set(), [], []
    for (x, z) in dry:
        if not inside(x, z):
            continue
        t0 = top((x, z))
        if t0 is None:
            continue
        for dx, dz in DIRS:
            a, ra = nearest_wet(x, z, dx, dz)
            if a is None:
                continue
            b, rb = nearest_wet(x, z, -dx, -dz)
            if b is None:
                continue
            if len(ra) + len(rb) + 1 > GAP or find(a) == find(b):
                continue
            hi = max([t0] + [top(k) for k in ra + rb])
            wmax = max(wy[a], wy[b])
            if hi <= wmax:
                if (x, z) not in gaps and len(samples_a) < nsamples:
                    samples_a.append((x, z, t0, wy[a], wy[b]))
                gaps.add((x, z))
            if hi <= wmax + 2 and t0 >= wmax:
                near = any(abs(px - x) <= lips_n and abs(pz - z) <= lips_n for (px, pz) in drops)
                if near:
                    if (x, z) not in dams and len(samples_b) < nsamples:
                        samples_b.append((x, z, t0, wy[a], wy[b]))
                    dams.add((x, z))
    dp, dp_samples = (set(), [])
    if chains:
        dp, dp_samples = dry_path(chain_paths(chains), wy, dry, inside)
    walls, samples_c = 0, []
    for (x, z), y in wy.items():
        if not inside(x, z):
            continue
        for ddx, ddz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n1 = (x + ddx, z + ddz)
            border = (ddx != 0 and (max(x, n1[0]) % 16 == 0)) or (ddz != 0 and (max(z, n1[1]) % 16 == 0))
            if not border:
                continue
            t1, t2 = top(n1), top((x + 2 * ddx, z + 2 * ddz))
            if t1 is None or t2 is None or t1 < y + 3 or t2 < y + 3:
                continue
            if all((x - s * ddx, z - s * ddz) in wy for s in (1, 2)):
                walls += 1
                if len(samples_c) < nsamples:
                    samples_c.append((x, z, y, n1, t1))
    name = os.path.basename(path).rsplit('.', 1)[0]
    return dict(name=name, dry_path=len(dp) if chains else None, samples_dry_path=dp_samples[:nsamples],
                dry_gap=len(gaps), lip_dam=len(dams), edge_wall=walls, wet=len(wy),
                drops=len(drops), samples_dry_gap=samples_a, samples_lip_dam=samples_b,
                samples_edge_wall=samples_c, x0=x0, z0=z0, w=w, d=d)


def main():
    a = sys.argv[1:]
    if not a or a[0].startswith('-'):
        print(__doc__)
        sys.exit(2)
    jout = a[a.index('--json') + 1] if '--json' in a else None
    ns = int(a[a.index('--samples') + 1]) if '--samples' in a else 6
    ln = int(a[a.index('--lips') + 1]) if '--lips' in a else LIPS
    focus = {}
    if '--focus' in a:
        for e in a[a.index('--focus') + 1].split(';'):
            if e.strip():
                n, fx, fz, fr = e.strip().split(':')
                focus[n] = (int(fx), int(fz), int(fr))
    paths = []
    for p in a:
        if p.startswith('--'):
            break
        paths += sorted(glob.glob(os.path.join(p, '*.vr2b'))) if os.path.isdir(p) else [p]
    cdir = a[a.index('--chains') + 1] if '--chains' in a else None

    def chains_of(p):
        if not cdir:
            return None
        f = os.path.join(cdir, os.path.basename(p).rsplit('.', 1)[0] + '.chains.tsv')
        return f if os.path.exists(f) else None
    res = [analyze(p, ns, ln, focus.get(os.path.basename(p).rsplit('.', 1)[0]), chains_of(p)) for p in paths]
    for r in res:
        print(f"{r['name']:12s} DRY_PATH={r['dry_path']} DRY_GAP={r['dry_gap']:5d} LIP_DAM={r['lip_dam']:4d} EDGE_WALL={r['edge_wall']:4d} "
              f"(wet {r['wet']}, drops {r['drops']})")
        for k in ('samples_dry_path', 'samples_dry_gap', 'samples_lip_dam', 'samples_edge_wall'):
            if r[k]:
                print(f"    {k}: {r[k]}")
    print(f"TOTAL DRY_PATH={sum(r['dry_path'] or 0 for r in res)} DRY_GAP={sum(r['dry_gap'] for r in res)} LIP_DAM={sum(r['lip_dam'] for r in res)} "
          f"EDGE_WALL={sum(r['edge_wall'] for r in res)}")
    if jout:
        with open(jout, 'w') as fh:
            json.dump(res, fh, indent=1)


if __name__ == '__main__':
    main()
