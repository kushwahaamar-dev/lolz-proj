"""Formal verification of core domain invariants for gojo_hollow_purple using Z3.

Each invariant is proved by asserting its negation and verifying UNSAT.
For bugs discovered during verification (original aimTarget null-dir reversal and
original spawn maxLife=0 division-by-zero), we also verify Z3 produces a concrete
counterexample on the pre-fix model and UNSAT on the fixed model.
"""
import sys
from z3 import Bool, If, Int, Real, Solver, sat, unsat


def prove_unsat(name, solver):
    res = solver.check()
    if res != unsat:
        model = solver.model() if res == sat else None
        print(f"FAIL  {name}: expected UNSAT, got {res} (model={model})")
        return False
    print(f"PROVED (UNSAT)  {name}")
    return True


def expect_counterexample(name, solver):
    res = solver.check()
    if res != sat:
        print(f"FAIL  {name}: expected SAT counterexample, got {res}")
        return False
    print(f"COUNTEREXAMPLE  {name}: {solver.model()}")
    return True


def verify_all():
    ok = True

    # 1. Particle pool capacity conservation (spawn / kill / reset)
    s = Solver()
    active, pooled, cap = Int("active"), Int("pooled"), Int("cap")
    op = Int("op")  # 0=spawn, 1=kill, 2=reset
    s.add(cap >= 1, cap <= 1400)
    s.add(active >= 0, active <= cap, pooled >= 0, active + pooled <= 1400)
    s.add(op >= 0, op <= 2)

    next_active = If(
        op == 0,
        If(active < cap, active + 1, active),
        If(op == 1, If(active > 0, active - 1, active), 0),
    )
    next_pooled = If(
        op == 0,
        If(active < cap, If(pooled > 0, pooled - 1, 0), pooled),
        If(op == 1, If(active > 0, pooled + 1, pooled), pooled + active),
    )
    # Negation of conservation invariant
    s.add(
        (next_active < 0)
        | (next_active > cap)
        | (next_pooled < 0)
        | (next_active + next_pooled > 1400)
    )
    ok &= prove_unsat("particle pool capacity conservation (spawn/kill/reset)", s)

    # 2. Particle spawn maxLife division-by-zero freedom (bug + fix)
    s_bug = Solver()
    life = Real("life")
    s_bug.add(life <= 0)
    s_bug.add(life == 0)  # pre-fix maxLife = life => division by zero
    ok &= expect_counterexample("pre-fix spawn(life=0) causes maxLife=0 div-by-zero", s_bug)

    s_fix = Solver()
    life = Real("life")
    max_life = If(life > 0, life, Real("eps"))
    s_fix.add(Real("eps") == 0.0001)
    s_fix.add(max_life <= 0)
    ok &= prove_unsat("fixed spawn maxLife > 0 (div-by-zero free)", s_fix)

    # 3. screenLandmark center invariance, mirroring, and monotonicity
    s = Solver()
    W, H, vw, vh = Real("W"), Real("H"), Real("vw"), Real("vh")
    x1, x2, y1, y2 = Real("x1"), Real("x2"), Real("y1"), Real("y2")
    s.add(W > 0, H > 0, vw > 0, vh > 0)
    scale = If(W / vw >= H / vh, W / vw, H / vh)
    sx = lambda x: 1 - (x * vw * scale - (vw * scale - W) / 2) / W
    sy = lambda y: (y * vh * scale - (vh * scale - H) / 2) / H
    # Negate: center fixed point AND strict X mirroring AND strict Y monotonicity
    s.add(x1 < x2, y1 < y2)
    s.add((sx(0.5) != 0.5) | (sy(0.5) != 0.5) | (sx(x1) <= sx(x2)) | (sy(y1) >= sy(y2)))
    ok &= prove_unsat("screenLandmark center invariance & strict mirroring/monotonicity", s)

    # 4. Gesture merge hysteresis deadband & crossed/released mutual exclusion & debounce bounds
    s = Solver()
    d = Real("d")
    merge_dist = Real("merge_dist")
    s.add(merge_dist == 0.13, d >= 0)
    enter_merging = d < merge_dist
    exit_merging = d > merge_dist * 1.5
    s.add(enter_merging & exit_merging)
    ok &= prove_unsat("merge hysteresis: enter and exit thresholds cannot overlap", s)

    s = Solver()
    sign = Bool("sign")
    cs = Real("cs")
    crossed = sign & (cs < 0)
    released = sign & (cs >= 0)
    s.add(crossed & released)
    ok &= prove_unsat("gesture mutual exclusion: !(isCrossed && isReleased)", s)

    s = Solver()
    cur = Int("cur")
    cond = Bool("cond")
    s.add(cur >= 0, cur <= 6)
    nxt = If(cond, If(cur + 1 < 6, cur + 1, 6), If(cur - 1 > 0, cur - 1, 0))
    s.add((nxt < 0) | (nxt > 6))
    ok &= prove_unsat("gesture debounce counter stays in [0, 6]", s)

    # 5. aimTarget null-dir upward invariant (counterexample on pre-fix, UNSAT on fix)
    s_bug = Solver()
    oy = Real("origin_y")
    s_bug.add(oy >= 0, oy <= 1)
    old_ty = If(oy - 0.35 > 0.05, oy - 0.35, 0.05)
    s_bug.add(old_ty >= oy)
    ok &= expect_counterexample("pre-fix aimTarget(dir=null) reverses downward for origin.y <= 0.05", s_bug)

    s_fix = Solver()
    oy = Real("origin_y")
    new_ty = oy - 0.35
    s_fix.add(new_ty >= oy)
    ok &= prove_unsat("fixed aimTarget(dir=null) strictly aims upward (target.y < origin.y)", s_fix)

    # 6. Combat physics: segmentDistance projection, Blue/Red forces, target clamping, shot cap
    s = Solver()
    dx, dy, px, py = Real("dx"), Real("dy"), Real("px"), Real("py")
    len_sq = dx * dx + dy * dy
    raw_t = If(len_sq > 0, (px * dx + py * dy) / len_sq, 0)
    t = If(raw_t < 0, 0, If(raw_t > 1, 1, raw_t))
    rx, ry = px - t * dx, py - t * dy
    dist_sq = rx * rx + ry * ry
    d_a_sq = px * px + py * py
    d_b_sq = (px - dx) * (px - dx) + (py - dy) * (py - dy)
    s.add((t < 0) | (t > 1) | (dist_sq < 0) | (dist_sq > d_a_sq) | (dist_sq > d_b_sq))
    ok &= prove_unsat("segmentDistance t in [0,1] and dist <= min(dist(p,a), dist(p,b))", s)

    s = Solver()
    d = Real("d")
    s.add(d >= 0, d <= 165)
    ramp = If(d < 24, d / 24, 1)
    blue_force = 1300 * ramp * (1 - d / 166)
    s.add((blue_force < 0) | ((d > 0) & (blue_force <= 0)))
    ok &= prove_unsat("Blue attraction force >= 0 on [0, 165] and > 0 on (0, 165]", s)

    s = Solver()
    d = Real("d")
    s.add(d >= 0, d <= 180)
    red_force = 680 * (1 - d / 181) + 160
    s.add(red_force <= 160)
    ok &= prove_unsat("Red repulsion force strictly > 160 on [0, 180]", s)

    s = Solver()
    tx, ty = Real("tx"), Real("ty")
    cx = If(tx < 0.04, 0.04, If(tx > 0.96, 0.96, tx))
    cy = If(ty < 0.22, 0.22, If(ty > 0.80, 0.80, ty))
    s.add((cx < 0.04) | (cx > 0.96) | (cy < 0.22) | (cy > 0.80))
    ok &= prove_unsat("combat target arena clamping preserves [0.04, 0.96] x [0.22, 0.80]", s)

    s = Solver()
    shots = Int("shots")
    s.add(shots >= 0, shots <= 8)
    next_shots = If(shots < 8, shots + 1, shots)
    s.add((next_shots < 0) | (next_shots > 8))
    ok &= prove_unsat("combat shot pool capacity <= 8", s)

    # 7. Holding position smoothing convexity & contraction
    s = Solver()
    old, focus, lo, hi = Real("old"), Real("focus"), Real("lo"), Real("hi")
    s.add(lo <= old, old <= hi, lo <= focus, focus <= hi)
    nxt = old + (focus - old) * 0.25
    diff_old = If(old >= focus, old - focus, focus - old)
    diff_nxt = If(nxt >= focus, nxt - focus, focus - nxt)
    s.add((nxt < lo) | (nxt > hi) | (diff_nxt != diff_old * 0.75))
    ok &= prove_unsat("holdPurplePos smoothing is convex and contracts distance by 0.75", s)

    return ok


if __name__ == "__main__":
    sys.exit(0 if verify_all() else 1)
