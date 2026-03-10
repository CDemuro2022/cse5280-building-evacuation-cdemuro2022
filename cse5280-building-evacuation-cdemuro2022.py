import numpy as np
from vedo import *

FLOOR_HEIGHTS = [0, 3, 6]
FLOOR_SIZE = 10
FLOOR_THICKNESS = 0.2
WALL_HEIGHT = 2.5
WALL_THICKNESS = 0.2

# A is top/entry, B is bottom/exit
RAMPS_DEF = [
    dict(A=np.array([0.0, 3.0]), B=np.array([3.0, 3.0]), z0=3, z1=0, r=1.5),
    dict(A=np.array([0.0,-3.0]), B=np.array([3.0,-3.0]), z0=6, z1=3, r=1.2),
]

EXITS_XY = [np.array([4.5, 0.0]), np.array([0.0, -4.5])]

# ---- floors ----
floors = []
for z in FLOOR_HEIGHTS:
    floors.append(Box(pos=(0,0,z), length=FLOOR_SIZE, width=FLOOR_SIZE,
                      height=FLOOR_THICKNESS).color("darkgray").alpha(0.6).lighting("off"))

# ---- ramp meshes ----
def generate_ramp_mesh(ramp, res=(50,20)):
    A, B, z0, z1, r = ramp["A"], ramp["B"], ramp["z0"], ramp["z1"], ramp["r"]
    v = B - A; length = np.linalg.norm(v); v_hat = v/length
    n_hat = np.array([-v_hat[1], v_hat[0]])
    ns, nw = res
    pts = []
    for s in np.linspace(0, length, ns):
        for w in np.linspace(-r, r, nw):
            xy = A + s*v_hat + w*n_hat
            pts.append([xy[0], xy[1], z0 + (s/length)*(z1-z0)])
    pts = np.array(pts)
    faces = []
    for i in range(ns-1):
        for j in range(nw-1):
            a = i*nw+j
            faces.append([a, a+1, a+nw+1, a+nw])
    return Mesh([pts, faces]).color("tan").alpha(0.5).lighting("off")

ramp_meshes = [generate_ramp_mesh(r) for r in RAMPS_DEF]

# ---- outer walls ----
walls = []
half = FLOOR_SIZE/2
wzo = FLOOR_THICKNESS/2 + WALL_HEIGHT/2
for z in FLOOR_HEIGHTS:
    wz = z + wzo
    walls += [
        Box(pos=( half,0,wz), length=WALL_THICKNESS, width=FLOOR_SIZE,     height=WALL_HEIGHT),
        Box(pos=(-half,0,wz), length=WALL_THICKNESS, width=FLOOR_SIZE,     height=WALL_HEIGHT),
        Box(pos=(0, half,wz), length=FLOOR_SIZE,     width=WALL_THICKNESS, height=WALL_HEIGHT),
        Box(pos=(0,-half,wz), length=FLOOR_SIZE,     width=WALL_THICKNESS, height=WALL_HEIGHT),
    ]
for w in walls:
    w.color("lightgray").alpha(0.08).lighting("off")

def make_wall(x, y, l, w, z):
    return Box(pos=(x, y, z+WALL_HEIGHT/2), length=l, width=w,
               height=WALL_HEIGHT).color("silver").lighting("off")

interior_walls = [
    make_wall(-0.5, -2.75, WALL_THICKNESS, 2.5, FLOOR_HEIGHTS[0]),
    make_wall(-3.25,  1.0, 2.5, WALL_THICKNESS, FLOOR_HEIGHTS[0]),
    make_wall(-3.5,  3.25, WALL_THICKNESS, 2.5, FLOOR_HEIGHTS[0]),
    make_wall( 0.5, -3.25, WALL_THICKNESS, 1.5, FLOOR_HEIGHTS[0]),
    make_wall(-1.8,   1.0, WALL_THICKNESS, 5.0, FLOOR_HEIGHTS[1]),
    make_wall(-3.15,  3.0, 2.7, WALL_THICKNESS, FLOOR_HEIGHTS[1]),
    make_wall(-3.15,  0.5, 2.7, WALL_THICKNESS, FLOOR_HEIGHTS[1]),
    make_wall(-3.15, -1.8, 2.7, WALL_THICKNESS, FLOOR_HEIGHTS[1]),
    make_wall(-2.5, -3.35, WALL_THICKNESS, 2.3, FLOOR_HEIGHTS[1]),
    make_wall( 0.0,   0.8, 8.0, WALL_THICKNESS, FLOOR_HEIGHTS[2]),
    make_wall( 0.8,  1.75, WALL_THICKNESS, 4.5, FLOOR_HEIGHTS[2]),
    make_wall(-1.85,  3.0, 4.3, WALL_THICKNESS, FLOOR_HEIGHTS[2]),
    make_wall(-1.85, -1.5, 4.3, WALL_THICKNESS, FLOOR_HEIGHTS[2]),
    make_wall( 2.9,   3.0, 3.2, WALL_THICKNESS, FLOOR_HEIGHTS[2]),
]

wall_bounds  = np.array([w.bounds() for w in interior_walls])  # (N,6) xmin,xmax,ymin,ymax,zmin,zmax
wall_floor_z = np.array([0]*4 + [3]*5 + [6]*5, dtype=float)

# ---- exits ----
eh = FLOOR_HEIGHTS[0] + FLOOR_THICKNESS/2 + 0.01
exits_vis = [
    Box(pos=(4.5, 0, eh),   length=1.0, width=2.0, height=0.05).color("green").alpha(0.9),
    Box(pos=(0, -4.5, eh),  length=2.0, width=1.0, height=0.05).color("green").alpha(0.9),
]

# ================================================================
# HELPERS
# ================================================================

def floor_of(z):
    return min(FLOOR_HEIGHTS, key=lambda f: abs(f - z))

def on_ramp(xy, z):
    """Return (ramp, t) if particle is on a ramp, else (None, None).
    Uses z to avoid matching the wrong ramp when footprints share the same xy region."""
    for ramp in RAMPS_DEF:
        zlo = min(ramp["z0"], ramp["z1"])
        zhi = max(ramp["z0"], ramp["z1"])
        if z < zlo - 0.4 or z > zhi + 0.4:
            continue
        v = ramp["B"] - ramp["A"]
        t = float(np.clip(np.dot(xy - ramp["A"], v) / np.dot(v, v), 0, 1))
        closest = ramp["A"] + t * v
        if np.linalg.norm(xy - closest) <= ramp["r"]:
            return ramp, t
    return None, None

MARGIN = 0.1

def slide_move(px, py, dx, dy, floor_z):
    """Axis-split wall sliding. Returns (new_px, new_py)."""
    wb = wall_bounds[wall_floor_z == floor_z]

    def hit(x, y):
        return bool(np.any(
            (wb[:,0]-MARGIN < x) & (x < wb[:,1]+MARGIN) &
            (wb[:,2]-MARGIN < y) & (y < wb[:,3]+MARGIN)
        ))

    nx, ny = px+dx, py+dy
    if   not hit(nx, ny): return nx, ny
    elif not hit(nx, py): return nx, py
    elif not hit(px, ny): return px, ny
    else:                 return px, py

# ================================================================
# PARTICLES — spawn avoiding walls
# ================================================================
NUM_PARTICLES = 20
rng = np.random.default_rng()

def spawn_ok(x, y, floor_z):
    wb = wall_bounds[wall_floor_z == floor_z]
    if len(wb) == 0:
        return True
    return not bool(np.any(
        (wb[:,0]-MARGIN < x) & (x < wb[:,1]+MARGIN) &
        (wb[:,2]-MARGIN < y) & (y < wb[:,3]+MARGIN)
    ))

particles = []
for _ in range(NUM_PARTICLES):
    fz = float(rng.choice(FLOOR_HEIGHTS))
    while True:
        x = rng.uniform(-4, 4)
        y = rng.uniform(-4, 4)
        if spawn_ok(x, y, fz):
            break
    particles.append(np.array([x, y, fz + 0.25]))

exited = [False] * NUM_PARTICLES

STEP     = 0.04
EXIT_TOL = 0.45

# ================================================================
# MOVEMENT
# ================================================================

def get_target_xy(p):
    """Returns a 2D target. Movement is xy-only; z is derived from ramp surface."""
    xy = p[:2]
    z  = float(p[2])

    ramp, t = on_ramp(xy, z)

    if ramp is not None:
        # On a ramp: target is exit end (B) PLUS an overshoot past the footprint.
        # This guarantees the particle walks fully out instead of stopping at B.
        v_hat = ramp["B"] - ramp["A"]
        v_hat = v_hat / (np.linalg.norm(v_hat) + 1e-9)
        # B is always the low/exit end in our RAMPS_DEF
        overshoot = ramp["B"] + v_hat * (ramp["r"] + 0.5)
        return overshoot

    cur_floor = floor_of(z)

    if cur_floor == 0:
        dists = [np.linalg.norm(xy - e) for e in EXITS_XY]
        return EXITS_XY[int(np.argmin(dists))]

    # Upper floor: walk to the entry (A) of the ramp descending from this floor
    for r in RAMPS_DEF:
        if r["z0"] == cur_floor:          # A is the top entry on this floor
            return r["A"].astype(float)

    return EXITS_XY[0]  # fallback

def move_particle(p):
    xy = p[:2].copy()
    z  = float(p[2])

    target_xy = get_target_xy(p)
    diff = target_xy - xy
    dist = np.linalg.norm(diff)
    if dist < 1e-6:
        return p

    step_xy = diff / dist * min(STEP, dist)

    ramp, t = on_ramp(xy, z)

    if ramp is not None:
        # On ramp: move freely in xy, derive z from ramp surface
        nx = float(np.clip(xy[0] + step_xy[0], -4.9, 4.9))
        ny = float(np.clip(xy[1] + step_xy[1], -4.9, 4.9))
    else:
        # On flat floor: slide along walls
        nx, ny = slide_move(xy[0], xy[1], step_xy[0], step_xy[1], float(floor_of(z)))
        nx = float(np.clip(nx, -4.9, 4.9))
        ny = float(np.clip(ny, -4.9, 4.9))

    # Derive new z
    new_ramp, new_t = on_ramp(np.array([nx, ny]), z)
    if new_ramp is not None:
        new_z = new_ramp["z0"] + new_t * (new_ramp["z1"] - new_ramp["z0"])
    else:
        new_z = float(floor_of(z))

    return np.array([nx, ny, new_z])

# ================================================================
# VEDO
# ================================================================
plotter = Plotter()
plotter.add(*floors, *walls, *interior_walls, *exits_vis, *ramp_meshes)
spheres = [Sphere(pos=p, r=0.15).color("red5") for p in particles]
plotter.add(*spheres)

def on_timer(event):
    all_done = True
    for i, p in enumerate(particles):
        if exited[i]:
            continue
        if floor_of(p[2]) == 0:
            if min(np.linalg.norm(p[:2] - e) for e in EXITS_XY) <= EXIT_TOL:
                exited[i] = True
                spheres[i].color("limegreen")
                continue
        particles[i] = move_particle(p.copy())
        all_done = False
    for s, p in zip(spheres, particles):
        s.pos(p)
    plotter.render()
    if all_done:
        print("Evacuation complete.")
        plotter.timer_callback("destroy", tid)

plotter.add_callback("timer", on_timer)
tid = plotter.timer_callback("create", dt=20)
plotter.show(axes=1, interactive=True, title="Evacuation Simulation")