
"""
THE GRAVITY OF NUMBERS
V3.1 - Arithmetic Networks

Recursive Prime Geometry - Research Project

Exact arithmetic particle simulation.
All trajectories are computed, not scripted.
Compact uint16 GCD cache; logarithms reconstructed in selected precision.

Google Colab: T4 GPU runtime (CuPy); CPU fallback optional
"""

import time
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from tqdm.auto import tqdm
from matplotlib.collections import LineCollection
from matplotlib.animation import FFMpegWriter


# =========================================================
# 01 - SIMULATION SETTINGS
# =========================================================

N = 60000
START = 2

FPS = 20
SECONDS = 50

SEED = 42
DT = 0.045
EPS = 0.18

ATTRACTION = 2.4
REPULSION = 0.38
DAMPING = 0.94

BLOCK = 256
CACHE_LIMIT = 3000  # CPU only
BACKEND = "gpu"  # gpu or cpu
PRECISION = "float32"  # float32 or float64

INITIAL_RADIUS = 2.65


# =========================================================
# 02 - RUN MODE
# =========================================================

RUN_MODE = "simulate_and_render"

# Available modes:
#
# "simulate_and_render" : Calculate and visualize
# "simulate_only"       : Calculate and save positions
# "render_only"         : Load existing simulation


# =========================================================
# 03 - ARITHMETIC CONNECTIONS
# =========================================================

MODES = ["gcd"]

# Available connection modes:
#
# "gcd"      : Common divisors
# "divides"  : Divisibility
# "factor"   : Selected prime factor
# "primes"   : Connections between primes
# "coprime"  : Coprime numbers
# "focus"    : Selected numbers
#
# Multiple modes are possible:
# MODES = ["gcd", "divides", "primes"]

MIN_GCD = 12

FACTOR = 5

FOCUS = [60, 120]

FOCUS_RELATION = "gcd"

# "gcd", "divides", "all"

NUMBER_RANGE = None

# Example:
# NUMBER_RANGE = (100, 500)

PARTICLES = "all"

# "all", "primes", "composites"


# =========================================================
# 04 - VISUALIZATION SETTINGS
# =========================================================

SHOW_PARTICLES = True
SHOW_EDGES = True
SHOW_LABELS = False
SHOW_HALO = True
SHOW_TRAILS = False

TRAIL_LENGTH = 30

MAX_DISTANCE = 0.8

# None = unlimited connection distance

MAX_EDGES = 5000
CANDIDATE_MULTIPLIER = 10

EDGE_WIDTH = 0.55
EDGE_ALPHA = 0.25
EDGE_COLOR = "#79c6ec"

PARTICLE_SIZE = 3
PRIME_SIZE = 6
HALO_SIZE = 18

BG = "#051020"

WIDTH = 1920
HEIGHT = 1080
DPI = 100


# =========================================================
# 05 - OUTPUT SETTINGS
# =========================================================

SAVE_IMAGES = True
SAVE_VIDEO = True
SAVE_SIMULATION = True
DISPLAY_FINAL = True

OUT = (
    Path("/content")
    if Path("/content").exists()
    else Path(".")
)

PREFIX = "gravity_v31_60000"

SIMULATION_FILE = OUT / f"{PREFIX}_trajectories.npz"
# For render_only, set SIMULATION_FILE to an existing NPZ if desired.


# =========================================================
# 06 - COLORS
# =========================================================

PRIME_COLOR = "#fff1bd"
OTHER_COLOR = "#b6a3ff"

FACTOR_COLORS = {
    2: "#43dcff",
    3: "#ffad53",
    5: "#f476b6",
    7: "#75f0a0",
}


# =========================================================
# 07 - VALIDATION
# =========================================================

def validate():

    if RUN_MODE not in {
        "simulate_and_render",
        "simulate_only",
        "render_only"
    }:
        raise ValueError("Unknown RUN_MODE")

    if RUN_MODE != "render_only":

        if N < 2 or START < 2:
            raise ValueError("N and START must be >= 2")

        if N > 60000:
            raise ValueError(
                "This version supports N <= 60000"
            )

    if FPS <= 0 or SECONDS * FPS < 2:
        raise ValueError("Invalid video duration")

    if BLOCK < 1 or MAX_EDGES < 1:
        raise ValueError("Invalid block or edge count")

    if EPS <= 0 or DT <= 0:
        raise ValueError("EPS and DT must be positive")

    if PARTICLES not in {
        "all", "primes", "composites"
    }:
        raise ValueError("Unknown PARTICLES setting")

    valid_modes = {
        "gcd", "divides", "factor",
        "primes", "coprime", "focus"
    }

    if not set(MODES).issubset(valid_modes):
        raise ValueError("Unknown connection mode")

    if FOCUS_RELATION not in {
        "gcd", "divides", "all"
    }:
        raise ValueError("Unknown FOCUS_RELATION")

    if "factor" in MODES:

        if FACTOR < 2 or any(
            FACTOR % p == 0
            for p in range(2, int(FACTOR**0.5) + 1)
        ):
            raise ValueError("FACTOR must be prime")


# =========================================================
# 08 - SMALLEST PRIME FACTOR SIEVE
# =========================================================

def sieve(max_n):

    spf = np.arange(max_n + 1)

    for p in range(2, int(max_n**0.5) + 1):

        if spf[p] == p:

            a = spf[p*p::p]

            original = np.arange(
                p*p, max_n + 1, p
            )

            a[a == original] = p

    return spf


# =========================================================
# 09 - EXACT ARITHMETIC SIMULATION
# =========================================================

def simulate(n):
    if BACKEND == "cpu":
        if len(n) > 10000:
            raise ValueError("Use GPU for more than 10000 particles")
        return simulate_cpu(n)
    if BACKEND != "gpu" or PRECISION not in ("float32", "float64"):
        raise ValueError("Invalid BACKEND or PRECISION")
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("No CUDA GPU found")
    except Exception as exc:
        raise RuntimeError("Select GPU in Colab and ensure CuPy is installed") from exc

    count = len(n)
    dtype = np.dtype(PRECISION)
    real = "float" if dtype == np.float32 else "double"
    sqrt = "sqrtf" if dtype == np.float32 else "sqrt"
    frames = int(SECONDS * FPS)
    steps = (frames - 1) * 2
    rng = np.random.default_rng(SEED)
    angle = rng.uniform(0, 2*np.pi, count)
    radius = INITIAL_RADIUS * np.sqrt(rng.random(count))
    initial = np.column_stack((radius*np.cos(angle), radius*np.sin(angle)))
    x = cp.asarray(initial, dtype=dtype)
    v = cp.zeros_like(x)
    f = cp.empty_like(x)
    hist = np.empty((frames, count, 2), dtype=dtype)
    hist[0] = cp.asnumpy(x)
    # Store exact integer GCDs, not two dense floating-point matrices.
    # The lookup table reconstructs log(gcd) in the CUDA kernel.
    max_n = int(n[-1])
    if max_n > 65535:
        raise ValueError("Compact uint16 GPU cache requires START + N - 1 <= 65535")
    free, total = cp.cuda.Device().mem_info
    required = 2 * count * count
    print(f"GPU free memory: {free/1024**3:.2f} GiB")
    if free < required + 512*1024**2:
        raise MemoryError("Not enough free GPU memory for compact GCD cache")
    log_table = np.zeros(max_n + 1, dtype=np.float64)
    log_table[1:] = np.log(np.arange(1, max_n + 1, dtype=np.float64))
    log_gpu = cp.asarray(log_table, dtype=dtype)
    logs_gpu = cp.asarray(log_table[n], dtype=dtype)
    print("Preparing compact integer GCD matrix once...")
    g_gpu = cp.empty((count, count), dtype=cp.uint16)
    for lo in tqdm(range(0, count, BLOCK), desc="Arithmetic cache"):
        hi = min(lo + BLOCK, count)
        g = np.gcd(n[lo:hi,None], n[None,:]).astype(np.uint16)
        g_gpu[lo:hi] = cp.asarray(g)
    cp.cuda.Stream.null.synchronize()
    print(f"GPU arithmetic cache: {g_gpu.nbytes/1024**2:.1f} MiB")

    source = r"""
    extern "C" __global__ void forces(
        const REAL* x, const unsigned short* g, const REAL* lut,
        const REAL* logs, REAL* f,
        int n, REAL eps2, REAL alpha, REAL beta) {
        int i = blockIdx.x;
        int t = threadIdx.x;
        __shared__ REAL sx[128], sy[128];
        REAL xi = x[2*i], yi = x[2*i+1];
        REAL fx = 0, fy = 0;
        for (int j=t; j<n; j+=128) {
            if (j==i) continue;
            REAL dx=x[2*j]-xi, dy=x[2*j+1]-yi;
            REAL r2=dx*dx+dy*dy+eps2;
            REAL r=SQRT(r2);
            long long idx=(long long)i*n+j;
            REAL a=lut[g[idx]];
            REAL b=logs[i]+logs[j]-2*a;
            REAL w=(alpha*a/r-beta*b/(r2*r))/n;
            fx+=w*dx; fy+=w*dy;
        }
        sx[t]=fx; sy[t]=fy;
        __syncthreads();
        for (int stride=64; stride>0; stride/=2) {
            if (t<stride) {sx[t]+=sx[t+stride]; sy[t]+=sy[t+stride];}
            __syncthreads();
        }
        if (t==0) {f[2*i]=sx[0]; f[2*i+1]=sy[0];}
    }
    """.replace("REAL", real).replace("SQRT", sqrt)
    kernel = cp.RawKernel(source, "forces", options=("--fmad=false",))
    scalar = dtype.type
    start_time = time.perf_counter()
    for k in tqdm(range(steps), desc="GPU simulation", unit="step"):
        kernel((count,), (128,), (x, g_gpu, log_gpu, logs_gpu, f, np.int32(count),
               scalar(EPS**2), scalar(ATTRACTION), scalar(REPULSION)))
        v = scalar(DAMPING)*v + scalar(DT)*f
        x = x + scalar(DT)*v
        if k % 2 == 1:
            hist[(k+1)//2] = cp.asnumpy(x)
    cp.cuda.Stream.null.synchronize()
    print(f"GPU simulation completed in {time.perf_counter()-start_time:.2f} seconds")
    if not np.isfinite(hist).all():
        raise FloatingPointError("Non-finite trajectory")
    del g_gpu, log_gpu, logs_gpu, x, v, f
    cp.get_default_memory_pool().free_all_blocks()
    return hist


def simulate_cpu(n):

    count = len(n)

    rng = np.random.default_rng(SEED)

    angle = rng.uniform(
        0, 2*np.pi, count
    )

    radius = (
        INITIAL_RADIUS
        * np.sqrt(rng.random(count))
    )

    x = np.column_stack((
        radius * np.cos(angle),
        radius * np.sin(angle)
    ))

    v = np.zeros_like(x)

    logs = np.log(n)

    frames = int(SECONDS * FPS)
    steps = (frames - 1) * 2

    hist = np.empty(
        (frames, count, 2),
        dtype=np.float64
    )

    hist[0] = x

    blocks = [
        (lo, min(lo + BLOCK, count))
        for lo in range(0, count, BLOCK)
    ]

    # -----------------------------------------------------
    # Arithmetic coefficients
    # -----------------------------------------------------

    def arithmetic(lo, hi):

        g = np.gcd(
            n[lo:hi, None],
            n[None, :]
        )

        a = np.log(g)

        b = (
            logs[lo:hi, None]
            + logs[None, :]
            - 2*a
        )

        return a, b

    # -----------------------------------------------------
    # Cache arithmetic coefficients
    # -----------------------------------------------------

    cache = None

    if count <= CACHE_LIMIT:

        print("Preparing arithmetic matrices...")

        cache = []

        for lo, hi in tqdm(
            blocks,
            desc="Arithmetic cache"
        ):
            cache.append(
                arithmetic(lo, hi)
            )

        memory_mb = sum(
            a.nbytes + b.nbytes
            for a, b in cache
        ) / 1024**2

        print(
            f"Arithmetic cache: "
            f"{memory_mb:.1f} MB"
        )

    else:

        print(
            "Memory-saving mode: "
            "arithmetic coefficients calculated by block."
        )

    # -----------------------------------------------------
    # Time evolution
    # -----------------------------------------------------

    frame = 1

    start_time = time.perf_counter()

    for k in tqdm(
        range(steps),
        desc="Simulating universe",
        unit="step"
    ):

        f = np.zeros_like(x)

        for bi, (lo, hi) in enumerate(blocks):

            if cache is not None:

                a, b = cache[bi]

            else:

                a, b = arithmetic(lo, hi)

            dx = (
                x[None, :, 0]
                - x[lo:hi, None, 0]
            )

            dy = (
                x[None, :, 1]
                - x[lo:hi, None, 1]
            )

            r2 = (
                dx*dx
                + dy*dy
                + EPS**2
            )

            root = np.sqrt(r2)

            w = (
                ATTRACTION * a / root
                - REPULSION * b / (r2 * root)
            ) / count

            f[lo:hi, 0] = (
                w * dx
            ).sum(axis=1)

            f[lo:hi, 1] = (
                w * dy
            ).sum(axis=1)

        v = DAMPING * v + DT * f

        x = x + DT * v

        if k % 2 == 1:

            hist[frame] = x

            frame += 1

    elapsed = (
        time.perf_counter() - start_time
    )

    print(
        f"Simulation completed in "
        f"{elapsed:.2f} seconds."
    )

    return hist


# =========================================================
# 10 - ARITHMETIC NETWORK
# =========================================================

def candidates(n, prime, visible):

    count = len(n)

    rng = np.random.default_rng(SEED + 1)

    ii = np.empty(0, dtype=int)
    jj = np.empty(0, dtype=int)
    keys = np.empty(0)

    cap = MAX_EDGES * CANDIDATE_MULTIPLIER

    indices = np.arange(count)

    for lo in tqdm(
        range(0, count, BLOCK),
        desc="Building arithmetic network"
    ):

        hi = min(lo + BLOCK, count)

        a = n[lo:hi, None]
        b = n[None, :]

        g = np.gcd(a, b)

        mask = np.zeros(
            g.shape, dtype=bool
        )

        div = None

        if (
            "divides" in MODES
            or (
                "focus" in MODES
                and FOCUS_RELATION == "divides"
            )
        ):

            div = (
                (a % b == 0)
                | (b % a == 0)
            )

        for mode in MODES:

            if mode == "gcd":

                mask |= g >= MIN_GCD

            elif mode == "divides":

                mask |= div

            elif mode == "factor":

                mask |= (
                    (a % FACTOR == 0)
                    & (b % FACTOR == 0)
                )

            elif mode == "primes":

                mask |= (
                    prime[lo:hi, None]
                    & prime[None, :]
                )

            elif mode == "coprime":

                mask |= g == 1

            elif mode == "focus":

                focus_mask = (
                    np.isin(a, FOCUS)
                    | np.isin(b, FOCUS)
                )

                if FOCUS_RELATION == "gcd":

                    relation = g > 1

                elif FOCUS_RELATION == "divides":

                    relation = div

                else:

                    relation = True

                mask |= focus_mask & relation

        # No duplicate connections or self-connections

        mask &= (
            indices[lo:hi, None]
            < indices[None, :]
        )

        mask &= (
            visible[lo:hi, None]
            & visible[None, :]
        )

        i, j = np.where(mask)

        ii = np.r_[ii, i + lo]
        jj = np.r_[jj, j]

        keys = np.r_[
            keys,
            rng.random(len(i))
        ]

        # Bounded reproducible candidate sample

        if len(keys) > cap:

            keep = np.argpartition(
                keys, cap - 1
            )[:cap]

            ii = ii[keep]
            jj = jj[keep]
            keys = keys[keep]

    order = np.argsort(keys)

    print(
        f"Network candidates: {len(ii):,}"
    )

    return ii[order], jj[order]


# =========================================================
# 11 - SAVE AND LOAD SIMULATION
# =========================================================

def save_simulation(n, hist):

    np.savez_compressed(
        SIMULATION_FILE,
        numbers=n,
        positions=hist,
        seed=SEED,
        dt=DT,
        eps=EPS,
        attraction=ATTRACTION,
        repulsion=REPULSION,
        damping=DAMPING,
        fps=FPS,
        initial_radius=INITIAL_RADIUS,
        backend=BACKEND,
        precision=str(hist.dtype)
    )

    print(
        f"Simulation saved: {SIMULATION_FILE}"
    )


def load_simulation():

    if not SIMULATION_FILE.exists():

        raise FileNotFoundError(
            f"Simulation not found: {SIMULATION_FILE}"
        )

    with np.load(
        SIMULATION_FILE,
        allow_pickle=False
    ) as data:

        n = data["numbers"]
        hist = data["positions"]

    if (
        hist.ndim != 3
        or hist.shape[1:] != (len(n), 2)
    ):
        raise ValueError("Invalid simulation data")

    print("Existing simulation loaded.")

    print(f"Particles: {len(n):,}")
    print(f"Frames: {len(hist):,}")

    return n, hist


# =========================================================
# 12 - VISUALIZATION
# =========================================================

def render(n, hist):

    count = len(n)

    spf = sieve(int(n[-1]))[n]

    prime = spf == n

    visible = np.ones(
        count, dtype=bool
    )

    if PARTICLES == "primes":

        visible &= prime

    elif PARTICLES == "composites":

        visible &= ~prime

    if NUMBER_RANGE is not None:

        visible &= (
            (n >= NUMBER_RANGE[0])
            & (n <= NUMBER_RANGE[1])
        )

    if not visible.any():

        raise ValueError(
            "No particles match the selected filters."
        )

    # -----------------------------------------------------
    # Colors
    # -----------------------------------------------------

    colors = np.full(
        count,
        OTHER_COLOR,
        dtype=object
    )

    for p, color in FACTOR_COLORS.items():

        colors[spf == p] = color

    colors[prime] = PRIME_COLOR

    # -----------------------------------------------------
    # Network
    # -----------------------------------------------------

    if SHOW_EDGES:

        ii, jj = candidates(
            n, prime, visible
        )

    else:

        ii = np.empty(0, dtype=int)
        jj = np.empty(0, dtype=int)

    # -----------------------------------------------------
    # Figure
    # -----------------------------------------------------

    fig = plt.figure(
        figsize=(WIDTH/DPI, HEIGHT/DPI),
        dpi=DPI,
        facecolor=BG
    )

    ax = fig.add_axes(
        [.025, .065, .66, .85],
        facecolor=BG
    )

    ax.set_aspect("equal")
    ax.axis("off")

    limit = max(
        3.0,
        np.abs(hist).max() * 1.08
    )

    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)

    # -----------------------------------------------------
    # Title and information
    # -----------------------------------------------------

    fig.text(
        .045, .945,
        "THE GRAVITY OF NUMBERS",
        color="white",
        fontsize=24,
        weight="bold"
    )

    fig.text(
        .70, .85,
        "ARITHMETIC NETWORKS",
        color="#79dcd9",
        fontsize=13,
        weight="bold"
    )

    fig.text(
        .70, .79,
        f"{count:,} particles | "
        f"n = {n[0]} ... {n[-1]}",
        color="white",
        fontsize=11
    )

    fig.text(
        .70, .72,
        "CONNECTION MODES",
        color="#79dcd9",
        fontsize=11
    )

    fig.text(
        .70, .67,
        ", ".join(MODES)
        if SHOW_EDGES else "Off",
        color="white",
        fontsize=11,
        wrap=True
    )

    fig.text(
        .70, .60,
        r"$A(i,j)=\ln(\gcd(i,j))$",
        color="white",
        fontsize=14
    )

    fig.text(
        .70, .55,
        r"$B(i,j)=\ln(ij/\gcd(i,j)^2)$",
        color="white",
        fontsize=14
    )

    fig.text(
        .70, .49,
        "SMALLEST PRIME FACTOR",
        color="#a8bcd2",
        fontsize=10
    )

    legend = [
        ("2", FACTOR_COLORS[2]),
        ("3", FACTOR_COLORS[3]),
        ("5", FACTOR_COLORS[5]),
        ("7", FACTOR_COLORS[7]),
        ("Other composites", OTHER_COLOR),
        ("Primes", PRIME_COLOR)
    ]

    for k, (label, color) in enumerate(legend):

        y = .45 - k * .043

        fig.text(
            .70, y,
            "●",
            color=color,
            fontsize=13
        )

        fig.text(
            .725, y,
            label,
            color="#e2eaf5",
            fontsize=11
        )

    counter = fig.text(
        .70, .105,
        "",
        color="white",
        fontsize=11
    )

    fig.text(
        .045, .025,
        "Computed trajectories  |  "
        "Arithmetic relationships  |  "
        "Sampled edges",
        color="#91a6bd",
        fontsize=10
    )

    # -----------------------------------------------------
    # Connection lines
    # -----------------------------------------------------

    edges = LineCollection(
        [],
        linewidths=EDGE_WIDTH,
        colors=EDGE_COLOR,
        alpha=EDGE_ALPHA,
        zorder=1
    )

    ax.add_collection(edges)

    # -----------------------------------------------------
    # Movement trails
    # -----------------------------------------------------

    trails = LineCollection(
        [],
        colors=colors[visible],
        linewidths=0.5,
        alpha=0.15,
        zorder=2
    )

    ax.add_collection(trails)

    # -----------------------------------------------------
    # Particle glow
    # -----------------------------------------------------

    halo = None

    if SHOW_PARTICLES and SHOW_HALO:

        halo = ax.scatter(
            *hist[0, visible].T,
            s=HALO_SIZE,
            c=colors[visible],
            alpha=.065,
            edgecolors="none",
            zorder=3
        )

    # -----------------------------------------------------
    # Particles
    # -----------------------------------------------------

    dots = None

    if SHOW_PARTICLES:

        dots = ax.scatter(
            *hist[0, visible].T,
            s=np.where(
                prime[visible],
                PRIME_SIZE,
                PARTICLE_SIZE
            ),
            c=colors[visible],
            edgecolors="none",
            alpha=.94,
            zorder=4
        )

    # -----------------------------------------------------
    # Number labels
    # -----------------------------------------------------

    labels = []

    if SHOW_LABELS:

        for i in np.flatnonzero(visible):

            if count <= 100 or n[i] in FOCUS:

                label = ax.text(
                    *hist[0, i],
                    str(n[i]),
                    color="white",
                    fontsize=7,
                    zorder=5
                )

                labels.append((i, label))

    # =====================================================
    # DRAW FRAME
    # =====================================================

    def draw(k):

        x = hist[k]

        if halo is not None:

            halo.set_offsets(x[visible])

        if dots is not None:

            dots.set_offsets(x[visible])

        # -------------------------------------------------
        # Dynamic connections
        # -------------------------------------------------

        if MAX_DISTANCE is None:

            keep = np.arange(len(ii))

        else:

            delta = x[ii] - x[jj]

            distance_squared = (
                delta * delta
            ).sum(axis=1)

            keep = np.flatnonzero(
                distance_squared < MAX_DISTANCE**2
            )

        keep = keep[:MAX_EDGES]

        segments = np.stack(
            (
                x[ii[keep]],
                x[jj[keep]]
            ),
            axis=1
        )

        edges.set_segments(segments)

        # -------------------------------------------------
        # Movement trails
        # -------------------------------------------------

        if SHOW_TRAILS and k > 0:

            first = max(
                0, k - TRAIL_LENGTH
            )

            segments_trail = hist[
                first:k+1, visible
            ].transpose(1, 0, 2)

            trails.set_segments(
                segments_trail
            )

        else:

            trails.set_segments([])

        # -------------------------------------------------
        # Update labels
        # -------------------------------------------------

        for i, label in labels:

            label.set_position(x[i])

        counter.set_text(
            f"FRAME {k+1}/{len(hist)}"
            f" | {len(keep):,} edges"
        )

    # =====================================================
    # SAVE IMAGES
    # =====================================================

    if SAVE_IMAGES:

        for k, name in [
            (0, "start"),
            (len(hist)-1, "final")
        ]:

            draw(k)

            path = OUT / f"{PREFIX}_{name}.png"

            fig.savefig(
                path,
                facecolor=BG,
                dpi=DPI
            )

            print(f"Image saved: {path}")

    # =====================================================
    # SAVE VIDEO
    # =====================================================

    if SAVE_VIDEO:

        video_path = OUT / f"{PREFIX}.mp4"

        writer = FFMpegWriter(
            fps=FPS,
            codec="libx264",
            extra_args=[
                "-crf", "19",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart"
            ]
        )

        with writer.saving(
            fig,
            str(video_path),
            DPI
        ):

            for k in tqdm(
                range(len(hist)),
                desc="Rendering video",
                unit="frame"
            ):

                draw(k)

                writer.grab_frame()

        print(f"Video saved: {video_path}")

    # =====================================================
    # DISPLAY FINAL RESULT
    # =====================================================

    if DISPLAY_FINAL:

        draw(len(hist)-1)

        plt.show()

    plt.close(fig)


# =========================================================
# 13 - MAIN PROGRAM
# =========================================================

def main():

    validate()

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    start_time = time.perf_counter()

    print("=" * 60)
    print("THE GRAVITY OF NUMBERS")
    print("V3.1 - ARITHMETIC NETWORKS")
    print("=" * 60)

    print(f"Run mode: {RUN_MODE}")

    if RUN_MODE == "render_only":

        n, hist = load_simulation()

    else:

        n = np.arange(
            START,
            START + N,
            dtype=np.int64
        )

        steps = (
            int(SECONDS * FPS) - 1
        ) * 2

        print(f"Particles: {N:,}")
        print(f"Simulation steps: {steps:,}")
        print(f"Video duration: {SECONDS} s")
        print(f"FPS: {FPS}")

        print(
            f"Pair evaluations: "
            f"{N*N*steps:,}"
        )

        hist = simulate(n)

        if (
            SAVE_SIMULATION
            or RUN_MODE == "simulate_only"
        ):

            save_simulation(n, hist)

    if RUN_MODE != "simulate_only":

        render(n, hist)

    elapsed = (
        time.perf_counter() - start_time
    )

    print("=" * 60)
    print("COMPLETED")
    print(f"Total runtime: {elapsed/60:.2f} minutes")
    print(f"Output directory: {OUT}")
    print("=" * 60)


if __name__ == "__main__":

    main()
