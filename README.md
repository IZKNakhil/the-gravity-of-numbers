
# THE GRAVITY OF NUMBERS

### Arithmetic Self-Organization and Emergent Geometry

**60,000 Natural Numbers | 7.19 Trillion Pair Evaluations**

> We do not design the geometry.
> We let the numbers reveal it.

---

## Overview

What if numbers had their own gravity?

**THE GRAVITY OF NUMBERS** is an experimental mathematical
research project exploring the emergence of geometric
structures through arithmetic attraction and repulsion.

Each natural number is represented as a particle in a
two-dimensional space. Every particle interacts with
every other particle according to its arithmetic
relationships.

No predefined shapes.
No programmed destinations.
No scripted trajectories.

Only arithmetic, space, and time.

## Official Video Demonstration

### THE GRAVITY OF NUMBERS — 60,000 Interacting Numbers

[![Watch the official simulation on YouTube](https://img.youtube.com/vi/gzHFw_3x1HM/hqdefault.jpg)](https://www.youtube.com/shorts/gzHFw_3x1HM)

**[Watch the official YouTube Short](https://www.youtube.com/shorts/gzHFw_3x1HM)**

60,000 natural numbers.  
Over 7 trillion pair evaluations.  
One emerging mathematical universe.

This video demonstrates the geometric structures emerging
from the V3.1 arithmetic particle simulation.

No predefined shapes.  
No programmed destinations.  
No scripted trajectories.

Only arithmetic, space, and time.

> We do not design the geometry.
> We let the numbers reveal it.

---

## Simulation Result

![Final geometry](results/final.png)

The reference simulation involves 60,000 natural numbers,
initially distributed randomly within a circular region.

The resulting geometry exhibits three visually distinct
structural regions:

- An outer ring dominated by prime numbers.
- An intermediate layer of composite numbers whose
  smallest prime factors are greater than seven.
- A central core containing arithmetic families defined
  by the smallest prime factors 2, 3, 5, and 7.

These structures emerge from the implemented mathematical
interaction rules.

## Initial Configuration

![Initial distribution](results/start.png)

## Mathematical Foundation

### 1. Arithmetic Attraction

The attraction coefficient between two natural numbers
is defined by their greatest common divisor.

```math
A(i,j)=\ln(\gcd(i,j))
```

Shared prime factors contribute to arithmetic attraction.

### 2. Arithmetic Repulsion

The repulsion coefficient measures differences between
the prime factorizations of two numbers.

```math
B(i,j)=\ln\left(\frac{ij}{\gcd(i,j)^2}\right)
```

Distinct prime numbers have no arithmetic attraction
toward each other under this definition.

### 3. Regularized Spatial Distance

```math
r_{ij}=\sqrt{\|\mathbf{x}_j-\mathbf{x}_i\|^2+\varepsilon^2}
```

The regularization parameter prevents singularities
at zero spatial distance.

### 4. Arithmetic Force Law

```math
\mathbf{F}_i=\frac{1}{N}\sum_{j\ne i}\left(\frac{\alpha A(i,j)}{r_{ij}}-\frac{\beta B(i,j)}{r_{ij}^3}\right)(\mathbf{x}_j-\mathbf{x}_i)
```

### 5. Iterative Evolution

Velocity update:

```math
\mathbf{v}_i^{(t+1)}=\gamma\mathbf{v}_i^{(t)}+\Delta t\,\mathbf{F}_i^{(t)}
```

Position update:

```math
\mathbf{x}_i^{(t+1)}=\mathbf{x}_i^{(t)}+\Delta t\,\mathbf{v}_i^{(t+1)}
```

All forces are calculated before the particle positions
are updated.


## Reference Experiment

| Parameter | Value |
|---|---:|
| Natural numbers | 60,000 |
| Numerical range | 2–60,001 |
| Random seed | 42 |
| Spatial dimensions | 2 |
| Integration steps | 1,998 |
| Time step | 0.045 |
| Regularization | 0.18 |
| Attraction coefficient | 2.4 |
| Repulsion coefficient | 0.38 |
| Damping | 0.94 |
| Initial radius | 2.65 |
| GPU precision | Float32 |
| Frames | 1,000 |
| Frame rate | 20 FPS |
| Simulation video duration | 50 seconds |
| Resolution | 1920 × 1080 |

## Computational Scale

The nominal number of pair evaluations is:

$$
P=N^2T
$$

For the reference experiment:

$$
P=60000^2 \times 1998
$$

$$
P=7,192,800,000,000
$$

Excluding self-interactions, the GPU evaluates:

$$
N(N-1)T=7,192,680,120,000
$$

directed pairwise interactions.

All pairwise forces are evaluated without interaction
sampling or distance-based force truncation.

Only the displayed network connections are sampled.

## Performance Benchmarks

| Version | Numbers | Hardware | Simulation time |
|---|---:|---|---:|
| V2.1 | 5,000 | CPU | 8,075.38 s |
| V3 | 10,000 | NVIDIA T4 | 12.87 s |
| V3.1 | 40,000 | NVIDIA T4 | 179.14 s |
| V3.1 | 60,000 | NVIDIA T4 | 403.35 s |

All listed experiments used 1,998 integration steps.

Simulation times exclude arithmetic cache preparation,
network construction, and video rendering.

These benchmarks compare different implementations
and numerical precision settings, not hardware alone.

### Detailed Benchmark — 60,000 Numbers

| Processing stage | Recorded time |
|---|---:|
| Arithmetic cache preparation | 7 min 25 s |
| GPU simulation | 403.35 s |
| Network construction | 7 min 55 s |
| Video rendering | 15 min 27 s |
| Total execution time | 38.03 min |

- Hardware: NVIDIA T4 GPU
- Environment: Google Colab
- Available GPU memory before allocation: 14.46 GiB
- Compact GCD cache: 6,866.5 MiB
- Execution status: Successfully completed

## GPU Architecture

The V3.1 implementation uses CUDA through CuPy.

Instead of storing two dense floating-point arithmetic
matrices, it stores exact integer greatest common
divisors in a compact unsigned 16-bit matrix.

Logarithmic coefficients are reconstructed during
the GPU force calculation using a lookup table.

This reduces arithmetic matrix storage by 75 percent
compared with two Float32 matrices.

Force calculations remain subject to floating-point
rounding.

## Installation

### Requirements

- Python 3
- NumPy
- Matplotlib
- tqdm
- CuPy with a compatible CUDA environment
- FFmpeg for video export
- NVIDIA GPU recommended

Install the general Python dependencies:

```bash
pip install numpy matplotlib tqdm
```

Install the CuPy package appropriate for your CUDA
environment.

For CUDA 12, for example:

```bash
pip install cupy-cuda12x
```

Avoid installing multiple incompatible CuPy packages
in the same environment.

FFmpeg must be available on the system for MP4 export.

## Running the Simulation

### Google Colab

1. Open Google Colab.
2. Select a Python 3 runtime.
3. Select an NVIDIA GPU, such as the T4.
4. Upload gravity_v31_60000.py.
5. Run:

```python
%run /content/gravity_v31_60000.py
```

### Local Execution

```bash
python gravity_v31_60000.py
```

The original source is configured to reproduce the
60,000-number reference experiment.

For a smaller initial test, change:

```python
N = 500
SECONDS = 12
```

For CPU execution:

```python
BACKEND = "cpu"
```

The current implementation restricts CPU simulations
to a maximum of 10,000 particles. CPU calculations use
Float64 precision.

## Visualization Options

The simulation supports several arithmetic network modes:

| Mode | Relationship |
|---|---|
| gcd | Common divisors above a threshold |
| divides | Divisibility |
| factor | Selected prime factor |
| primes | Connections between prime numbers |
| coprime | Coprime numbers |
| focus | Selected natural numbers |

Additional visualization settings include:

- Particle filtering
- Number range selection
- Number labels
- Dynamic connections
- Movement trails
- Particle glow
- Adjustable video resolution

Visualization settings do not modify the underlying
arithmetic force law.

## Output Files

The program generates:

- gravity_v31_60000_start.png
- gravity_v31_60000_final.png
- gravity_v31_60000.mp4
- gravity_v31_60000_trajectories.npz

The trajectory file contains the computed particle
positions and simulation parameters.

Previously computed trajectories can be visualized
without repeating the numerical simulation by using:

```python
RUN_MODE = "render_only"
```

## Research Objectives

- Arithmetic self-organization
- Prime number ring formation
- Arithmetic clustering
- Radial ordering of prime factor families
- Emergent geometric structures
- Robustness under different initial conditions
- Scalability of arithmetic particle systems
- Mathematical characterization of observed patterns

## Scientific Status

THE GRAVITY OF NUMBERS is an experimental computational
model, not a theory of physical gravity.

The observed structures are numerical results obtained
under specified interaction rules, parameters,
initial conditions, and finite simulation times.

Their robustness, general validity, and theoretical
foundations remain subjects of ongoing research.

The project does not claim to establish a new
mathematical theorem or physical law.

## Related Research

[Recursive Prime Geometry (RPG)](https://github.com/IZKNakhil/recursive-prime-geometry)

---

# THE GRAVITY OF NUMBERS

**Mathematics · Geometry · Emergence**

*We do not design the geometry.
We let the numbers reveal it.*
