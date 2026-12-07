# Control and tactile

Both demos track a 3D position target with one damped least-squares IK step per control step. Orientation is not tracked.

| Symbol | Meaning |
|---|---|
| $q \in \mathbb{R}^n$ | arm joint positions |
| $p(q) \in \mathbb{R}^3$ | tracked frame position (`grasp_site` or `right_palm`) |
| $J(q) = \partial p / \partial q \in \mathbb{R}^{3 \times n}$ | translational Jacobian |
| $h \in \mathbb{R}^3$ | right Touch position, headset frame |
| $\underline q, \bar q$ | joint limits |

### Target

Holding the side grip engages a clutch. At engagement time $t_0$, the clutch latches $p(q_{t_0})$ and $h_{t_0}$. While engaged, the target follows the controller displacement:

```math
p^\star = p(q_{t_0}) + R\,(h - h_{t_0}),
\qquad
R = \begin{bmatrix} 0 & 0 & -1 \\ -1 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix}.
```

$R$ maps headset axes to world axes. Releasing the grip freezes $p^\star$.

### IK step

The task error is $e = p^\star - p(q)$. Removing it in one step requires $J\Delta q = e$. Two terms regularize this least-squares problem: damping and soft joint limits.

```math
\min_{\Delta q}\; \lVert J\Delta q - e \rVert^2 + w_\ell^2 \lVert S(\Delta q - r) \rVert^2 + \lambda^2 \lVert \Delta q \rVert^2 .
```

Here $`r_i = \min(0, \bar q_i - q_i) + \max(0, \underline q_i - q_i)`$ is the limit violation, and $`S = \mathrm{diag}(\mathbf{1}[r_i \neq 0])`$ keeps only violated joints. Setting the gradient to zero gives

```math
\boxed{\big(J^\top J + w_\ell^2 S + \lambda^2 I\big)\,\Delta q = J^\top e + w_\ell^2 S\, r.}
```

The step is clipped and sent to the position actuators as $`q^{\mathrm{des}} = q + \mathrm{clip}(\Delta q, \pm\Delta q_{\max})`$. MuJoCo then integrates the forward dynamics.

### Gripper (YAM)

The index trigger $u \in [0, 1]$ sets the left finger target. A coupling drives the right finger.

```math
q^{\mathrm{des}}_{\mathrm{finger}} = s_{\mathrm{open}}(1 - u).
```

### Parameters

| | frame | $\lambda$ | $w_\ell$ | $\Delta q_{\max}$ | $s_{\mathrm{open}}$ |
|---|---|---|---|---|---|
| YAM | `grasp_site` | 0.05 | 0.1 | 0.12 rad | 0.037 m |
| G1 right arm | `right_palm` | 0.035 | 0.1 | 0.12 rad | – |

The stock G1 hand moves rigidly with the wrist. Both robots are gravity-compensated so the position servo has no static tracking error.

## Tactile skin

Each YAM fingertip carries a 16 × 16 taxel grid (10 × 10 mm) using MuJoCo's native `tactile` sensor. The taxels sit on a virtual 1.5 mm gel layer over the rigid pad, and each one reports how far that gel is pressed in (mm). The viewer's **Tactile** folder shows both pads as heatmaps with a rolling grip-force plot, and the taxels appear as colored points on the fingertips. Recording adds `observation.tactile.left` and `observation.tactile.right`, each 16 × 16 float32. Darker blue means deeper compression.

The gel layer exists because a rigid box-on-box contact patch is smaller than the taxel spacing, so taxels on the bare face rarely land inside it. G1's stock hand has no skin.

## Render the previews

`render.py` replays scripted controller input, captures mjlab Viser in headless Chromium, and writes 960 × 540 GIFs to `docs/`.

```bash
uv pip install --python .venv/bin/python playwright
.venv/bin/python -m playwright install chromium
.venv/bin/python render.py        # or: render.py yam / g1 / polyumi
```
