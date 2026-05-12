import csv
import os
import time

import espressomd
import espressomd.magnetostatics
import espressomd.observables
import espressomd.constraints

import numpy as np
import matplotlib.pyplot as plt
import tqdm


espressomd.assert_features(["DIPOLES", "LENNARD_JONES"])

lj_sigma = 1
lj_epsilon = 1
lj_cut = 2 ** (1. / 6.) * lj_sigma

mu_0 = 1.0
N = 300
phi = 0.0262

dip_lambda = 8.0
kT = 0.3

gamma = 1.0
dt = 0.02

alpha_max = 8.0

relax_steps = 50
measure_loops = 50
measure_steps = 10

switch_points = 80
up_tolerance = 0.005

results_dir = "/home/anastasia/espresso/ferrofluid-hysteresis/results"
snapshots_dir = os.path.join(results_dir, "snapshots")

hysteresis_csv = os.path.join(results_dir, "hysteresis_data.csv")
switching_csv = os.path.join(results_dir, "switching_from_snapshots.csv")
switching_png = os.path.join(results_dir, "switching_from_snapshots.png")


down_curve = []
up_curve = []

with open(hysteresis_csv, "r") as file:
    reader = csv.DictReader(file)

    for row in reader:
        item = {
            "phase": row["phase"],
            "alpha": float(row["alpha"]),
            "H": float(row["H"]),
            "Mx": float(row["Mx"]),
            "M_star": float(row["M_star"]),
            "snapshot_path": row.get("snapshot_path", "")
        }

        if item["phase"] == "down":
            down_curve.append(item)
        elif item["phase"] == "up":
            up_curve.append(item)

down_curve = sorted(down_curve, key=lambda x: x["alpha"], reverse=True)
up_curve = sorted(up_curve, key=lambda x: x["alpha"])

print(f"Loaded down points: {len(down_curve)}")
print(f"Loaded up points: {len(up_curve)}")


def get_up_value(alpha):
    up_alphas = np.array([row["alpha"] for row in up_curve])
    up_m = np.array([row["M_star"] for row in up_curve])
    return np.interp(alpha, up_alphas, up_m)


box_size = (N * np.pi * 4. / 3. * (lj_sigma / 2.) ** 3. / phi) ** (1. / 3.)

system = espressomd.System(box_l=(box_size, box_size, box_size))
system.time_step = dt

system.non_bonded_inter[0, 0].lennard_jones.set_params(
    epsilon=lj_epsilon,
    sigma=lj_sigma,
    cutoff=lj_cut,
    shift="auto"
)

pos = box_size * np.random.random((N, 3))
dip = np.zeros((N, 3))
dip[:, 0] = 1.0

particles = system.part.add(
    pos=pos,
    rotation=N * [(True, True, True)],
    dip=dip
)

system.integrator.set_vv()
system.thermostat.set_langevin(kT=kT, gamma=gamma, seed=1)
system.cell_system.skin = 0.4

print("Setting DipolarP3M...")

system.magnetostatics.solver = espressomd.magnetostatics.DipolarP3M(
    prefactor=dip_lambda * lj_sigma ** 3 * kT,
    accuracy=1E-3
)

dipm_tot_calc = espressomd.observables.MagneticDipoleMoment(ids=particles.id)


def set_field(alpha):
    system.constraints.clear()

    H = alpha * kT / mu_0

    constraint = espressomd.constraints.HomogeneousMagneticField(
        H=[H, 0, 0]
    )

    system.constraints.add(constraint)

    return H


def load_snapshot(snapshot_path):
    data = np.load(snapshot_path)

    particles.pos = data["pos"]
    particles.v = data["v"]
    particles.dip = data["dip"]

    if "omega_body" in data:
        particles.omega_body = data["omega_body"]

    system.time = 0.0

    return float(data["alpha"])


def measure(alpha):
    H = set_field(alpha)

    system.integrator.run(relax_steps)

    mx_values = []

    for _ in range(measure_loops):
        system.integrator.run(measure_steps)
        mx_values.append(dipm_tot_calc.calculate()[0])

    mx = float(np.mean(mx_values))
    m_star = mx / N

    return H, mx, m_star


switching_rows = []
start_real_time = time.time()

interesting_starts = np.linspace(-8, 5, 35)

for start_alpha_target in interesting_starts:

    nearest = min(
        down_curve,
        key=lambda row: abs(row["alpha"] - start_alpha_target)
    )


    def alpha_to_snapshot_path(alpha):
        safe_alpha = str(round(alpha, 3)).replace("-", "m").replace(".", "p")
        return os.path.join(snapshots_dir, f"down_alpha_{safe_alpha}.npz")


    snapshot_path = nearest.get("snapshot_path", "")

    if not snapshot_path or not os.path.exists(snapshot_path):
        snapshot_path = alpha_to_snapshot_path(nearest["alpha"])

    if not os.path.exists(snapshot_path):
        print(f"No snapshot for alpha {nearest['alpha']}")
        print(f"Tried path: {snapshot_path}")
        continue

    alpha_start = load_snapshot(snapshot_path)
    m_start = nearest["M_star"]

    print(f"\nLoaded snapshot: alpha={alpha_start:.3f}, M*={m_start:.3f}")

    local_alphas = np.linspace(alpha_start, alpha_max, switch_points)

    switching_rows.append({
        "alpha_start": alpha_start,
        "alpha": alpha_start,
        "H": alpha_start * kT / mu_0,
        "Mx": m_start * N,
        "M_star": m_start,
        "up_M_star_at_alpha": get_up_value(alpha_start),
        "distance_to_up": abs(m_start - get_up_value(alpha_start)),
        "reached_up": False,
        "simulation_time": system.time,
        "real_seconds": time.time() - start_real_time,
    })

    for alpha in tqdm.tqdm(local_alphas[1:]):

        H, mx, m_star = measure(alpha)

        up_m = get_up_value(alpha)
        distance_to_up = abs(m_star - up_m)
        reached_up = distance_to_up <= up_tolerance

        switching_rows.append({
            "alpha_start": alpha_start,
            "alpha": alpha,
            "H": H,
            "Mx": mx,
            "M_star": m_star,
            "up_M_star_at_alpha": up_m,
            "distance_to_up": distance_to_up,
            "reached_up": reached_up,
            "simulation_time": system.time,
            "real_seconds": time.time() - start_real_time,
        })

        if reached_up:
            print(f"Reached up branch at alpha={alpha:.3f}, M*={m_star:.3f}")
            break


with open(switching_csv, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "alpha_start",
            "alpha",
            "H",
            "Mx",
            "M_star",
            "up_M_star_at_alpha",
            "distance_to_up",
            "reached_up",
            "simulation_time",
            "real_seconds",
        ]
    )

    writer.writeheader()
    writer.writerows(switching_rows)

print(f"Saved: {switching_csv}")


plt.figure(figsize=(12, 7))

plt.plot(
    [row["alpha"] for row in down_curve],
    [row["M_star"] for row in down_curve],
    "o-",
    linewidth=3,
    label="down branch"
)

plt.plot(
    [row["alpha"] for row in up_curve],
    [row["M_star"] for row in up_curve],
    "o-",
    linewidth=3,
    label="up branch"
)

for alpha_start in sorted(set(row["alpha_start"] for row in switching_rows)):
    local = [
        row for row in switching_rows
        if row["alpha_start"] == alpha_start
    ]

    plt.plot(
        [row["alpha"] for row in local],
        [row["M_star"] for row in local],
        "--",
        alpha=0.8,
        label=f"from {alpha_start:.2f}"
    )

plt.xlabel(r"$\alpha$")
plt.ylabel(r"$M^*$")
plt.title("Switching from saved down-branch snapshots")

plt.grid(True)
plt.legend(fontsize=8)

plt.savefig(switching_png, dpi=300)

print(f"Saved: {switching_png}")

plt.show()
