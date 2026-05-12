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
points_per_branch = 25

relax_steps = 50
measure_loops = 50
measure_steps = 10

start_alphas = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4]

switch_points = 20
up_tolerance = 0.04

results_dir = "/home/anastasia/espresso/ferrofluid-hysteresis/results"
os.makedirs(results_dir, exist_ok=True)


box_size = (N * np.pi * 4. / 3. * (lj_sigma / 2.) ** 3. / phi) ** (1. / 3.)

system = espressomd.System(box_l=(box_size, box_size, box_size))
system.time_step = dt

system.non_bonded_inter[0, 0].lennard_jones.set_params(
    epsilon=lj_epsilon,
    sigma=lj_sigma,
    cutoff=lj_cut,
    shift="auto"
)

np.random.seed(1)

dip_phi = 2 * np.pi * np.random.random((N, 1))
dip_cos_theta = 2 * np.random.random((N, 1)) - 1
dip_sin_theta = np.sin(np.arccos(dip_cos_theta))

dip = np.hstack((
    dip_sin_theta * np.sin(dip_phi),
    dip_sin_theta * np.cos(dip_phi),
    dip_cos_theta
))

pos = box_size * np.random.random((N, 3))

particles = system.part.add(
    pos=pos,
    rotation=N * [(True, True, True)],
    dip=dip
)

system.integrator.set_steepest_descent(
    f_max=0.01 * lj_sigma / system.time_step ** 2,
    gamma=0.1,
    max_displacement=0.05
)

print("Initial minimization...")
system.integrator.run(2000)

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


def get_up_value(alpha, up_curve):
    up_alphas = np.array([row["alpha"] for row in up_curve])
    up_m = np.array([row["M_star"] for row in up_curve])
    return np.interp(alpha, up_alphas, up_m)


alpha_down = np.linspace(alpha_max, -alpha_max, points_per_branch)
alpha_up = np.linspace(-alpha_max, alpha_max, points_per_branch)

base_rows = []

print("Saturation at +alpha_max...")
set_field(alpha_max)
system.integrator.run(3000)

print("Building down branch...")
down_curve = []

for alpha in tqdm.tqdm(alpha_down):
    H, mx, m_star = measure(alpha)

    row = {
        "phase": "down",
        "alpha": float(alpha),
        "H": float(H),
        "Mx": float(mx),
        "M_star": float(m_star),
        "simulation_time": float(system.time),
    }

    down_curve.append(row)
    base_rows.append(row)

print("Building up branch...")
up_curve = []

for alpha in tqdm.tqdm(alpha_up):
    H, mx, m_star = measure(alpha)

    row = {
        "phase": "up",
        "alpha": float(alpha),
        "H": float(H),
        "Mx": float(mx),
        "M_star": float(m_star),
        "simulation_time": float(system.time),
    }

    up_curve.append(row)
    base_rows.append(row)


switching_rows = []

start_real_time = time.time()

print("Switching trajectories...")

for alpha_start in start_alphas:
    print(f"\nStart from down branch: alpha = {alpha_start}")

    set_field(alpha_max)
    system.integrator.run(3000)

    for alpha in alpha_down:
        H, mx, m_star = measure(alpha)

        if alpha <= alpha_start:
            break

    local_alphas = np.linspace(alpha_start, alpha_max, switch_points)

    for alpha in local_alphas:
        H, mx, m_star = measure(alpha)

        up_m = get_up_value(alpha, up_curve)
        distance_to_up = abs(m_star - up_m)

        reached_up = distance_to_up <= up_tolerance

        switching_rows.append({
            "alpha_start": float(alpha_start),
            "alpha": float(alpha),
            "H": float(H),
            "Mx": float(mx),
            "M_star": float(m_star),
            "up_M_star_at_alpha": float(up_m),
            "distance_to_up": float(distance_to_up),
            "reached_up": reached_up,
            "simulation_time": float(system.time),
            "real_seconds": float(time.time() - start_real_time),
        })

        if reached_up:
            print(f"Reached up branch at alpha = {alpha:.3f}, M* = {m_star:.3f}")
            break


base_csv = os.path.join(results_dir, "base_hysteresis_for_switching.csv")
switch_csv = os.path.join(results_dir, "switching_from_down.csv")

with open(base_csv, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "phase",
            "alpha",
            "H",
            "Mx",
            "M_star",
            "simulation_time",
        ]
    )
    writer.writeheader()
    writer.writerows(base_rows)

with open(switch_csv, "w", newline="") as file:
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

print(f"Saved: {base_csv}")
print(f"Saved: {switch_csv}")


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

for alpha_start in start_alphas:
    local = [
        row for row in switching_rows
        if row["alpha_start"] == alpha_start
    ]

    plt.plot(
        [row["alpha"] for row in local],
        [row["M_star"] for row in local],
        "--",
        alpha=0.7,
        label=f"from {alpha_start}"
    )

plt.xlabel(r"$\alpha$")
plt.ylabel(r"$M^*$")
plt.title("Switching from down branch to up branch")

plt.grid(True)
plt.legend(fontsize=8)

png_path = os.path.join(results_dir, "switching_from_down.png")
plt.savefig(png_path, dpi=300)

print(f"Saved: {png_path}")

plt.show()
