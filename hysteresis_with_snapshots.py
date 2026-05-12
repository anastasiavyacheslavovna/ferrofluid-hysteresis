import os

import csv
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

box_size = (N * np.pi * 4. / 3. * (lj_sigma / 2.) ** 3. / phi) ** (1. / 3.)

results_dir = "/home/anastasia/espresso/ferrofluid-hysteresis/results"
snapshots_dir = os.path.join(results_dir, "snapshots")

os.makedirs(results_dir, exist_ok=True)
os.makedirs(snapshots_dir, exist_ok=True)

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

mass = 1.0
f_max = 0.01 * lj_sigma * mass / system.time_step ** 2

system.integrator.set_steepest_descent(
    f_max=f_max,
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


def save_snapshot(alpha, phase):
    safe_alpha = str(round(alpha, 3)).replace("-", "m").replace(".", "p")
    path = os.path.join(snapshots_dir, f"{phase}_alpha_{safe_alpha}.npz")

    np.savez(
        path,
        alpha=alpha,
        phase=phase,
        pos=particles.pos,
        v=particles.v,
        dip=particles.dip,
        omega_body=particles.omega_body
    )

    return path


def set_field(alpha):
    system.constraints.clear()

    H_dipm = alpha * kT / mu_0
    H_field = [H_dipm, 0, 0]

    constraint = espressomd.constraints.HomogeneousMagneticField(H=H_field)
    system.constraints.add(constraint)

    return H_dipm


def measure_magnetization(alpha, phase, relax_steps=50, measure_loops=50, measure_steps=10):
    H = set_field(alpha)

    system.integrator.run(relax_steps)

    mx_values = []

    for _ in range(measure_loops):
        system.integrator.run(measure_steps)
        mx = dipm_tot_calc.calculate()[0]
        mx_values.append(mx)

    mx_mean = float(np.mean(mx_values))
    m_star = mx_mean / N

    return {
        "phase": phase,
        "simulation_time": system.time,
        "alpha": alpha,
        "H": H,
        "Mx": mx_mean,
        "M_star": m_star
    }


alpha_max = 8.0
points_per_branch = 61

# сначала насыщаем систему положительным полем
print("Saturation at positive field...")
set_field(alpha_max)
system.integrator.run(3000)

branch_down = np.linspace(alpha_max, -alpha_max, points_per_branch)
branch_up = np.linspace(-alpha_max, alpha_max, points_per_branch)

results = []

start_real_time = time.time()

print("Sweep down: +alpha_max -> -alpha_max")
for alpha in tqdm.tqdm(branch_down):
    row = measure_magnetization(alpha, phase="down")
    snapshot_path = save_snapshot(alpha, "down")
    row["snapshot_path"] = snapshot_path
    row["real_seconds"] = time.time() - start_real_time
    results.append(row)
    print(row)

print("Sweep up: -alpha_max -> +alpha_max")
for alpha in tqdm.tqdm(branch_up):
    row = measure_magnetization(alpha, phase="up")
    row["snapshot_path"] = ""
    row["real_seconds"] = time.time() - start_real_time
    results.append(row)
    print(row)


csv_path = "/home/anastasia/espresso/ferrofluid-hysteresis/results/hysteresis_data.csv"
png_path = "/home/anastasia/espresso/ferrofluid-hysteresis/graphs/hysteresis_curve.png"

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "phase",
            "simulation_time",
            "real_seconds",
            "alpha",
            "H",
            "Mx",
            "M_star",
            "snapshot_path"
        ]
    )
    writer.writeheader()
    writer.writerows(results)

print(f"Saved data: {csv_path}")

down = [row for row in results if row["phase"] == "down"]
up = [row for row in results if row["phase"] == "up"]

plt.figure(figsize=(8, 8))

plt.plot(
    [row["alpha"] for row in down],
    [row["M_star"] for row in down],
    "o-",
    label="sweep down"
)

plt.plot(
    [row["alpha"] for row in up],
    [row["M_star"] for row in up],
    "o-",
    label="sweep up"
)

plt.xlabel(r"$\alpha$")
plt.ylabel(r"$M^*$")
plt.title("Hysteresis curve")
plt.legend()
plt.grid(True)

plt.savefig(png_path, dpi=300)
print(f"Saved graph: {png_path}")

plt.show()
