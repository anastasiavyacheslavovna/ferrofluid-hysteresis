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

mu_0 = 1.
N = 300
phi = 0.0262
dip_lambda = 3.
kT = 1.0
gamma = 1.0
dt = 0.02

box_size = (N * np.pi * 4. / 3. * (lj_sigma / 2.) ** 3. / phi) ** (1. / 3.)

system = espressomd.System(box_l=(box_size, box_size, box_size))
system.time_step = dt

system.non_bonded_inter[0, 0].lennard_jones.set_params(
    epsilon=lj_epsilon,
    sigma=lj_sigma,
    cutoff=lj_cut,
    shift="auto"
)

np.random.seed(seed=1)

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

equil_rounds = 5
equil_steps = 100

print("Equilibration...")

for i in tqdm.trange(equil_rounds):
    system.integrator.run(equil_steps)

dipm_tot_calc = espressomd.observables.MagneticDipoleMoment(ids=particles.id)

alphas = [0, 0.5, 1, 2, 4, 8]

magnetizations = np.full_like(alphas, np.nan, dtype=float)
magnetizations[0] = 0

loops_m = 50

print("Magnetization curve...")

for ndx, alpha in enumerate(tqdm.tqdm(alphas)):

    if alpha == 0:
        continue

    H_dipm = alpha * kT / mu_0
    H_field = [H_dipm, 0, 0]

    system.constraints.clear()

    H_constraint = espressomd.constraints.HomogeneousMagneticField(H=H_field)
    system.constraints.add(H_constraint)

    for _ in range(equil_rounds):
        system.integrator.run(equil_steps)

    magn_temp = np.full(loops_m, np.nan)

    for i in range(loops_m):
        system.integrator.run(10)
        magn_temp[i] = dipm_tot_calc.calculate()[0]

    magnetizations[ndx] = np.mean(magn_temp)

    print(f"alpha={alpha}, M={magnetizations[ndx]}")



def L(y):
    return np.cosh(y) / np.sinh(y) - 1 / y


def alpha_mean_field(alpha, dip_lambda, phi):
    chi_l = 8. * dip_lambda * phi
    return alpha + chi_l * L(alpha) + chi_l ** 2. / 16. * L(alpha) * (
        1. / alpha ** 2. - 1. / np.sinh(alpha) ** 2.
    )


y = np.arange(0.01, 10, 0.1)

plt.figure(figsize=(8, 8))
plt.ylim(-0.05, 1.05)

plt.xlabel(r"$\alpha$")
plt.ylabel(r"$M^*$")

plt.plot(y, L(y), label="Langevin function")

plt.plot(
    y,
    L(alpha_mean_field(y, dip_lambda, phi)),
    label="modified mean-field-theory"
)

plt.plot(
    alphas,
    magnetizations / N,
    "o",
    label="simulation results"
)

plt.legend()

plt.savefig(
    "/home/anastasia/espresso/ferrofluid-hysteresis/graphs/real_ferrofluid_simulation.png",
    dpi=300
)

print("Saved: real_ferrofluid_simulation.png")

plt.show()
