import csv
import matplotlib.pyplot as plt


csv_path = "/home/anastasia/espresso/ferrofluid-hysteresis/results/hysteresis_data.csv"
png_path = "/home/anastasia/espresso/ferrofluid-hysteresis/graphs/magnetization_vs_time.png"

time_values = []
m_values = []
phase_values = []

with open(csv_path, "r") as file:
    reader = csv.DictReader(file)

    for row in reader:
        time_values.append(float(row["simulation_time"]))
        m_values.append(float(row["M_star"]))
        phase_values.append(row["phase"])


down_time = []
down_m = []

up_time = []
up_m = []

for t, m, phase in zip(time_values, m_values, phase_values):

    if phase == "down":
        down_time.append(t)
        down_m.append(m)

    elif phase == "up":
        up_time.append(t)
        up_m.append(m)


plt.figure(figsize=(10, 6))

plt.plot(
    down_time,
    down_m,
    linewidth=2.5,
    label="sweep down"
)

plt.plot(
    up_time,
    up_m,
    linewidth=2.5,
    label="sweep up"
)

plt.xlabel("Simulation time")
plt.ylabel(r"$M^*$")

plt.title("Magnetization vs simulation time")

plt.grid(True)
plt.legend()

plt.savefig(png_path, dpi=300)

print(f"Saved graph: {png_path}")

plt.show()
