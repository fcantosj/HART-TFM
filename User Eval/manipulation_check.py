"""
HART Study — Manipulation Check
Wilcoxon signed-rank test para comparar percepción de relevancia
entre la condición sin personalización (sinPP) y con personalización (conPP).
"""

import os
import pandas as pd
import pingouin as pg
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------
# 0. Carpetas de salida
# ---------------------------------------------------------------------------

os.makedirs("output/figures", exist_ok=True)
os.makedirs("output/results", exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Cargar datos
# ---------------------------------------------------------------------------

df = pd.read_csv("datos.csv")
df["sinPP"] = pd.to_numeric(df["sinPP"], errors="coerce")
df["conPP"]  = pd.to_numeric(df["conPP"],  errors="coerce")
df = df.dropna(subset=["sinPP", "conPP"])

sinPP = df["sinPP"]
conPP = df["conPP"]
n     = len(df)

# ---------------------------------------------------------------------------
# 2. Estadísticos descriptivos
# ---------------------------------------------------------------------------

lines = []

lines.append("=" * 50)
lines.append("DESCRIPTIVOS")
lines.append("=" * 50)
lines.append(f"N = {n}")
lines.append(f"\nSin personalización (sinPP):")
lines.append(f"  Media   : {sinPP.mean():.2f}")
lines.append(f"  Mediana : {sinPP.median():.2f}")
lines.append(f"  SD      : {sinPP.std():.2f}")
lines.append(f"\nCon personalización (conPP):")
lines.append(f"  Media   : {conPP.mean():.2f}")
lines.append(f"  Mediana : {conPP.median():.2f}")
lines.append(f"  SD      : {conPP.std():.2f}")

# ---------------------------------------------------------------------------
# 3. Wilcoxon signed-rank test (pingouin — evita el nan de scipy)
# ---------------------------------------------------------------------------

wilcoxon_pg = pg.wilcoxon(sinPP, conPP, alternative="less")

W   = wilcoxon_pg["W_val"].values[0]
p   = wilcoxon_pg["p_val"].values[0]
r   = wilcoxon_pg["RBC"].values[0]
cles = wilcoxon_pg["CLES"].values[0]

lines.append("\n" + "=" * 50)
lines.append("WILCOXON SIGNED-RANK TEST")
lines.append("=" * 50)
lines.append(f"  W    = {W:.3f}")
lines.append(f"  p    = {p:.4f} {'***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else '(n.s.)'}")
lines.append(f"  RBC  = {r:.3f}  (rank-biserial correlation — tamaño del efecto)")
lines.append(f"  CLES = {cles:.3f} (probabilidad de que conPP > sinPP para un participante al azar)")
lines.append(f"\n  Tabla completa (pingouin):")
lines.append(wilcoxon_pg.to_string())

# ---------------------------------------------------------------------------
# 4. Resumen para el TFM
# ---------------------------------------------------------------------------

lines.append("\n" + "=" * 50)
lines.append("RESUMEN PARA EL TFM")
lines.append("=" * 50)

p_str = "< .001" if p < 0.001 else f"= {p:.3f}"

if p < 0.05:
    summary = (
        f"A Wilcoxon signed-rank test indicated that participants rated "
        f"the relevance of trivia questions significantly higher in the "
        f"adaptive condition (Mdn = {conPP.median():.1f}) than in the "
        f"non-adaptive condition (Mdn = {sinPP.median():.1f}), "
        f"W = {W:.1f}, p {p_str}, r = {r:.2f}."
    )
else:
    summary = (
        f"A Wilcoxon signed-rank test found no significant difference "
        f"between the adaptive condition (Mdn = {conPP.median():.1f}) "
        f"and the non-adaptive condition (Mdn = {sinPP.median():.1f}), "
        f"W = {W:.1f}, p {p_str}, r = {r:.2f}."
    )

lines.append(summary)

# ---------------------------------------------------------------------------
# 5. Imprimir y guardar resultados
# ---------------------------------------------------------------------------

output_text = "\n".join(lines)
print(output_text)

with open("output/results/manipulation_check.txt", "w", encoding="utf-8") as f:
    f.write(output_text)
print("\nResultados guardados: output/results/manipulation_check.txt")

# ---------------------------------------------------------------------------
# 6. Visualización
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Manipulation Check — Perceived relevance of trivia", fontsize=13)

# Boxplot comparativo
axes[0].boxplot(
    [sinPP, conPP],
    tick_labels=["Without Personalization", "With Personalization"],
    patch_artist=True,
    boxprops=dict(facecolor="#D0E8FF"),
    medianprops=dict(color="#0057B8", linewidth=2),
)
axes[0].set_ylabel("Score (1–5)")
axes[0].set_ylim(0.5, 5.5)
axes[0].set_title("Condition Distribution")
axes[0].grid(axis="y", alpha=0.3)

# Barras de diferencias individuales
diferencias = conPP.values - sinPP.values
colors = ["#2ECC71" if d > 0 else "#E74C3C" if d < 0 else "#95A5A6" for d in diferencias]
axes[1].bar(range(len(diferencias)), diferencias, color=colors, edgecolor="white")
axes[1].axhline(0, color="black", linewidth=0.8, linestyle="--")
axes[1].set_xlabel("Participant")
axes[1].set_ylabel("Difference (conPP − sinPP)")
axes[1].set_title("Individual Differences by Participant")
axes[1].grid(axis="y", alpha=0.3)

legend_elements = [
    Patch(facecolor="#2ECC71", label="Improvement with PP"),
    Patch(facecolor="#E74C3C", label="Worsening with PP"),
    Patch(facecolor="#95A5A6", label="No change"),
]
axes[1].legend(handles=legend_elements, fontsize=9)

plt.tight_layout()
plt.savefig("output/figures/manipulation_check.png", dpi=150, bbox_inches="tight")
plt.show()
print("Gráfico guardado: output/figures/manipulation_check.png")