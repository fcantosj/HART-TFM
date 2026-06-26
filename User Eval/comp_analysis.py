"""
HART Study — Bloque COMP (comparación entre versiones)
1. Valida la escala COMP1+COMP3+COMP4 (Cronbach's alpha)
2. Agrega esos 3 ítems en un índice de preferencia
3. Contrasta el índice y COMP2 contra el punto neutro de la escala (3)
   mediante Wilcoxon signed-rank (one-sample equivalente)
"""

import os
import pandas as pd
import pingouin as pg
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 0. Carpetas de salida
# ---------------------------------------------------------------------------

os.makedirs("output/figures", exist_ok=True)
os.makedirs("output/results", exist_ok=True)

NEUTRO = 3  # punto neutro de la escala Likert 1-5

# ---------------------------------------------------------------------------
# 1. Cargar datos
# ---------------------------------------------------------------------------

df = pd.read_csv("evaluación.csv")

comp_cols = ["COMP1", "COMP2", "COMP3", "COMP4"]
for col in comp_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=comp_cols)
n = len(df)

lines = []

# ---------------------------------------------------------------------------
# 2. Descriptivos
# ---------------------------------------------------------------------------

lines.append("=" * 50)
lines.append("DESCRIPTIVOS — BLOQUE COMP")
lines.append("=" * 50)
lines.append(f"N = {n}")
for col in comp_cols:
    lines.append(
        f"  {col}: media={df[col].mean():.2f}  mediana={df[col].median():.2f}  "
        f"SD={df[col].std():.2f}"
    )

# ---------------------------------------------------------------------------
# 3. Fiabilidad de la escala COMP1 + COMP3 + COMP4
# ---------------------------------------------------------------------------

alpha_result = pg.cronbach_alpha(data=df[["COMP1", "COMP3", "COMP4"]])
alpha = alpha_result[0]
ci = alpha_result[1]

lines.append("\n" + "=" * 50)
lines.append("FIABILIDAD — COMP1 + COMP3 + COMP4")
lines.append("=" * 50)
lines.append(f"  Cronbach's alpha = {alpha:.3f}  (IC95%: {ci[0]:.3f} - {ci[1]:.3f})")

if alpha >= 0.70:
    lines.append("  → Fiabilidad ACEPTABLE (α ≥ .70). Se agregan los 3 ítems en un índice.")
else:
    lines.append("  → Fiabilidad INSUFICIENTE (α < .70). Revisar ítems antes de agregar "
                  "o analizar cada uno por separado.")

# ---------------------------------------------------------------------------
# 4. Índice de preferencia (media de COMP1, COMP3, COMP4)
# ---------------------------------------------------------------------------

df["indice_preferencia"] = df[["COMP1", "COMP3", "COMP4"]].mean(axis=1)

lines.append("\n" + "=" * 50)
lines.append("ÍNDICE DE PREFERENCIA (media COMP1+COMP3+COMP4)")
lines.append("=" * 50)
lines.append(f"  Media   : {df['indice_preferencia'].mean():.2f}")
lines.append(f"  Mediana : {df['indice_preferencia'].median():.2f}")
lines.append(f"  SD      : {df['indice_preferencia'].std():.2f}")

# ---------------------------------------------------------------------------
# 5. Wilcoxon — índice de preferencia contra el punto neutro (3)
# ---------------------------------------------------------------------------

wilcoxon_pref = pg.wilcoxon(df["indice_preferencia"] - NEUTRO, alternative="greater")
W_pref   = wilcoxon_pref["W_val"].values[0]
p_pref   = wilcoxon_pref["p_val"].values[0]
r_pref   = wilcoxon_pref["RBC"].values[0]
cles_pref = wilcoxon_pref["CLES"].values[0]

lines.append("\n" + "=" * 50)
lines.append("WILCOXON — ¿Prefieren la versión personalizada? (índice vs. neutro=3)")
lines.append("=" * 50)
lines.append(f"  W    = {W_pref:.3f}")
lines.append(f"  p    = {p_pref:.4f} {'***' if p_pref < 0.001 else '**' if p_pref < 0.01 else '*' if p_pref < 0.05 else '(n.s.)'}")
lines.append(f"  RBC  = {r_pref:.3f}")
lines.append(f"  CLES = {cles_pref:.3f}")
lines.append(f"\n  Tabla completa:")
lines.append(wilcoxon_pref.to_string())

# ---------------------------------------------------------------------------
# 6. Wilcoxon — COMP2 contra el punto neutro (3) — consciencia de la diferencia
# ---------------------------------------------------------------------------

wilcoxon_comp2 = pg.wilcoxon(df["COMP2"] - NEUTRO, alternative="greater")
W_c2   = wilcoxon_comp2["W_val"].values[0]
p_c2   = wilcoxon_comp2["p_val"].values[0]
r_c2   = wilcoxon_comp2["RBC"].values[0]
cles_c2 = wilcoxon_comp2["CLES"].values[0]

lines.append("\n" + "=" * 50)
lines.append("WILCOXON — ¿Notaron la diferencia? (COMP2 vs. neutro=3)")
lines.append("=" * 50)
lines.append(f"  W    = {W_c2:.3f}")
lines.append(f"  p    = {p_c2:.4f} {'***' if p_c2 < 0.001 else '**' if p_c2 < 0.01 else '*' if p_c2 < 0.05 else '(n.s.)'}")
lines.append(f"  RBC  = {r_c2:.3f}")
lines.append(f"  CLES = {cles_c2:.3f}")
lines.append(f"\n  Tabla completa:")
lines.append(wilcoxon_comp2.to_string())

# ---------------------------------------------------------------------------
# 7. Resumen para el TFM
# ---------------------------------------------------------------------------

lines.append("\n" + "=" * 50)
lines.append("RESUMEN PARA EL TFM")
lines.append("=" * 50)

p_pref_str = "< .001" if p_pref < 0.001 else f"= {p_pref:.3f}"
p_c2_str   = "< .001" if p_c2 < 0.001 else f"= {p_c2:.3f}"

summary_pref = (
    f"A Wilcoxon signed-rank test compared the aggregated preference index "
    f"(COMP1, COMP3, COMP4; Cronbach's α = {alpha:.2f}) against the scale's "
    f"neutral midpoint. Participants rated the personalized version "
    f"significantly more favorably (Mdn = {df['indice_preferencia'].median():.1f}) "
    f"than the neutral reference point, W = {W_pref:.1f}, p {p_pref_str}, r = {r_pref:.2f}."
    if p_pref < 0.05 else
    f"A Wilcoxon signed-rank test found no significant preference for the "
    f"personalized version over the scale's neutral midpoint "
    f"(Mdn = {df['indice_preferencia'].median():.1f}), W = {W_pref:.1f}, "
    f"p {p_pref_str}, r = {r_pref:.2f}."
)

summary_c2 = (
    f"Similarly, participants clearly noticed the difference between versions "
    f"(COMP2, Mdn = {df['COMP2'].median():.1f}), significantly above the neutral "
    f"midpoint, W = {W_c2:.1f}, p {p_c2_str}, r = {r_c2:.2f}."
    if p_c2 < 0.05 else
    f"However, participants did not clearly notice a difference between versions "
    f"(COMP2, Mdn = {df['COMP2'].median():.1f}), W = {W_c2:.1f}, p {p_c2_str}, r = {r_c2:.2f}."
)

lines.append(summary_pref)
lines.append(summary_c2)

# ---------------------------------------------------------------------------
# 8. Imprimir y guardar resultados
# ---------------------------------------------------------------------------

output_text = "\n".join(lines)
print(output_text)

with open("output/results/comp_analysis.txt", "w", encoding="utf-8") as f:
    f.write(output_text)
print("\nResultados guardados: output/results/comp_analysis.txt")

# ---------------------------------------------------------------------------
# 9. Visualización
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Bloque COMP — Comparación entre versiones", fontsize=13)

# Boxplot de los 4 ítems individuales
axes[0].boxplot(
    [df[c] for c in comp_cols],
    tick_labels=comp_cols,
    patch_artist=True,
    boxprops=dict(facecolor="#D0E8FF"),
    medianprops=dict(color="#0057B8", linewidth=2),
)
axes[0].axhline(NEUTRO, color="gray", linewidth=0.8, linestyle="--", label="Punto neutro")
axes[0].set_ylabel("Puntuación (1–5)")
axes[0].set_ylim(0.5, 5.5)
axes[0].set_title("Distribución por ítem")
axes[0].legend(fontsize=8)
axes[0].grid(axis="y", alpha=0.3)

# Boxplot del índice agregado vs COMP2
axes[1].boxplot(
    [df["indice_preferencia"], df["COMP2"]],
    tick_labels=["Índice preferencia\n(COMP1+3+4)", "COMP2\n(consciencia)"],
    patch_artist=True,
    boxprops=dict(facecolor="#FFE0B2"),
    medianprops=dict(color="#E65100", linewidth=2),
)
axes[1].axhline(NEUTRO, color="gray", linewidth=0.8, linestyle="--", label="Punto neutro")
axes[1].set_ylabel("Puntuación (1–5)")
axes[1].set_ylim(0.5, 5.5)
axes[1].set_title("Índice agregado vs. consciencia de diferencia")
axes[1].legend(fontsize=8)
axes[1].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("output/figures/comp_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
print("Gráfico guardado: output/figures/comp_analysis.png")