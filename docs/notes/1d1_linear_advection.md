# 1D-1 – Lineare Advektion

∂φ/∂t + a ∂φ/∂x = 0, periodisch auf [0, 1], a = 1, eine Periode (t = 1) → exakte Lösung = Anfangszustand.

## Aufbau im Code

    advection_rhs:  fill_periodic → reconstruct (φ_L, φ_R) → upwind_flux → −(F[1:] − F[:-1])/Δx
    solve_advection: Zeitschleife mit euler / ssprk2 / ssprk3 aus timestepping.py

Rekonstruktion und numerischer Fluss sind getrennt. Für Burgers (1D-2) bleibt die Rekonstruktion gleich, nur der Fluss wird ein Riemann-Löser (Godunov/Rusanov).

## Verfahren und modifizierte Gleichung

| Verfahren | Flächenwert (a > 0) | führender Fehler | Charakter |
|---|---|---|---|
| Upwind | φ_i | (aΔx/2)(1−ν) φ_xx | diffusiv, 1. Ordnung, bei ν = 1 exakt |
| Zentral | ½(φ_i + φ_{i+1}) | ∝ Δx² φ_xxx | dispersiv; mit Euler instabil (\|G\| = \|1 − iν sin θ\| > 1) |
| QUICK | ⁶⁄₈φ_i + ³⁄₈φ_{i+1} − ⅛φ_{i−1} | ∝ Δx² φ_xxx (kleiner) | dispersiv, Über-/Unterschwinger |
| MUSCL + Limiter | φ_i + ½ψ(Δ₋, Δ₊) | 2. Ordnung im Glatten | TVD, keine neuen Extrema |

Godunov-Theorem: Lineare monotone Verfahren sind höchstens 1. Ordnung. Der Limiter macht MUSCL nichtlinear und umgeht so das Theorem.

Limiter in Steigungsform (ψ = 0 bei Vorzeichenwechsel von Δ₋, Δ₊):
- minmod: betragskleinere Steigung (am diffusivsten)
- van Leer: 2Δ₋Δ₊/(Δ₋+Δ₊)
- superbee: max(minmod(2Δ₋, Δ₊), minmod(Δ₋, 2Δ₊)) (am kompressivsten, macht glatte Profile eckig)

## Ergebnisse (`cases/advection_1d.py`, CFL = 0.5)

Glatter Gauß σ = 0.1, L1-Fehler nach einer Periode:

| Verfahren | N = 100 | N = 800 | beobachtete Ordnung (400→800) |
|---|---|---|---|
| Upwind (Euler) | 5.9e-2 | 1.0e-2 | 0.92 |
| Zentral (RK3) | 1.3e-2 | 2.0e-4 | 2.00 |
| QUICK (RK3) | 3.4e-3 | 4.9e-5 | 2.01 |
| MUSCL minmod (RK3) | 1.7e-2 | 5.0e-4 | 1.84 |
| MUSCL van Leer (RK3) | 7.9e-3 | 1.7e-4 | 1.96 |

Beobachtungen:
- **Vorasymptotik bei Upwind:** Mit σ = 0.05 erreicht Upwind bis N = 800 nur Ordnung 0.4–0.76. Die numerische Diffusion D ≈ aΔx/2 verbreitert den Puls um √(2Dt), was größer ist als der Puls selbst. Asymptotisch wird es erst bei √(Δx) ≪ σ, deshalb läuft die Konvergenzstudie mit σ = 0.1.
- **Upwind mit Euler ist genauer als mit RK3:** Der Zeitfehler von Euler kompensiert teilweise den Raumfehler, daher der Faktor (1 − ν). Bei ν = 1 ist das Ergebnis exakt (reine Verschiebung um eine Zelle, getestet). RK3 hat diese Kompensation nicht.
- **Limiter kappen Extrema:** Am Maximum des Gaußpulses wird ψ = 0, die Ordnung sinkt dort lokal auf 1. Der Effekt nimmt mit N ab, deshalb nähert sich die L1-Ordnung erst langsam der 2.
- **Rechteckpuls:** Zentral, QUICK und das unlimitierte MUSCL schwingen über (bis 1.35 bzw. −0.37 bei N = 100). Die TVD-Limiter bleiben in [0, 1] (getestet für Euler, RK2 und RK3), und superbee hält die Kanten am schärfsten.
- **Konvergenzordnung bei Unstetigkeiten:** Für das Rechteck ist die L1-Ordnung bei allen Verfahren < 1 (ca. ½ für Upwind, ca. ⅔ für die Verfahren 2. Ordnung, ≈ 1 für superbee). Unstetigkeiten begrenzen die Ordnung.

## SSP-Runge-Kutta

SSP-RK2/3 sind konvexe Kombinationen von Euler-Schritten. TVD-Eigenschaft und Beschränktheit von Euler übertragen sich daher bei gleicher CFL-Grenze. Das zentrale Verfahren braucht RK3, weil dessen Stabilitätsgebiet die imaginäre Achse bis ≈ √3 enthält. Euler und RK2 enthalten sie nicht.
