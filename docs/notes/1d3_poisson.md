# 1D-3 – Poisson-Gleichung d²p/dx² = f

## Elliptisch statt hyperbolisch

Jeder Punkt hängt von allen anderen ab: Man braucht eine globale Lösung, kein Zeitmarschieren. Physikalisch ist das der Grenzfall c → ∞ des inkompressiblen Fluids. In 2D/3D wird der Poisson-Löser der teuerste Teil des Codes.

## FV-Diskretisierung

Integration über Zelle i, ein Gradientenfluss pro Fläche:

    (p_{i−1} − 2p_i + p_{i+1}) / Δx² = f̄_i

Teleskopsumme → diskreter Gauß: Σ (Lp)_i Δx = p'(x_R) − p'(x_L) (getestet).

## Randbedingungen (Rand = Fläche)

| Art | Ghost-Zelle (Schicht k, Abstand s = (k+½)Δx) | Diagonale der Randzeile |
|---|---|---|
| Dirichlet p = g | 2g − p_k (ungerade Spiegelung) | −3/Δx² |
| Neumann dp/dx = g | p_k ∓ 2sg (links/rechts) | −1/Δx² |
| periodisch | Wrap | −2/Δx² |

Für lineare Funktionen sind die Spiegelungen exakt (getestet). Inhomogene Randwerte kommen per Lifting auf die rechte Seite: L_inhom(p) = L_hom(p) + L_inhom(0). Dadurch bleibt der Operator linear, was CG voraussetzt.

**Superkonvergenz am Dirichlet-Rand:** Für p = x² liefert die Randzelle 1,5 statt 2, also einen O(1)-Abschneidefehler unabhängig von Δx. Trotzdem ist der globale Fehler O(Δx²) (beobachtet 2,00 in L1 und L∞). Ein Fehler in einer einzelnen Zelle wirkt über die Greensche Funktion nur mit Gewicht O(Δx²).

## Singuläre Probleme (Neumann | Neumann, periodisch)

- Nullraum = Konstanten, die Matrix ist symmetrisch negativ semidefinit (getestet).
- Lösbarkeit: Σ f_i Δx = g_R − g_L muss **diskret** gelten. Mit f als Zellmittel ist das bis auf Rundungsfehler erfüllt. Mit Punktwerten f(x_i) fehlt O(Δx²) → `solve_poisson` wirft einen Fehler, außer `enforce_compatibility=True` (zieht den Defekt als Mittelwert ab).
- Freie Konstante: mean(p) = 0. Der direkte Löser fixiert dazu Zelle 0 (die gestrichene Zeile ist linear abhängig) und verschiebt danach.

## Löser (alle hinter `solve_poisson(rhs, grid, bc, method)`)

Iterationen bis relatives Residuum 1e-8, Dirichlet | Dirichlet:

| N | Jacobi | Gauss-Seidel (rot-schwarz) | SOR (ω_opt) | CG |
|---|---|---|---|---|
| 16 | 842 | 430 | 56 | 16 |
| 64 | 11 801 | 6 037 | 214 | 64 |
| 128 | 43 765 | 22 425 | 420 | 128 |
| 512 | – | – | 1 621 | 512 |

- Jacobi: ρ = cos(πΔx) ≈ 1 − π²Δx²/2 → ~N² Iterationen. Gauss-Seidel: ρ_GS = ρ_J² → halb so viele. Der Fehler in glatten Moden stirbt am langsamsten, das ist die Motivation für Multigrid.
- SOR mit ω_opt = 2/(1 + sin πΔx): ~N.
- CG: terminiert nach so vielen Schritten, wie die rechte Seite **verschiedene Eigenwerte** anregt. Bei Dirichlet sind das N, bei Neumann N−1, periodisch etwa N/2 (Sinus- und Cosinus-Mode teilen sich einen Eigenwert). Ist die rechte Seite ein Eigenvektor (periodisch cos 2πx), reicht 1 Iteration. Das Residuum fällt nicht monoton, weil CG den Fehler in der Energienorm minimiert.
- Rot-Schwarz-Ordnung: Alle Zellen einer Farbe sind unabhängig voneinander, das Update ist also vektorisierbar und GPU-tauglich, bei derselben Rate wie lexikographisches GS.

## Falle: Jacobi und die Schachbrettmode

v_i = (−1)^i erfüllt L v = 2D v → Eigenwert −1 der Jacobi-Iterationsmatrix I − D⁻¹L. Der Fehler in dieser Mode oszilliert, ohne abzuklingen.
- **Neumann | Neumann:** gilt für jedes N, auch in den Randzellen (D = −1/Δx², (Lv)₀ = −2/Δx²). Reines Jacobi konvergiert nicht.
- **Periodisch:** nur für gerades N, und nur wenn die rechte Seite die Nyquist-Mode enthält. Glatte Fourier-Moden sind diskret orthogonal dazu, eine zufällige rechte Seite nicht.
- **Abhilfe:** gedämpftes Jacobi (ω = 0,8 oder ⅔). Das ist der klassische Glätter in Multigrid.

## Diskretisierungsfehler (direkter Löser)

Ordnung 2,00 für alle Randbedingungen bis N = 512. DD, ND und DN haben exakt denselben Fehler: sin(πx_i) an den Zellmitten ist ein Eigenvektor des diskreten Operators, und das Zellmittel von sin(πx) ist proportional dazu. Der Fehler ist deshalb c·sin(πx_i) mit demselben c, also nur der Unterschied zwischen diskretem und kontinuierlichem Eigenwert. Der lineare Anteil der Testfunktion wird exakt getroffen.
