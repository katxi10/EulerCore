# 2D-1 – MAC-Gitter und diskrete Operatoren

## Anordnung (Harlow & Welch 1965)

    p  Zellmitten   (nx + 2g)     × (ny + 2g)
    u  x-Flächen    (nx + 2g + 1) × (ny + 2g)    u[i,j] = linke Fläche von Zelle (i,j)
    v  y-Flächen    (nx + 2g)     × (ny + 2g + 1) v[i,j] = untere Fläche von Zelle (i,j)

`Grid2D` besteht aus zwei `Grid1D` (`grid.x`, `grid.y`). Die Interior-Slices (`p_interior`, `u_interior`, `v_interior`) enthalten bei u und v die Randflächen. Skizze: `output/mac_operators_2d/layout.png`.

## Operatoren (`mac2d.py`)

| Operator | Abbildung | Stencil |
|---|---|---|
| D (Divergenz) | Flächen → Zellen | (u_{i+1,j} − u_{i,j})/Δx + (v_{i,j+1} − v_{i,j})/Δy |
| G (Gradient) | Zellen → Flächen | ((p_{i,j} − p_{i−1,j})/Δx, (p_{i,j} − p_{i,j−1})/Δy) |
| L (Laplace) | Zellen → Zellen | 5-Punkt |

- **D·G = L exakt**, und die Matrix ist die Kronecker-Summe der 1D-Matrizen: L = L_x ⊗ I_y + I_x ⊗ L_y (getestet für periodisch, Neumann, Dirichlet und Kanal mit Dirichlet/Neumann in x und periodisch in y).
- **G = −Dᵀ** (Summation by Parts, periodisch getestet): Gradient und Divergenz sind adjungiert. Deshalb ist die Projektion orthogonal, und der Druck leistet keine Arbeit am divergenzfreien Feld. Das wird in 2D-3 für die Energieerhaltung wichtig.
- Diskreter Gauß: Σ D(u,v) ΔxΔy = Nettoausfluss über die vier Ränder.
- Genauigkeit: exakt für lineare Felder (G, D) bzw. quadratische (L), sonst 2. Ordnung (beobachtet 2,00 in der Maximumnorm bis N = 256).

## Warum versetzt: das Schachbrett

Kollokierter Gradient (p_{i+1} − p_{i−1})/(2Δx) ist für p = (−1)^{i+j} **null**. Der Druck übt dann keine Kraft aus und wird von der Projektion nicht kontrolliert. Eigenwerte pro Richtung (h = Δx, θ = kh):

    exakt         −θ²/h²
    MAC           −4 sin²(θ/2)/h²   monoton, nur θ = 0 gibt 0
    kollokiert    −sin²(θ)/h²        → 0 bei θ = π (Schachbrett)

Getestet: Periodisch mit geradem N hat der MAC-Laplace genau einen Nullraum-Vektor (Konstante), der kollokierte „breite“ Laplace D_c G_c vier (Konstante plus drei Schachbrettmoden). Rhie-Chow (OpenFOAM, STAR-CCM+) dämpft genau diese Moden im kollokierten Ansatz.

## Ghost-Zellen in 2D

`fill_ghosts_p(p, grid, ((left, right), (bottom, top)))` wendet die 1D-Spiegelungen aus `poisson.py` je Achse an: x über die transponierte Ansicht `p.T`, danach y. Die Ecken werden dabei konsistent gefüllt, von den 5-Punkt-Operatoren aber nicht benutzt. Die Operatoren füllen Ghosts nur, wenn `bc` übergeben wird. Mit `bc=None` nutzen sie die vorhandenen Werte, z. B. exakt gesetzte in Tests. `fill_periodic_uv` setzt die periodischen Ghost- und Duplikatflächen für u und v.
