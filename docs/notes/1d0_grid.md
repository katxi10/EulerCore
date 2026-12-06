# 1D-0 – Zellzentrierte Finite Volumen und das 1D-Gitter

## Zellmittelwerte und exakte Bilanz

Unbekannt sind Zellmittelwerte φ̄_i = (1/Δx) ∫_{x_{i−½}}^{x_{i+½}} φ dx. Integration von ∂φ/∂t + ∂F/∂x = 0 über eine Zelle liefert exakt

    dφ̄_i/dt = −(F_{i+½} − F_{i−½}) / Δx

Die Näherung steckt allein im numerischen Fluss F_{i±½}, der aus den Zellmittelwerten rekonstruiert werden muss (ab 1D-1).

## Diskrete Konservativität

Summe über alle Zellen → Teleskopsumme:

    d/dt Σ φ̄_i Δx = −(F_{N+½} − F_{½})

Gilt nur, wenn jede Fläche **genau einen** Fluss hat, den beide Nachbarzellen verwenden. Deshalb: ein eigenes Flächen-Array `F` der Länge `n_total + 1`, Update als `F[1:] - F[:-1]`. Test: `test_flux_difference_telescopes`.

## Ghost-Zellen

Randbedingungen = Ghost-Zellen füllen; der Fluss-Code hat keine Randfälle. Benötigte Anzahl = halbe Stencil-Breite des Flusses:

| Verfahren | Zellen für F_{i+½} | n_g |
|---|---|---|
| Upwind 1. Ordnung | i, i+1 | 1 |
| Zentral 2. Ordnung | i, i+1 | 1 |
| QUICK, MUSCL mit Limiter | i−1 … i+2 | 2 |

Default in `Grid1D`: n_g = 2.

## Indexkonvention in `Grid1D`

    Zellen  j = 0 … n_total−1,   Inneres: grid.interior = slice(n_g, n_g+N)
    Flächen j = 0 … n_total,     Fläche j = linke Fläche von Zelle j
            grid.interior_faces = slice(n_g, n_g+N+1)

Die Flächen-Konvention passt direkt zum versetzten Gitter in 1D-4 (u auf Flächen, p in Zellen).

## Gleitkomma-Detail

`x_min + N*dx` ist nicht immer bitgenau `x_max`. Die Flächen werden deshalb als x_min·(1−t) + x_max·t mit t = i/N berechnet. Die Randflächen sind damit exakt. Test: `test_boundary_faces_are_exact` (u. a. mit [0.1, 0.7]).
