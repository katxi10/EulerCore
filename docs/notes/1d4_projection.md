# 1D-4 – Projektion und Druck als Lagrange-Multiplikator

## Inkompressible Euler-Gleichungen

    ∂u/∂t + (u·∇)u = −∇p/ρ,   ∇·u = 0

Für p gibt es keine eigene Evolutionsgleichung. Der Druck stellt sich instantan so ein, dass ∇·u = 0 bleibt: Er ist der Lagrange-Multiplikator der Nebenbedingung (Grenzfall c → ∞).

## Helmholtz-Zerlegung und Projektion (Chorin)

u* = u + ∇φ mit ∇·u = 0, beide Anteile L²-orthogonal. Projektion P: u* ↦ u:

    ∇²p = (ρ/Δt) ∇·u*,    u = u* − (Δt/ρ) ∇p

Fractional Step: u* = uⁿ − Δt (u·∇)u (Prädiktor ohne Druck), dann Projektion (Korrektor).

## Versetztes Gitter (MAC)

u auf den Flächen (n+1 Werte), p in den Zellen (mit Ghosts):

    div u  = (u_{i+1} − u_i)/Δx       Fläche → Zelle
    grad p = (p_i − p_{i−1})/Δx       Zelle → Fläche (Ghosts tragen die Druck-RB)

**div(grad p) ist exakt der Drei-Punkt-Laplace aus 1D-3** (getestet, 1e-15 relativ). Deshalb ist das projizierte Feld bis auf Maschinengenauigkeit divergenzfrei: direkt ~1e-14, CG ~1e-13, SOR/GS ~1e-11 (Toleranz 1e-12), bei |div u*| = 17. Mit zellzentriertem u hätte div(grad) einen 2Δx-Stencil, die Schachbrettmode des Drucks wäre unsichtbar (Checkerboarding → Rhie-Chow in kollokierten Codes wie OpenFOAM).

## Randbedingungen

| Fluss-RB | Druck-RB | Pu* (uniform) |
|---|---|---|
| periodisch | periodisch (singulär) | Mittelwert von u* über die N Flächen |
| Geschwindigkeit \| Geschwindigkeit | Neumann 0 \| Neumann 0 (singulär) | u_b; beide Werte müssen gleich sein, sonst gibt es kein divergenzfreies Feld (Fehlermeldung) |
| Druck \| Druck | Dirichlet \| Dirichlet | Trapez-Mittel von u* − Δt(p_out − p_in)/(ρL) |
| Geschwindigkeit \| Druck | Neumann 0 \| Dirichlet | u_in |

Herleitung des Druck-Druck-Falls: u_f = u*_f − (Δt/ρ)(∂p/∂x)_f mit Gewichten w_f = Δx innen und Δx/2 an den Randflächen summieren. Der Gradiententerm teleskopiert zu p_out − p_in, also U·L = Σ w_f u*_f − Δt(p_out − p_in)/ρ. Bei homogenen RB ist P die w-gewichtete orthogonale Projektion auf Konstanten: idempotent, und (u* − Pu*) ⟂ Pu* (getestet).

## Druckstoß der Anfangsprojektion

Ein nicht-divergenzfreies Anfangsfeld braucht zur Korrektur einen Druck ~ ρ/Δt (getestet: Faktor 10 bei Δt/10). Das ist das diskrete Abbild des Druckstoßes im inkompressiblen Grenzfall. Die Anfangsprojektion muss deshalb mit **homogenen** Druckwerten laufen. Sonst wendet sie schon einen Schritt der physikalischen Druckdifferenz an; das war ein Bug in der ersten Version (U(2) = 2,55 statt 2,5).

## Rohr mit Druckdifferenz

u uniform → Konvektion = 0 → dU/dt = −(p_out − p_in)/(ρL), lineare Beschleunigung ohne Ende (keine Reibung). Der Druck ist linear zwischen p_in und p_out. Der explizite Euler-Schritt ist exakt (konstante rechte Seite): Fehler 1e-16.

Praxis-Hinweis: Mit absoluten Drücken (101 325 Pa bei Δp = 325 Pa) verliert ein iterativer Löser ~2,5 Stellen, weil die Toleranz am Druckniveau hängt, die Beschleunigung aber nur an der Differenz. Deshalb mit Überdruck p − p_ref rechnen.

## Konvektion auf dem versetzten Gitter

Das Impuls-Kontrollvolumen der Fläche i reicht von Zellmitte i−1 bis i. Der Fluss u_c²/2 nutzt u_c = (u_i + u_{i+1})/2. Für uniformes u ist der Term 0, periodisch ist die Summe über alle Flächen 0 (Impulserhaltung, getestet). In 2D-3 kommt genau diese Struktur als (u·∇)u wieder.
