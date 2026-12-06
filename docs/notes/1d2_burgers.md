# 1D-2 – Reibungsfreie Burgers-Gleichung

∂u/∂t + ∂(u²/2)/∂x = 0, das 1D-Pendant zum konvektiven Term (u·∇)u.

## Charakteristiken, Brechen, Stoß

- Entlang dx/dt = u ist u konstant: x = ξ + u₀(ξ)t, u = u₀(ξ).
- Brechzeit t_b = −1/min u₀'. Für u₀ = c + A sin(2πx) ist t_b = 1/(2πA).
- Danach existiert nur noch eine schwache Lösung mit Stoß. Rankine-Hugoniot: s = [f]/[u] = (u_L + u_R)/2.
- Entropie (Lax): Nur kompressive Stöße u_L > s > u_R sind zulässig. Für u_L < u_R entsteht eine Verdünnungswelle u = (x − x₀)/t.

## Warum konservativ?

u_t + (u²/2)_x = 0 und u_t + u u_x = 0 sind für glatte Lösungen gleich, für Stöße nicht. Das nicht-konservative Upwind-Schema (`nonconservative_rhs`) liefert:
- Stoß 1|0: Er bewegt sich **gar nicht**, weil in der Zelle mit u = 0 der Term u·∂u/∂x verschwindet. Exakt wäre s = 0,5.
- Stoß 2|1: Geschwindigkeit ≈ 1,41 statt 1,5. Der Fehler bleibt bei Gitterverfeinerung **konstant**: Das Schema konvergiert gegen eine falsche Lösung.

## Numerische Flüsse (f = u²/2, konvex, Minimum bei u = 0)

| Fluss | Formel | Bemerkung |
|---|---|---|
| Godunov | max(f(max(u_L,0)), f(min(u_R,0))) | exakter Riemann-Fluss, verzweigungsfrei; **stehende Stöße exakt** (Fehler 1e-15) |
| Rusanov | ½(f_L+f_R) − ½max(\|u_L\|,\|u_R\|)(u_R−u_L) | diffusiver, verschmiert auch stehende Stöße; braucht nur eine Schranke der Wellengeschwindigkeit |
| Roe/Murman | ½(f_L+f_R) − ½\|(u_L+u_R)/2\|(u_R−u_L) | für Stöße = Godunov; bei transsonischer Verdünnung (−1\|1) ist â = 0, der Expansionsstoß bleibt stehen (L1-Fehler 0,3 unabhängig von N) → braucht einen Entropie-Fix |

Im Glatten (u_L ≈ u_R) unterscheiden sich alle konsistenten Flüsse nur um O(|u_R − u_L|). Godunov und Rusanov liegen dort innerhalb von 2 %.

## Exakte Referenz als Zellmittel

- Sinuswelle: Mit dx = (1 + t u₀')dξ ist ∫u dx = [U₀(ξ) + t u₀(ξ)²/2]. Man braucht nur ξ an den Flächen (Bisektion). Für c = 0 sitzt der Stoß aus Symmetriegründen bei x = ½: links gilt der aufsteigende Ast ξ < ½, rechts u(x) = −u(1−x). Für c ≠ 0 nutzt man die Galilei-Invarianz u = c + w(x − ct, t), der Stoß wandert dann mit c.
- Riemann-Problem: Stammfunktion P(η) der selbstähnlichen Lösung, Zellmittel = t(P(η_r) − P(η_l))/Δx.

## Ergebnisse (`cases/burgers_1d.py`, CFL 0.5, SSP-RK3)

Vor dem Brechen (t = t_b/2, u₀ = 0,5 + sin 2πx), beobachtete Ordnung 400→800:

| Verfahren | L1 (N = 800) | Ordnung |
|---|---|---|
| Godunov / Rusanov, 1. Ordnung | 1,4e-3 | 0,99 |
| Godunov, MUSCL minmod | 1,5e-5 | 1,93 |
| Godunov / Rusanov, MUSCL van Leer | 5,3e-6 | 2,05 |

Mit Stoß:
- **Riemann-Stoß:** L1-Ordnung ≈ 1,0. Ein nichtlinearer Stoß ist selbststeilend, die Charakteristiken laufen hinein und die numerische Breite bleibt bei wenigen Zellen. Ein linearer Sprung (Rechteckpuls in 1D-1) verschmiert dagegen wie √(Δx t), daher Ordnung ½.
- **Verdünnungswelle:** 1. Ordnung ≈ 0,75, MUSCL ≈ 1. Die Knicke am Rand des Fächers begrenzen die Ordnung.
- **Sinuswelle nach dem Brechen:** Die beobachteten Ordnungen der MUSCL-Verfahren streuen stark (−1 … 3,5). Der Stoßfehler ist O(Δx), aber seine Konstante hängt von der Lage des Stoßes innerhalb der Zelle ab. Deshalb gibt es dort nur L1-Schranken, keine Ordnungstests.
- **Sonderfall stehender Stoß auf einer Zellfläche:** Godunov ist dort exakt. Für c = 0 und gerades N hätte das fälschlich „Ordnung 2 mit Stoß“ ergeben, deshalb validiere ich mit c = 0,5.
- TVD und Maximumprinzip sind für minmod, van Leer und superbee durch den Stoß hindurch erfüllt (getestet).

## Zeitschritt

Δt = CFL·Δx / max|u| wird jeden Schritt neu bestimmt; der letzte Schritt wird gekürzt, damit t_end exakt erreicht wird. Auf der GPU ist max|u| die einzige Host-Synchronisation pro Schritt.
