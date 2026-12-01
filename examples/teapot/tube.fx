# Prog 2: is the point (A,B,Z) inside the next piece of a tube? The piece's
# centre line runs from (C,D) to (E,F); its radius is G at the start,
# growing by H along it; K is its half-depth front to back (negative: that
# fraction of the radius). Sets O to 1 if inside, counts the piece in Q,
# then moves (C,D) and G on to the start of the next piece.
((A-C)(E-C)+(B-D)(F-D))÷((E-C)²+(F-D)²)→S
S<0⇒0→S
S>1⇒1→S
G+HS→T:K→U:K<0⇒(-)KT→U:0→O:Isz Q
((A-C-S(E-C))²+(B-D-S(F-D))²)÷T²+(Z÷U)²<1⇒1→O
E→C:F→D:G+H→G
