# Prog 2: is the point (A,B,Z) inside a tube piece? The piece's centre line
# runs from (C,D) along (E,F); its radius is G at the start, growing by H
# along the piece; K is its half-depth front to back (0: round, same as the
# radius). Sets O to 1 if inside, 0 if not.
((A-C)E+(B-D)F)÷(E²+F²)→S
S<0⇒0→S
S>1⇒1→S
G+HS→T:K→U:K=0⇒T→U:0→O
((A-C-SE)²+(B-D-SF)²)÷T²+(Z÷U)²<1⇒1→O
