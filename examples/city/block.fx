# Prog 1: test one block (C,D) for the ray of the current pixel.
# The block's building has height R (from a hash of C and D; a plaza if
# the hash is under .15). E+-F and G+-H are the heights where the ray is
# inside the block's x and y range; the top of the overlap is what the ray
# sees. Keeps the highest hit, Z.
(24C+12-P)÷U→E:8÷Abs U→F:(24D+12-Q)÷V→G:8÷Abs V→H
Frac Abs (Wsin (744C+4482D))→R
R<.15⇒Goto 9
.04+.24R²→R
E-F→S:G-H>S⇒G-H→S
E+F→T:G+H<T⇒G+H→T
T>R⇒R→T
S>T⇒Goto 9
T<=Z⇒Goto 9
T→Z
Lbl 9
