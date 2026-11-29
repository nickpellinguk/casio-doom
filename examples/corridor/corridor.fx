# Curved corridor for the Casio fx-7000G (Prog 0).
# Inside a ring between two cylinders (radius 16 and 24, the camera at 21),
# bending right. Walls: 5-degree stripes. Floor: checkerboard, 4 across.
# Ceiling: circular lines. Each column: one ray-circle hit, drawn as a Line
# if the stripe is black; then each floor/ceiling row: one point on a plane.
# A,B ray direction  C,D,E quadratic  T wall distance  K 1 for the inner wall
# L wall half-height in rows  Q,P,Z,R floor point and its radius
1→I
Lbl 1
I-48→G
(-).92718G-25.41→A:62.89-.37461G→B
A²+B²→C:21A→D
(√(D²+135C)-D)÷C→T:0→K
D²-185C→E
E>=0⇒A<0⇒Goto 2
Goto 3
Lbl 2
((-)D-√E)÷C→T:1→K
Lbl 3
3÷T→L:L>31⇒31→L
Frac ((Int (tan⁻¹ (TB÷(21+TA))÷5)+K)÷2)≠0⇒Goto 4
Plot I,32-L:Plot I,32+L:Line
Lbl 4
1→J
Lbl 5
Abs (J-32)→V
V<=L⇒J<32⇒Int (32+L)→J
V<=L⇒Goto 7
3÷V→Q:21+QA→P:QB→Z:√(P²+Z²)→R
J>32⇒Goto 6
Frac ((Int (tan⁻¹ (Z÷P)÷5)+Int (.5R))÷2)=0⇒Plot I,J
Goto 7
Lbl 6
Frac (.75R)>=.3⇒Plot I,J
Lbl 7
Isz J:J<64⇒Goto 5
Isz I:I<96⇒Goto 1
Graph Y=0
