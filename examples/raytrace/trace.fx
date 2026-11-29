# Prog 1: traces one ray and adds its brightness, times M, to S.
# The ray starts at (E,F,G) with direction (P,Q,R). The scene: a mirror
# sphere of radius 1 centred at (0,0,4), resting on a chequered floor at
# y=-1, lit by a distant light in direction (-.6,.64,-.48), with a sky.
Lbl 1
# hit the sphere? solve |O+tD-C|²=1 for t; K is the z offset from the centre
G-4→K
PE+QF+RK→B
# heading away from the centre (B>0, as after a bounce): no hit
B>0⇒Goto 2
P²+Q²+R²→A
B²-A(E²+F²+K²-1)→D
D<0⇒Goto 2
((-)B-√D)÷A→T
# yes: move to the hit point, reflect the direction about the normal
# (E,F,K), dim by 0.8, and trace again
E+TP→E:F+TQ→F:G+TR→G:G-4→K
2(PE+QF+RK)→T
P-TE→P:Q-TF→Q:R-TK→R
.8M→M
Goto 1
Lbl 2
# no: going down means floor (here), going up means sky (the last line)
Q>=0⇒Goto 3
((-)1-F)÷Q→T
E+TP→E:G+TR→G:G-4→K
# chequerboard: light or dark square by the parity of the grid cell (the
# floor in view is in front of the camera, so G is positive)
.1→D
Frac ((Int (E+99)+Int G)÷2)≠0⇒1→D
# shadow: does a ray from here towards the light hit the sphere?
(-).6E-.64-.48K→B
B<0⇒B²-E²-K²>0⇒.3D→D
S+MD→S
Lbl 3
Q>=0⇒S+M(.6+Q)→S
