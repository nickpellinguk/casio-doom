# Prog 1: traces the ray for pixel (I+U, J+V) and sets W: 0 = miss,
# 1 = light square, 2 = dark square. Orthographic view looking down at
# 35 degrees, rolled -25 degrees; constants set beforehand (setup.fx):
# L=cos35 M=sin35 N,O=cos25,sin25 times the scale (world units per pixel),
# P=height of the head's centre, E=12.5 (the base radius).
# pixel offsets from the centre (48.5, so a is never exactly 0 for the
# tan⁻¹ below), then a (across) and b (up) after the roll
I+U-48.5→G:J+V-32→R
NG-OR→A:NR+OG→B
0→W
# outside the bounding cylinder (radius 12.5): a miss
Abs A>E⇒Goto 9
# march t across the bounding cylinder's depth (-12.5 to 12.5)
((-)E-MB)÷L→T:(E-MB)÷L→S
Lbl 1
# the point: height H, depth Z, distance Q from the axis
19+LB-MT→H:MB+LT→Z:√(A²+Z²)→Q
H<0⇒Goto 9
H>31⇒Goto 3
# stem and collar: R = max(stem, collar), the collar a tent peaking at 7.5
# at height 29 (slope 1.875 both ways; the original is 2.25 up, 1.5 down)
7.15-H÷6.5→R:7.5-1.875Abs (H-29)→G:(R+G+Abs (R-G))÷2→R
# up to height 14, the base instead: its conic clamped between 7 and 12.5
7+11(9-H)÷6→C
H<=14⇒(7+E+Abs (C-7)-Abs (C-E))÷2→R
Q<R⇒Goto 6
Lbl 3
# the head: a sphere of radius 7 centred at height P
H>29⇒Q²+(H-P)²<49⇒Goto 6
Lbl 2
T+.2→T
T<=S⇒Goto 1
Goto 9
Lbl 6
# hit: checker of 12 sectors (tan⁻¹ covers half a turn, but opposite
# sectors match) by bands 3 tall
1→W:Frac ((Int (tan⁻¹ (Z÷A)÷30+3)+Int (H÷3))÷2)≠0⇒2→W
Lbl 9
