# Top-down procedural city for the Casio fx-7000G (Prog 0, with Prog 1).
# The camera hangs 110 units above the streets. Blocks repeat every 24
# units (a 16-unit plot and an 8-unit street); building heights come from a
# hash of each block's grid position, so the city is a formula. Each pixel's
# ray is tested against the 2 x 2 blocks on the camera's side of its ground
# point (Prog 1); tall buildings lean outwards and show their walls.
# Roofs light with a dark rim, walls dark (a wall hit is on the block's edge,
# so the rim test makes it dark too), streets light with solid centre
# lines, plazas dark, and a car in the middle.
# L = 60.55, M = 120.65, W = 43758, set before running (setup.fx).
# Block edges, centre lines and roof rims are all cosine tests: cos 15P has
# period 24, the block spacing. Heights are measured in units of the camera's
# height (110), so U,V need no division.
# P,Q ground point  U,V ray's sideways drift  C,D block
95→I
Lbl 1
63→J
Lbl 2
Abs (I-48)<=1⇒Abs (J-32)<=3⇒Goto 8
1.25I+L→P:1.25J+19.9→Q:0→Z
Int (P÷24)→C:Int (Q÷24)→D:M-P→U:60-Q→V
Prog 1:C+U÷Abs U→C:Prog 1:C-U÷Abs U→C:D+V÷Abs V→D:Prog 1
Z=0⇒Goto 6
cos (15P+15UZ)>.26⇒Goto 8
cos (15Q+15VZ)<=.26⇒Goto 9
Goto 8
Lbl 6
cos 15P→E:cos 15Q→F
E<=.5⇒F<=.5⇒Goto 8
E<=.5⇒F>.99⇒Goto 8
F<=.5⇒E>.99⇒Goto 8
Goto 9
Lbl 8
Plot I,J
Lbl 9
Dsz J:Goto 2
Dsz I:Goto 1
Graph Y=0
