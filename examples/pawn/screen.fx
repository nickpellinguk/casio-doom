# Prog 0: draws the pawn. Dark squares are plotted; a pixel whose ray
# misses is plotted too if any of its four neighbours' rays hits, which
# draws the outline. Set the Range to 1,95,0,1,63,0 and run setup.fx first.
# V is 0 at the start of every pixel: turning (U,V) four times restores it.
1→I
Lbl 1
1→J
Lbl 2
0→U:Prog 1
W=2⇒Goto 7
W=1⇒Goto 8
# a miss: try the four neighbours, turning the offset (U,V) through 90
# degrees each time
1→U:4→D
Lbl 3
Prog 1:W≠0⇒Goto 7
U→G:(-)V→U:G→V:Dsz D:Goto 3
Goto 8
Lbl 7
Plot I,J
Lbl 8
Isz J:J<64⇒Goto 2
Isz I:I<96⇒Goto 1
Graph Y=0
