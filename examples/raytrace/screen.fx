# Prog 0: ray traces the whole screen, N jittered rays per pixel, and
# dithers the average brightness to black and white with an ordered pattern.
# Before running: set the Range to 1,95,0,1,63,0 (Range screen) and N, the
# rays per pixel. Prog 1 traces each ray.
1→I
Lbl 1
1→J
Lbl 2
0→S:N→C
Lbl 3
# a ray from the camera at (0,1.5,0) through a random point in the pixel;
# the -48.5 in Q tilts the view down by 0.3
0→E:1.5→F:0→G:1→R:1→M
(I-48.5+Ran#)÷55→P
(J-48.5+Ran#)÷55→Q
Prog 1
Dsz C:Goto 3
# ordered dither: plot (dark) where the scene is darker than the threshold,
# which runs through 1/8, 3/8, 5/8, 7/8 in a 2x4 pattern
S÷N<Frac ((2I+3J)÷4)+.125⇒Plot I,J
Isz J:J<64⇒Goto 2
Isz I:I<96⇒Goto 1
Graph Y=0
