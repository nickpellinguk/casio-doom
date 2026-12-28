# Monte Carlo sphere for the Casio fx-7000G (Prog 0).
# A sphere of radius 28 at the centre of the screen, lit from the upper left.
# Each pixel's brightness B (0..1, Lambert shading plus a little ambient) is
# tested against Ran#: the pixel is plotted black when Ran# > B, so on average
# a fraction 1-B of the pixels in an area are black. No dither pattern at all.
# It ends in a loop that keeps the picture on screen (and the calculator
# from powering off) until AC is pressed.
# U,V,W point on the sphere  B brightness
Range 1,95,0,1,63,0
Cls
1→Y
Lbl 1
(Y-32)÷28→V
1→X
Lbl 2
(X-48)÷28→U
1-U²-V²→W
W<0⇒Goto 3
W^.5→W
.12+.88(.6V-.5U+.62W)→B
Ran#>B⇒Plot X,Y
Lbl 3
Isz X:X<96⇒Goto 2
Isz Y:Y<64⇒Goto 1
Lbl 9:Graph Y=0:Goto 9
