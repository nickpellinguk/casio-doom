#!/usr/bin/env python3
"""The bouncing Boing ball: boingnative.py with a 20-pixel ball (BOING_RQ = 80) moving along imodel.bounce_path.
The floor turns each time the ball reaches the wall ahead: bottom, right, top, left.

    python3 bounce.py rec 30000     build out/rom-boing-bounce, record it, check every shown frame
    python3 bounce.py test 0 30     frames' toggle bitmaps against the model
"""
import os, sys, runpy
os.environ["BOING_RQ"] = "80"
sys.argv[0] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "boingnative.py")
runpy.run_path(sys.argv[0], run_name="__main__")
