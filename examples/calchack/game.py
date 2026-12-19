# CalcHack, in bcc.py's subset of Python: compiled to minibox VM code by native.py. Not run as Python.
# It follows model.py line for line, so the random numbers are drawn in the same order.
# Names in CAPITALS are RAM arrays, ROM tables or constants (native.py); MAP[y][x] and STR[id][i] are 2D.


# ---------------------------------------------------------------- random numbers: s = 5 s + $3619
# below(n) is a native instruction: s = 5 s + $3619, then the high byte, less n until it is below n.


def dice(n, k):
    t = 0
    for i in range(0, n):
        x = below(k)
        t = t + x + 1
    return t


def chance(pct):
    x = below(100)
    if x < pct:
        return 1
    return 0


# ---------------------------------------------------------------- text: a 24-character line buffer LB
def lc(c):
    if ll < 24:
        LB[ll] = c
        ll += 1


def ls(id):
    lsn(id, ll)


def ln(v):
    """v in decimal."""
    h = 0
    while v >= 100:
        v -= 100
        h += 1
    t = 0
    while v >= 10:
        v -= 10
        t += 1
    if h > 0:
        lc(h + 48)
    if h > 0 or t > 0:
        lc(t + 48)
    lc(v + 48)


def lgold():
    """gold (a word) in decimal."""
    wt = 0
    wt += gold_lo
    wt_hi = gold_hi
    started = 0
    d = 0
    while wt >= 10000:
        wt -= 10000
        d += 1
    if d > 0:
        lc(d + 48)
        started = 1
    d = 0
    while wt >= 1000:
        wt -= 1000
        d += 1
    if d > 0 or started:
        lc(d + 48)
        started = 1
    d = 0
    while wt >= 100:
        wt -= 100
        d += 1
    if d > 0 or started:
        lc(d + 48)
        started = 1
    d = 0
    while wt >= 10:
        wt -= 10
        d += 1
    if d > 0 or started:
        lc(d + 48)
    lc(wt_lo + 48)


def say():
    if nm < 4:
        o = MUL24[nm]
        for i in range(0, 24):
            if i < ll:
                MSGQ[o] = LB[i]
            else:
                MSGQ[o] = 32
            o += 1
        nm += 1
    ll = 0


def row(r):
    """LB, padded, onto screen row r (copyrow is native)."""
    copyrow(r, LBOFF, ll)
    ll = 0


def say1(id):
    ls(id)
    say()


# ---------------------------------------------------------------- the map
def m(x, y):
    return MAP[y][x] & 127


def setm(x, y, c):
    MAP[y][x] = c


def room_of(x, y):
    """The first room whose walls enclose (x, y), else 255 (roomof is native)."""
    r = roomof(x, y)
    return r


def visible(x, y):
    i = room_of(px, py)
    if i != 255:
        c = m(px, py)
        if c != 43:
            j = room_of(x, y)
            if j == i:
                return 1
    if x + 1 >= px and x <= px + 1 and y + 1 >= py and y <= py + 1:
        return 1
    return 0


def see():
    i = room_of(px, py)
    if i != 255 and i != seenroom:
        c = m(px, py)
        if c != 43:
            seenroom = i
            for y in range(RY[i] - 1, RY[i] + RH[i] + 1):
                for x in range(RX[i] - 1, RX[i] + RW[i] + 1):
                    MAP[y][x] = MAP[y][x] | 128
    for y in range(py - 1, py + 2):
        for x in range(px - 1, px + 2):
            if x < 40 and y < 16:
                MAP[y][x] = MAP[y][x] | 128


def reveal():
    for y in range(0, 16):
        for x in range(0, 40):
            c = MAP[y][x]
            if c != 32:
                MAP[y][x] = c | 128


def mon_at(x, y):
    for i in range(0, 8):
        if MK[i] != 255 and MX[i] == x and MY[i] == y:
            return i
    return 255


def walkable(x, y):
    if x >= 40 or y >= 16:
        return 0
    c = m(x, y)
    if c == 46 or c == 35 or c == 43 or c == 60 or c == 62:
        return 1
    return 0


def nmons():
    n = 0
    for i in range(0, 8):
        if MK[i] != 255:
            n += 1
    return n


def ninv():
    n = 0
    for i in range(0, 8):
        if VC[i] != 0:
            n += 1
    return n


# ---------------------------------------------------------------- levels
def new_level():
    cls()
    ll = 0
    ls(S_BUILD)
    row(4)
    show()
    seenroom = 255
    for y in range(0, 16):
        hline(y, 0, 40, 32)
    g = 0
    for gy in range(0, 2):
        for gx in range(0, 3):
            w = below(6)
            w += 4
            h = below(2)
            h += 3
            x0 = below(11 - w)
            x0 = x0 + GX13[gx] + 1
            y0 = below(6 - h)
            y0 = y0 + GY8[gy] + 1
            RX[g] = x0
            RY[g] = y0
            RW[g] = w
            RH[g] = h
            g += 1
            hline(y0 - 1, x0 - 1, w + 2, 45)
            hline(y0 + h, x0 - 1, w + 2, 45)
            for y in range(y0, y0 + h):
                hline(y, x0, w, 46)
                MAP[y][x0 - 1] = 124
                MAP[y][x0 + w] = 124
    for i in range(0, 7):
        EA[i] = EDGEA[i]
        EB[i] = EDGEB[i]
    for i in range(6, 0, -1):
        j = below(i + 1)
        t = EA[i]
        EA[i] = EA[j]
        EA[j] = t
        t = EB[i]
        EB[i] = EB[j]
        EB[j] = t
    for i in range(0, 6):
        COMP[i] = i
    extra = 1
    for e in range(0, 7):
        fa = EA[e]
        while COMP[fa] != fa:
            fa = COMP[fa]
        fb = EB[e]
        while COMP[fb] != fb:
            fb = COMP[fb]
        if fa != fb:
            COMP[fa] = fb
            dig(EA[e], EB[e])
        elif extra:
            extra = 0
            dig(EA[e], EB[e])
    for i in range(0, 6):
        ORD[i] = i
    for i in range(5, 0, -1):
        j = below(i + 1)
        t = ORD[i]
        ORD[i] = ORD[j]
        ORD[j] = t
    for i in range(0, 8):
        MK[i] = 255
    for i in range(0, 16):
        IC[i] = 0
    spot(ORD[0])
    px = sx
    py = sy
    setm(sx, sy, 60)
    if dlvl < 5:
        spot(ORD[1])
        setm(sx, sy, 62)
    else:
        spot(ORD[1])
        add_item(42, 0, sx, sy, 1)
        spot(ORD[1])
        add_mon(10, sx, sy)
    n = below(3)
    n += 3
    for k in range(0, n):
        r = below(5)
        spot(ORD[r + 1])
        random_item(sx, sy)
    n = below(2)
    n = n + dlvl + 2
    for k in range(0, n):
        r = below(5)
        spawn(ORD[r + 1])
    see()


def dig(a, b):
    ax = RX[a]
    ay = RY[a]
    bx = RX[b]
    by = RY[b]
    if b == a + 1:
        horiz = 1
        x = ax + RW[a]
        y = below(RH[a])
        y += ay
        tx = bx - 1
        ty = below(RH[b])
        ty += by
    else:
        horiz = 0
        x = below(RW[a])
        x += ax
        y = ay + RH[a]
        tx = below(RW[b])
        tx += bx
        ty = by - 1
    c = 46
    if chance(60):
        c = 43
    setm(x, y, c)
    c = 46
    if chance(60):
        c = 43
    setm(tx, ty, c)
    if horiz:
        cx = x + 1
        cy = y
        ex = tx - 1
        ey = ty
        mid = (cx + ex) // 2
    else:
        cx = x
        cy = y + 1
        ex = tx
        ey = ty - 1
        mid = (cy + ey) // 2
    while 1:
        c = m(cx, cy)
        if c == 32:
            setm(cx, cy, 35)
        if cx == ex and cy == ey:
            break
        if horiz:
            if cx != mid or cy == ey:
                if ex > cx:
                    cx += 1
                else:
                    cx -= 1
            else:
                if ey > cy:
                    cy += 1
                else:
                    cy -= 1
        else:
            if cy != mid or cx == ex:
                if ey > cy:
                    cy += 1
                else:
                    cy -= 1
            else:
                if ex > cx:
                    cx += 1
                else:
                    cx -= 1


def spot(room):
    """A free floor square in the room -> sx, sy."""
    x0 = RX[room]
    y0 = RY[room]
    w = RW[room]
    h = RH[room]
    for k in range(0, 50):
        x = below(w)
        x += x0
        y = below(h)
        y += y0
        c = m(x, y)
        if c == 46:
            i = mon_at(x, y)
            if i == 255:
                if x != px or y != py:
                    sx = x
                    sy = y
                    return
    sx = x0
    sy = y0


def add_item(c, s, x, y, n):
    for i in range(0, 16):
        if IC[i] == 0:
            IC[i] = c
            IS[i] = s
            IX[i] = x
            IY[i] = y
            IN[i] = n
            return


def random_item(x, y):
    k = below(10)
    if k < 3:
        n = dice(dlvl + 1, 8)
        add_item(36, 0, x, y, n)
    elif k < 5:
        s = below(4)
        add_item(33, s, x, y, 1)
    elif k < 7:
        s = below(4)
        add_item(63, s, x, y, 1)
    elif k < 8:
        add_item(37, 0, x, y, 1)
    elif k < 9:
        s = below(dlvl + 1)
        if s > 3:
            s = 3
        add_item(41, s, x, y, 1)
    else:
        s = below(dlvl)
        if s > 2:
            s = 2
        add_item(91, s, x, y, 1)


def add_mon(k, x, y):
    for i in range(0, 8):
        if MK[i] == 255:
            MK[i] = k
            MX[i] = x
            MY[i] = y
            hp_ = dice(MHD[k], 8)
            MH[i] = hp_
            ME[i] = 0
            MA[i] = chance(30)
            return


def spawn(room):
    """room 255: a random room."""
    n = NKINDS[dlvl]
    k = below(n)
    if room == 255:
        room = below(6)
    spot(room)
    if sx >= px:
        d = sx - px
    else:
        d = px - sx
    if sy >= py:
        d = d + sy - py
    else:
        d = d + py - sy
    if d > 3:
        c = nmons()
        if c < 8:
            add_mon(k, sx, sy)


# ---------------------------------------------------------------- names
def iname(i):
    c = VC[i]
    s = VS[i]
    if c == 37:
        if VN[i] == 1:
            ls(S_FOODR)
        else:
            ln(VN[i])
            ls(S_FOODRS)
    elif c == 41:
        ls(WNAME[s])
    elif c == 91:
        ls(ANAME[s])
    elif c == 33:
        if KNOWNP[s]:
            ls(S_POTOF)
            ls(PNAME[s])
        else:
            ls(COLOUR[PCOL[s]])
            ls(S_POTION)
    else:
        if KNOWNS[s]:
            ls(S_SCROF)
            ls(SNAME[s])
        else:
            ls(S_SCRLAB)
            ls(LABEL[SLAB[s]])


# ---------------------------------------------------------------- the player
def act(k):
    took = 0
    if k >= 49 and k <= 57:
        if k == 53:
            took = 1
        else:
            took = move(DXT[k], DYT[k])
    elif k == 13:
        c = m(px, py)
        if c == 62:
            dlvl += 1
            new_level()
            ls(S_REACH)
            ln(dlvl)
            lc(46)
            say()
            took = 1
        else:
            say1(S_NOSTAIRS)
    if took:
        tick()


def move(dx, dy):
    """dx, dy are offsets plus one."""
    x = px + dx - 1
    y = py + dy - 1
    i = mon_at(x, y)
    if i != 255:
        attack(i)
        return 1
    if not walkable(x, y):
        return 0
    if dx != 1 and dy != 1:
        c = m(x, y)
        d = m(px, py)
        if c == 43 or d == 43:
            say1(S_DIAG)
            return 0
    px = x
    py = y
    for i in range(0, 16):
        if IC[i] != 0 and IX[i] == x and IY[i] == y:
            pickup(i)
    c = m(x, y)
    if c == 62:
        say1(S_STAIRS)
    return 1


def pickup(i):
    c = IC[i]
    if c == 36:
        gold += IN[i]
        IC[i] = 0
        ln(IN[i])
        ls(S_GOLDP)
        say()
        return
    if c == 42:
        won = 1
        IC[i] = 0
        say1(S_ORB)
        return
    if c == 37:
        for j in range(0, 8):
            if VC[j] == 37:
                VN[j] += 1
                IC[i] = 0
                ls(S_YOUHAVE)
                iname(j)
                lc(46)
                say()
                return
    n = ninv()
    if n == 8:
        say1(S_FULL)
        return
    VC[n] = c
    VS[n] = IS[i]
    VN[n] = 1
    VU[n] = 0
    IC[i] = 0
    ln(n + 1)
    ls(S_DASH)
    iname(n)
    lc(46)
    say()


def attack(i):
    k = MK[i]
    MA[i] = 1
    r = dice(1, 20)
    r = r + xl + wb
    if r >= MHIT2[k]:
        for j in range(0, 8):
            if VC[j] == 41 and VU[j]:
                wd = WDIE[VS[j]]
        dmg = dice(1, wd)
        dmg += wb
        if dmg >= MH[i]:
            MK[i] = 255
            ls(S_YOUKILL)
            ls(MNAME[k])
            lc(33)
            say()
            gain(MXP[k])
            if chance(20):
                add_item(37, 0, MX[i], MY[i], 1)
        else:
            MH[i] -= dmg
            ls(S_YOUHIT)
            ls(MNAME[k])
            lc(46)
            say()
    else:
        ls(S_YOUMISS)
        ls(MNAME[k])
        lc(46)
        say()


def gain(x):
    if xp + x < xp:
        xp = 255
    else:
        xp += x
    while xl < 7 and xp >= XPNEED[xl]:
        xl += 1
        up = dice(1, 8)
        maxhp += up
        hp += up
        ls(S_WELXP)
        ln(xl)
        lc(46)
        say()


def hurt(n, by):
    if n >= hp:
        hp = 0
        dead = by
        say1(S_DIE)
    else:
        hp -= n


def use(i):
    c = VC[i]
    s = VS[i]
    if c == 37:
        nut += 800
        if nut >= 1500:
            nut = 1500
        say1(S_FOOD)
        VN[i] -= 1
        if VN[i] == 0:
            drop_inv(i)
    elif c == 41:
        for j in range(0, 8):
            if VC[j] == 41:
                VU[j] = 0
        VU[i] = 1
        ls(S_WIELD)
        ls(WNAME[s])
        lc(46)
        say()
    elif c == 91:
        for j in range(0, 8):
            if VC[j] == 91:
                VU[j] = 0
        VU[i] = 1
        ac = ADEF[s]
        ls(S_WEAR)
        ls(ANAME[s])
        lc(46)
        say()
    elif c == 33:
        drop_inv(i)
        KNOWNP[s] = 1
        if s == 0:
            x = dice(4, 4)
            hp += x
            if hp > maxhp + 1:
                hp = maxhp + 1
            if hp > maxhp:
                maxhp = hp
            say1(S_BETTER)
        elif s == 1:
            maxhp += 3
            hp = maxhp
            say1(S_MUCHBETTER)
        elif s == 2:
            say1(S_ROTTEN)
            x = dice(1, 6)
            hurt(x, S_POTIONC)
        else:
            reveal()
            say1(S_PERCEPT)
    else:
        drop_inv(i)
        KNOWNS[s] = 1
        if s == 0:
            r = below(6)
            spot(r)
            px = sx
            py = sy
            say1(S_JUMPY)
        elif s == 1:
            reveal()
            say1(S_MAPF)
        elif s == 2:
            wb += 1
            say1(S_GLOWS)
        else:
            say1(S_LIGHT)
    tick()


def drop_inv(i):
    for j in range(i, 7):
        VC[j] = VC[j + 1]
        VS[j] = VS[j + 1]
        VN[j] = VN[j + 1]
        VU[j] = VU[j + 1]
    VC[7] = 0


# ---------------------------------------------------------------- the monsters' turn
def tick():
    for i in range(0, 8):
        if MK[i] != 255:
            ME[i] += MSPD[MK[i]]
            while ME[i] >= 12 and not dead:
                ME[i] -= 12
                mon_move(i)
    if dead:
        return
    if nut != 0:
        nut -= 1
        if nut == 150:
            say1(S_HUNGRY)
        if nut == 0:
            say1(S_FAINT)
    else:
        hurt(1, S_HUNGERC)
        if dead:
            return
    regen += 1
    if regen >= REGEN[xl]:
        regen = 0
        if hp < maxhp:
            hp += 1
    if chance(2):
        c = nmons()
        if c < 8:
            spawn(255)
    see()


def mon_move(i):
    k = MK[i]
    x = MX[i]
    y = MY[i]
    if not MA[i]:
        if visible(x, y):
            if chance(40):
                MA[i] = 1
        return
    if x + 1 >= px and x <= px + 1 and y + 1 >= py and y <= py + 1:
        r = dice(1, 20)
        r += MHIT[k]
        if r >= ac + 10:
            ls(S_THE)
            ls(MNAME[k])
            ls(S_HITS)
            say()
            r = dice(1, MDMG[k])
            hurt(r, MNAME[k])
        else:
            ls(S_THE)
            ls(MNAME[k])
            ls(S_MISSES)
            say()
        return
    sxo = 1
    if px > x:
        sxo = 2
    if px < x:
        sxo = 0
    syo = 1
    if py > y:
        syo = 2
    if py < y:
        syo = 0
    rx = below(3)
    ry = below(3)
    for t in range(0, 4):
        if t == 0:
            tx = sxo
            ty = syo
        elif t == 1:
            tx = sxo
            ty = 1
        elif t == 2:
            tx = 1
            ty = syo
        else:
            tx = rx
            ty = ry
        if tx == 1 and ty == 1:
            continue
        nx = x + tx - 1
        ny = y + ty - 1
        if not walkable(nx, ny):
            continue
        j = mon_at(nx, ny)
        if j != 255:
            continue
        if nx == px and ny == py:
            continue
        if tx != 1 and ty != 1:
            c = m(nx, ny)
            d = m(x, y)
            if c == 43 or d == 43:
                continue
        MX[i] = nx
        MY[i] = ny
        return


# ---------------------------------------------------------------- screens
def view(q, more):
    """Message q of the queue on row 0 (put through putc, so the cursor ends off-screen)."""
    if q < nm:
        o = MUL24[q]
        copyrow(0, o + MSGOFF, 24)
    else:
        copyrow(0, 0, 0)
    ox = 0
    if px >= 12:
        ox = px - 12
    if ox > 16:
        ox = 16
    oy = 0
    if py >= 4:
        oy = py - 4
    if oy > 8:
        oy = 8
    drawmap(ox, oy)
    for i in range(0, 16):
        if IC[i] != 0:
            x = IX[i]
            y = IY[i]
            c = MAP[y][x]
            if c >= 128 and x >= ox and x < ox + 24 and y >= oy and y < oy + 8:
                o = MUL24[y - oy + 1]
                o = o + x - ox
                GRID[o] = GLY[IC[i]]
    for i in range(0, 8):
        if MK[i] != 255:
            x = MX[i]
            y = MY[i]
            if x >= ox and x < ox + 24 and y >= oy and y < oy + 8:
                if visible(x, y):
                    o = MUL24[y - oy + 1]
                    o = o + x - ox
                    GRID[o] = GLY[MGLY[MK[i]]]
    o = MUL24[py - oy + 1]
    o = o + px - ox
    GRID[o] = GLY[64]
    if more:
        ls(S_MORE)
    else:
        lc(100)
        lc(108)
        ln(dlvl)
        lc(32)
        lc(36)
        lgold()
        lc(32)
        lc(104)
        lc(112)
        ln(hp)
        lc(47)
        ln(maxhp)
        lc(32)
        lc(120)
        lc(108)
        ln(xl)
        if nut < 150:
            ls(S_HUN)
    row(9)


def flush():
    """The queued messages; all but the last wait for a key."""
    if nm == 0:
        view(0, 0)
        return
    last = nm - 1
    for q in range(0, last):
        view(q, 1)
        k = key()
    view(last, 0)
    nm = 0


def blank_rows(a, b):
    for r in range(a, b):
        row(r)


def text_screen(first):
    """Strings first .. first + 9 as the ten rows (0: a blank row)."""
    cls()
    ll = 0
    for i in range(0, 24):
        putc(32)
    for r in range(1, 10):
        id = SCREENS[first + r]
        if id != 0:
            ls(id)
        row(r)


def pack():
    cls()
    ls(S_WHAT)
    for i in range(0, 24):
        c = 32
        if i < ll:
            c = LB[i]
        putc(c)
    ll = 0
    for i in range(0, 8):
        if VC[i] != 0:
            ln(i + 1)
            lc(32)
            iname(i)
            if VU[i]:
                ls(S_INUSE)
        row(i + 1)
    ls(S_PICK)
    row(9)


def tomb():
    text_screen(0)
    o = MUL24[7]
    o += 8
    i = 0
    while 1:
        c = STR[dead][i]
        if c == 0:
            break
        GRID[o] = GLY[c]
        o += 1
        i += 1
    lgold()
    lc(32)
    lc(97)
    lc(117)
    o = MUL24[8]
    o += 8
    for i in range(0, ll):
        GRID[o] = GLY[LB[i]]
        o += 1
    ll = 0


def victory():
    text_screen(10)
    ls(S_SP3)
    lgold()
    ls(S_GOLDXP)
    ln(xl)
    row(6)


def new_game():
    for i in range(0, 4):
        PCOL[i] = i
        SLAB[i] = i
        KNOWNP[i] = 0
        KNOWNS[i] = 0
    for i in range(3, 0, -1):
        j = below(i + 1)
        t = PCOL[i]
        PCOL[i] = PCOL[j]
        PCOL[j] = t
        j = below(i + 1)
        t = SLAB[i]
        SLAB[i] = SLAB[j]
        SLAB[j] = t
    hp = 16
    maxhp = 16
    xl = 1
    xp = 0
    ac = 8
    gold = 0
    nut = 900
    dlvl = 1
    wb = 0
    regen = 0
    px = 0
    py = 0
    dead = 0
    won = 0
    nm = 0
    ll = 0
    for i in range(0, 8):
        VC[i] = 0
        VN[i] = 1
        VS[i] = 0
        VU[i] = 0
    VC[0] = 41
    VU[0] = 1
    VC[1] = 91
    VU[1] = 1
    VC[2] = 37
    VN[2] = 2
    VC[3] = 33
    new_level()
    say1(S_WELCOME)


def game():
    new_game()
    while 1:
        flush()
        if dead or won:
            k = key()
            if dead:
                tomb()
            else:
                victory()
            k = key()
            return
        k = key()
        if k == 12:
            pack()
            k = key()
            if k >= 49 and k <= 56:
                i = k - 49
                if VC[i] != 0:
                    use(i)
        else:
            act(k)


def draw_seed(nd):
    text_screen(20)
    ls(S_SEED)
    for i in range(0, nd):
        lc(SD[i] + 48)
    lc(95)
    row(5)


def seed_screen():
    """Digits (up to five), AC clears, EXE takes 1-65535 as the seed; anything else starts again."""
    nd = 0
    while 1:
        draw_seed(nd)
        k = key()
        if k >= 48 and k <= 57:
            if nd < 5:
                SD[nd] = k - 48
                nd += 1
        elif k == 12:
            nd = 0
        elif k == 13 and nd > 0:
            ok = 1
            if nd == 5:
                for i in range(0, 5):
                    if SD[i] < LIM[i]:
                        break
                    if SD[i] > LIM[i]:
                        ok = 0
                        break
            if ok:
                acc = 0
                for i in range(0, nd):
                    wc = 0
                    wc += acc
                    acc += acc
                    acc += acc
                    acc += wc
                    acc += acc
                    acc += SD[i]
                if acc != 0:
                    rs = 0
                    rs += acc
                    return
            nd = 0


def main():
    while 1:
        seed_screen()
        game()
