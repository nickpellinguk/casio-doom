import struct
def load(path, name="E1M1"):
    d = open(path, "rb").read(); n, off = struct.unpack_from("<4xii", d)
    lumps = [struct.unpack_from("<ii8s", d, off + 16 * i) for i in range(n)]
    names = [l[2].rstrip(b"\0").decode() for l in lumps]; k = names.index(name); m = {}
    for i in range(k + 1, k + 11): m[names[i]] = d[lumps[i][0]:lumps[i][0] + lumps[i][1]]
    V = [struct.unpack_from("<hh", m["VERTEXES"], i) for i in range(0, len(m["VERTEXES"]), 4)]
    L = [struct.unpack_from("<7h", m["LINEDEFS"], i) for i in range(0, len(m["LINEDEFS"]), 14)]  # v1 v2 flags special tag right left
    S = [struct.unpack_from("<hh8s8s8sh", m["SIDEDEFS"], i)[5] for i in range(0, len(m["SIDEDEFS"]), 30)]  # sector
    SE = [struct.unpack_from("<hh8s8shhh", m["SECTORS"], i) for i in range(0, len(m["SECTORS"]), 26)]   # floor ceil ...
    T = [struct.unpack_from("<5h", m["THINGS"], i) for i in range(0, len(m["THINGS"]), 10)]
    return V, L, S, SE, T


def load_bsp(path, name="E1M1"):
    """NODES (partition x y dx dy, child right, child left; bit 15: a subsector), SSECTORS (count, first), SEGS (v1 v2 line side)."""
    d = open(path, "rb").read(); n, off = struct.unpack_from("<4xii", d)
    lumps = [struct.unpack_from("<ii8s", d, off + 16 * i) for i in range(n)]
    names = [l[2].rstrip(b"\0").decode() for l in lumps]; k = names.index(name); m = {}
    for i in range(k + 1, k + 11): m[names[i]] = d[lumps[i][0]:lumps[i][0] + lumps[i][1]]
    N = [struct.unpack_from("<4h8h2H", m["NODES"], i) for i in range(0, len(m["NODES"]), 28)]
    N = [(t[0], t[1], t[2], t[3], t[12], t[13]) for t in N]
    SS = [struct.unpack_from("<HH", m["SSECTORS"], i) for i in range(0, len(m["SSECTORS"]), 4)]
    SG = [struct.unpack_from("<HHhHhh", m["SEGS"], i) for i in range(0, len(m["SEGS"]), 12)]
    SG = [(t[0], t[1], t[3], t[4]) for t in SG]
    return N, SS, SG
