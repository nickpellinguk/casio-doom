# Render a sheet of checker-head test frames from the Rain rig (CC BY, Blender Foundation).
import bpy, math, sys, mathutils
argv = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
OUT = argv[0] if argv else '/home/user/blender/out'
NCHECK = int(argv[1]) if len(argv) > 1 else 12          # checks around the head
LID = float(argv[7]) if len(argv) > 7 else 0.02
NAROUND = int(argv[6]) if len(argv) > 6 else 24
AXIS = argv[4] if len(argv) > 4 else 'h'
TILT = float(argv[5]) if len(argv) > 5 else 0
DUTY = float(argv[3]) if len(argv) > 3 else 0.4
CUT = float(argv[2]) if len(argv) > 2 else 0.12         # neck cut, in rest-pose height (0..1)
sc = bpy.context.scene
keep = {'GEO-rain_head', 'GEO-rain_eyes', 'GEO-rain_eye_dots', 'GEO-rain_eyebrows',
        'GEO-rain_gums_lower', 'GEO-rain_gums_upper', 'GEO-rain_tongue',
        'GEO-rain_hair_main', 'GEO-rain_hair_strand'}
for o in list(bpy.data.objects):                 # delete, not hide: the rig drives visibility
    if o.type == 'MESH' and o.name not in keep: bpy.data.objects.remove(o)

def emit(name, col):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    e = nt.nodes.new('ShaderNodeEmission'); e.inputs[0].default_value = (*col, 1)
    o = nt.nodes.new('ShaderNodeOutputMaterial'); nt.links.new(e.outputs[0], o.inputs[0])
    return m

# Ellipsoid fitted to the skull, in the rig's rest-pose space (metres). Every mesh shares that frame.
EC, ER = (0.0, -0.035, 1.47), (0.135, 0.15, 0.175)
NECK_Z = 1.338                                          # below this, transparent (no neck)

# Where the face grid is allowed, from the rig's face bones (rest pose, metres): ellipses in (|x| or x, z),
# on the front of the face only. (centre x, centre z, radius x, radius z, mirror in x)
REGIONS = [(0.0, 1.405, 0.105, 0.080, False),   # lower face: both cheeks, upper lip and chin as one piece
           (0.0, 1.555, 0.115, 0.055, False),   # forehead, wide enough to meet the cheeks at the temples
           (0.090, 1.480, 0.030, 0.040, True)]  # temples: join the two
HOLES = [(0.047, 1.476, 0.036, 0.024, True),    # round the eyes (leaving a strip between them)
         (0.0, 1.425, 0.032, 0.022, False)]     # the nose tip and nostrils: plain, sculpted below
MOUTH = (0.0, 1.388, 0.040, 0.012)              # lip seam: occluded skin goes black
MOUTH_AO = 0.95
NOSE_TIP = (0.0, 1.425, 0.022, 0.012)           # where downward-facing skin goes black (underside, nostrils)
NOSE_AO = 0.8                                   # ...or tucked away (nostrils)
NOSE_DOWN = -0.55                               # normal z below this counts as facing down
EAR_X, EAR_Z, EAR_AO = 0.112, (1.40, 1.53), 0.92  # ears: |x| beyond EAR_X; black where occlusion is below EAR_AO
FRONT_Y = -0.07
import os
SCULPT = os.environ.get('SCULPT', '1') == '1'

def grid(obj, invert=False, lon_only=False, regions=None):
    """Longitude/latitude grid on the ellipsoid, DUTY black (inverted: DUTY white), from rest positions."""
    vs = [v.co for v in obj.data.vertices]
    lo = [min(v[i] for v in vs) for i in range(3)]; hi = [max(v[i] for v in vs) for i in range(3)]
    m = bpy.data.materials.new('grid'); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear(); N, L = nt.nodes, nt.links
    tc = N.new('ShaderNodeTexCoord')                    # Generated: undeformed, normalised to the mesh's bounds
    sep = N.new('ShaderNodeSeparateXYZ'); L.new(tc.outputs['Generated'], sep.inputs[0])
    def op(kind, a, b=None):
        n = N.new('ShaderNodeMath'); n.operation = kind
        for i, x in enumerate((a, b)):
            if x is None: continue
            if isinstance(x, (int, float)): n.inputs[i].default_value = x
            else: L.new(x, n.inputs[i])
        return n.outputs[0]
    # rest position in metres, then relative to the ellipsoid, in units of its radii
    P = [op('ADD', op('MULTIPLY', sep.outputs[i], hi[i] - lo[i]), lo[i]) for i in range(3)]
    q = [op('MULTIPLY', op('SUBTRACT', P[i], EC[i]), 1 / ER[i]) for i in range(3)]
    lon = op('ARCTAN2', q[1], q[0])
    lat = op('ARCTAN2', q[2], op('SQRT', op('ADD', op('MULTIPLY', q[0], q[0]), op('MULTIPLY', q[1], q[1]))))
    pa = op('FLOORED_MODULO', op('ADD', op('MULTIPLY', lon, NAROUND / (2*math.pi)), 0.5 - DUTY / 2), 1.0)
    pz = op('FLOORED_MODULO', op('MULTIPLY', lat, NCHECK / math.pi), 1.0)
    if lon_only:
        white = op('GREATER_THAN', pa, DUTY)          # off the vertical lines
    else:                                              # lines XOR: where they cross, back to white
        white = op('SUBTRACT', 1.0, op('ABSOLUTE', op('SUBTRACT', op('LESS_THAN', pa, DUTY), op('LESS_THAN', pz, DUTY))))
    if invert: white = op('SUBTRACT', 1.0, white)
    if regions:                                        # grid only inside the regions; plain white elsewhere
        ax = op('ABSOLUTE', P[0]); inside = None
        for cx, cz, rx, rz, mirror in regions:
            u = op('MULTIPLY', op('SUBTRACT', ax if mirror else P[0], cx), 1 / rx)
            v = op('MULTIPLY', op('SUBTRACT', P[2], cz), 1 / rz)
            r = op('LESS_THAN', op('ADD', op('MULTIPLY', u, u), op('MULTIPLY', v, v)), 1.0)
            inside = r if inside is None else op('MAXIMUM', inside, r)
        for cx, cz, rx, rz, mirror in HOLES:
            u = op('MULTIPLY', op('SUBTRACT', ax if mirror else P[0], cx), 1 / rx)
            v = op('MULTIPLY', op('SUBTRACT', P[2], cz), 1 / rz)
            inside = op('MULTIPLY', inside, op('GREATER_THAN', op('ADD', op('MULTIPLY', u, u), op('MULTIPLY', v, v)), 1.0))
        inside = op('MULTIPLY', inside, op('LESS_THAN', P[1], FRONT_Y))
        white = op('SUBTRACT', 1.0, op('MULTIPLY', inside, op('SUBTRACT', 1.0, white)))
        if SCULPT:
         # sculpting: the underside of the nose and the nostrils, and the hollows of the ears, in black
         geo = N.new('ShaderNodeNewGeometry'); nz = N.new('ShaderNodeSeparateXYZ'); L.new(geo.outputs['Normal'], nz.inputs[0])
         cx, cz, rx, rz = NOSE_TIP
         u = op('MULTIPLY', op('SUBTRACT', P[0], cx), 1 / rx); v = op('MULTIPLY', op('SUBTRACT', P[2], cz), 1 / rz)
         tip = op('MULTIPLY', op('LESS_THAN', op('ADD', op('MULTIPLY', u, u), op('MULTIPLY', v, v)), 1.0), op('LESS_THAN', P[1], -0.11))
         ao = N.new('ShaderNodeAmbientOcclusion'); ao.inputs['Distance'].default_value = 0.05
         nose_ink = op('MULTIPLY', tip, op('MAXIMUM', op('LESS_THAN', nz.outputs[2], NOSE_DOWN), op('LESS_THAN', ao.outputs['AO'], NOSE_AO)))
         ear = op('MULTIPLY', op('GREATER_THAN', ax, EAR_X),
                  op('MULTIPLY', op('GREATER_THAN', P[2], EAR_Z[0]), op('LESS_THAN', P[2], EAR_Z[1])))
         ear_ink = op('MULTIPLY', ear, op('LESS_THAN', ao.outputs['AO'], EAR_AO))
         cx, cz, rx, rz = MOUTH
         u = op('MULTIPLY', op('SUBTRACT', P[0], cx), 1 / rx); v = op('MULTIPLY', op('SUBTRACT', P[2], cz), 1 / rz)
         mouth = op('LESS_THAN', op('ADD', op('MULTIPLY', u, u), op('MULTIPLY', v, v)), 1.0)
         mouth_ink = op('MULTIPLY', mouth, op('LESS_THAN', ao.outputs['AO'], MOUTH_AO))
         white = op('MULTIPLY', white, op('SUBTRACT', 1.0, op('MAXIMUM', op('MAXIMUM', nose_ink, ear_ink), mouth_ink)))
    e = N.new('ShaderNodeEmission'); L.new(white, e.inputs['Strength'])
    cut = op('GREATER_THAN', P[2], NECK_Z)
    tr = N.new('ShaderNodeBsdfTransparent'); mix = N.new('ShaderNodeMixShader')
    L.new(cut, mix.inputs[0]); L.new(tr.outputs[0], mix.inputs[1]); L.new(e.outputs[0], mix.inputs[2])
    o = N.new('ShaderNodeOutputMaterial'); L.new(mix.outputs[0], o.inputs[0])
    return m

EYE_C, PUPIL_COS = (0.0466, -0.0886, 1.4733), math.cos(math.radians(18))

def eyes(obj):
    """Eye whites in a marker colour (1,0,1) so the 1-bit pass can outline them; black pupil facing forward."""
    vs = [v.co for v in obj.data.vertices]
    lo = [min(v[i] for v in vs) for i in range(3)]; hi = [max(v[i] for v in vs) for i in range(3)]
    m = bpy.data.materials.new('eyes'); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear(); N, L = nt.nodes, nt.links
    tc = N.new('ShaderNodeTexCoord'); sep = N.new('ShaderNodeSeparateXYZ'); L.new(tc.outputs['Generated'], sep.inputs[0])
    def op(kind, a, b=None):
        n = N.new('ShaderNodeMath'); n.operation = kind
        for i, x in enumerate((a, b)):
            if x is None: continue
            if isinstance(x, (int, float)): n.inputs[i].default_value = x
            else: L.new(x, n.inputs[i])
        return n.outputs[0]
    P = [op('ADD', op('MULTIPLY', sep.outputs[i], hi[i] - lo[i]), lo[i]) for i in range(3)]
    dx = op('SUBTRACT', P[0], op('MULTIPLY', op('SIGN', P[0]), EYE_C[0]))   # each eye about its own centre
    dy, dz = op('SUBTRACT', P[1], EYE_C[1]), op('SUBTRACT', P[2], EYE_C[2])
    ln = op('SQRT', op('ADD', op('ADD', op('MULTIPLY', dx, dx), op('MULTIPLY', dy, dy)), op('MULTIPLY', dz, dz)))
    white = op('LESS_THAN', op('DIVIDE', op('MULTIPLY', dy, -1.0), ln), PUPIL_COS)   # not facing forward
    comb = N.new('ShaderNodeCombineColor'); L.new(white, comb.inputs[0]); L.new(white, comb.inputs[2])
    e = N.new('ShaderNodeEmission'); L.new(comb.outputs[0], e.inputs[0])
    o = N.new('ShaderNodeOutputMaterial'); L.new(e.outputs[0], o.inputs[0])
    return m

def setmat(name, mat):
    o = bpy.data.objects[name]; o.data.materials.clear(); o.data.materials.append(mat)
    for p in o.data.polygons: p.material_index = 0
HAIR = ('GEO-rain_hair_main', 'GEO-rain_hair_strand')            # ponytail and band left out
setmat('GEO-rain_head', grid(bpy.data.objects['GEO-rain_head'], regions=REGIONS))
for n in HAIR: setmat(n, grid(bpy.data.objects[n], invert=True, lon_only=True))   # hair: white vertical lines
white, black = emit('white', (1, 1, 1)), emit('black', (0, 0, 0))
setmat('GEO-rain_eyes', eyes(bpy.data.objects['GEO-rain_eyes']))
for n in ('GEO-rain_eye_dots', 'GEO-rain_eyebrows', 'GEO-rain_gums_lower', 'GEO-rain_gums_upper', 'GEO-rain_tongue'):
    setmat(n, black)

sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 24
sc.cycles.use_denoising = False; sc.view_settings.view_transform = 'Standard'
sc.render.film_transparent = True; sc.render.resolution_x, sc.render.resolution_y = 300, 300
sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGBA'
sc.world = sc.world or bpy.data.worlds.new('w'); sc.world.use_nodes = False; sc.world.color = (0, 0, 0)

rig = bpy.data.objects['RIG-rain']; pb = rig.pose.bones
# Full-screen close-up: brows to chin across the 96x64 screen, rendered at 4x.
FACE_C, FACE_W = mathutils.Vector((0.0, -0.10, 1.432)), 0.27
sc.render.resolution_x, sc.render.resolution_y = 384, 256
cam_d = bpy.data.cameras.new('cam'); cam_d.type = 'ORTHO'; cam_d.ortho_scale = FACE_W
cam = bpy.data.objects.new('cam', cam_d); sc.collection.objects.link(cam); sc.camera = cam
tl = math.radians(TILT)
cam.location = FACE_C + mathutils.Vector((0, -math.cos(tl), math.sin(tl)))
cam.rotation_euler = (math.pi / 2 - tl, 0, 0)

def pose(yaw=0, pitch=0, jaw=0, **ctl):
    """Head and jaw, plus any controls: name=(bone, 'loc'|'rot', axis, value); bones ending in
    '.L' are mirrored to '.R' (x negated for loc axis 0)."""
    for b in pb:
        b.rotation_mode = 'XYZ'; b.location = (0, 0, 0); b.rotation_euler = (0, 0, 0)
    pb['FK-Head'].rotation_euler = (math.radians(pitch), math.radians(yaw), 0)
    pb['MSTR-Jaw'].rotation_euler = (math.radians(jaw), 0, 0)
    for s in 'LR': pb['ACT-Eyelid_Upper.' + s].location = (0, LID, 0)
    for bone, kind, axis, v in ctl.values():
        for side in ('L', 'R') if bone.endswith('.L') else (None,):
            b = pb[bone[:-1] + side] if side else pb[bone]
            vv = -v if (side == 'R' and kind == 'loc' and axis == 0) else v
            if kind == 'loc': l = list(b.location); l[axis] += vv; b.location = l
            else: r = list(b.rotation_euler); r[axis] += vv; b.rotation_euler = r
    bpy.context.view_layer.update()

def shoot(path):
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)
