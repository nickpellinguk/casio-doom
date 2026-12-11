"""Photoreal close-ups of a generated MakeHuman (MPFB2, CC0) head, clean-shaven, in FACS-unit expressions.
blender -b --factory-startup? no: blender -b --python render_mh.py -- OUTDIR SAMPLES [names]"""
import bpy, math, mathutils, os, sys, importlib
argv = sys.argv[sys.argv.index('--') + 1:]
OUT = argv[0]; os.makedirs(OUT, exist_ok=True)
SAMPLES = int(argv[1]) if len(argv) > 1 else 32
GENDER = float(os.environ.get('MH_GENDER', '1.0'))
mpfb = importlib.import_module('bl_ext.user_default.mpfb')
HS = importlib.import_module('bl_ext.user_default.mpfb.services.humanservice').HumanService
TS = importlib.import_module('bl_ext.user_default.mpfb.services.targetservice').TargetService
UNITS = os.path.join(os.path.dirname(mpfb.__file__), 'data/targets/expression/units/caucasian')

for o in list(bpy.data.objects): bpy.data.objects.remove(o)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = SAMPLES; sc.cycles.use_denoising = True
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 384, 256, 100
sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGBA'; sc.render.film_transparent = True
sc.world = bpy.data.worlds.new('black'); sc.world.use_nodes = True
bg = sc.world.node_tree.nodes['Background']; bg.inputs[0].default_value = (0, 0, 0, 1); bg.inputs[1].default_value = 0

macro = TS.get_default_macro_info_dict()
macro.update(gender=GENDER, age=0.5, muscle=0.5, weight=0.45)
macro['race'] = {'asian': 0.0, 'caucasian': 1.0, 'african': 0.0}
body = HS.create_human(macro_detail_dict=macro)
for f in sorted(os.listdir(UNITS)):
    TS.load_target(body, os.path.join(UNITS, f), weight=0.0, name=f.split('.')[0])
sub = body.modifiers.new('sub', 'SUBSURF'); sub.levels = sub.render_levels = 2

skin = bpy.data.materials.new('skin'); skin.use_nodes = True
p = skin.node_tree.nodes['Principled BSDF']
p.inputs['Base Color'].default_value = (0.55, 0.42, 0.36, 1); p.inputs['Roughness'].default_value = 0.45
p.inputs['Subsurface Weight'].default_value = 0.15; p.inputs['Subsurface Radius'].default_value = (0.01, 0.004, 0.002)
body.data.materials.clear(); body.data.materials.append(skin)

def group_centre(name):
    gi = body.vertex_groups[name].index
    for m in body.modifiers: m.show_viewport = False
    ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get()); me = ev.to_mesh()
    idx = [v.index for v in body.data.vertices if any(g.group == gi for g in v.groups)]
    vs = [body.matrix_world @ me.vertices[i].co for i in idx]
    ev.to_mesh_clear()
    for m in body.modifiers: m.show_viewport = True
    c = sum(vs, mathutils.Vector()) / len(vs)
    return c, max((v - c).length for v in vs)

def eye_material():
    m = bpy.data.materials.new('eye'); m.use_nodes = True; nt = m.node_tree
    pb = nt.nodes['Principled BSDF']; pb.inputs['Roughness'].default_value = 0.05
    tc = nt.nodes.new('ShaderNodeTexCoord'); sep = nt.nodes.new('ShaderNodeSeparateXYZ')
    nt.links.new(tc.outputs['Object'], sep.inputs[0])
    ramp = nt.nodes.new('ShaderNodeValToRGB'); r = ramp.color_ramp; r.interpolation = 'CONSTANT'
    # object -Y points out of the face; front of eye has y ~ -1 (normalised sphere)
    r.elements[0].position = 0.0; r.elements[0].color = (0.95, 0.95, 0.92, 1)   # sclera
    e = r.elements.new(0.88); e.color = (0.12, 0.09, 0.07, 1)                    # iris
    e = r.elements.new(0.97); e.color = (0.005, 0.005, 0.005, 1)                 # pupil
    neg = nt.nodes.new('ShaderNodeMath'); neg.operation = 'MULTIPLY'; neg.inputs[1].default_value = -1
    nt.links.new(sep.outputs['Y'], neg.inputs[0]); nt.links.new(neg.outputs[0], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], pb.inputs['Base Color'])
    return m
em = eye_material()
eyes = []
for side in 'lr':
    c, rad = group_centre(f'helper-{side}-eye')
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=c, segments=48, ring_count=24)
    e = bpy.context.object; e.scale = (rad,) * 3; e.data.materials.append(em)
    bpy.ops.object.shade_smooth(); eyes.append(c)

eL, eR = eyes; iod = (eL - eR).length; mid = (eL + eR) / 2
# painted eyebrows: a colour attribute on the vertices in an arc above each eye (moves with the expression targets)
for m in body.modifiers: m.show_viewport = False
ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get()); me = ev.to_mesh()
ca = body.data.color_attributes.new('brow', 'FLOAT_COLOR', 'POINT')
for v in me.vertices:
    q = body.matrix_world @ v.co; w = 0.0
    for c in eyes:
        dx = (q.x - c.x) / iod; dz = (q.z - c.z) / iod
        if q.y < c.y and abs(dx - (0.05 if c.x > 0 else -0.05)) < 0.40:
            arc = 0.33 - 0.12 * ((abs(dx) - 0.05) / 0.40) ** 2
            w = max(w, max(0.0, 1 - abs(dz - arc) / 0.09))
    w = min(1.0, w * 1.6); ca.data[v.index].color = (w, w, w, 1)
ev.to_mesh_clear()
for m in body.modifiers: m.show_viewport = True
nt = skin.node_tree; at = nt.nodes.new('ShaderNodeAttribute'); at.attribute_name = 'brow'
mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'
mix.inputs['A'].default_value = p.inputs['Base Color'].default_value[:]; mix.inputs['B'].default_value = (0.03, 0.02, 0.015, 1)
nt.links.new(at.outputs['Fac'], mix.inputs['Factor']); nt.links.new(mix.outputs['Result'], p.inputs['Base Color'])
fwd = mathutils.Vector((0, -1, 0)); up = mathutils.Vector((0, 0, 1))
DIST = float(os.environ.get('MH_DIST', '0.8'))      # camera distance in metres (MakeHuman is life-size)
SPLIT = float(os.environ.get('MH_SPLIT', '0.42'))    # split line, in IODs below the eye centres
FACE_C = mid - up * SPLIT * iod                      # the split line lands on the image centre row (32 of 64)
print('MH eyes', mid, 'iod', iod)
cam_d = bpy.data.cameras.new('cam'); cam_d.clip_start = 0.01; cam_d.clip_end = 100
cam_d.sensor_fit = 'HORIZONTAL'; cam_d.sensor_width = 36; cam_d.lens = 36 * DIST / (3.0 * iod)
cam = bpy.data.objects.new('cam', cam_d); sc.collection.objects.link(cam); sc.camera = cam
tl = math.radians(8); view = (fwd * math.cos(tl) + up * math.sin(tl)).normalized()
cam.location = FACE_C + view * DIST
cam.rotation_euler = (-view).to_track_quat('-Z', 'Y').to_euler()
side = fwd.cross(up).normalized()

def light(name, energy, offset, size):
    d = bpy.data.lights.new(name, 'AREA'); d.energy = energy; d.size = size
    o = bpy.data.objects.new(name, d); sc.collection.objects.link(o)
    o.location = FACE_C + offset; o.rotation_euler = (-offset).to_track_quat('-Z', 'Y').to_euler()
k = iod / 0.093
light('key', 22 * k * k, (-side * 0.85 + fwd * 0.45 + up * 0.45) * k, 0.4 * k)
light('fill', 6 * k * k, (side * 0.7 + fwd * 0.6 + up * 0.02) * k, 0.6 * k)
light('rim', 12 * k * k, (side * 0.4 - fwd * 0.6 + up * 0.37) * k, 0.3 * k)

def both(u, w): return {f'{u.format("left")}': w, f'{u.format("right")}': w}
TOP = {   # brows, eyes: everything above the split line
    'neutral': {},
    'blink': both('eye-{}-closure', 1.0),
    'half': both('eye-{}-closure', 0.5),
    'raise': {**both('eyebrows-{}-up', 1.0), **both('eye-{}-opened-up', 0.6)},
    'frown': {**both('eyebrows-{}-down', 0.9), **both('eye-{}-slit', 0.3)},
    'worry': both('eyebrows-{}-inner-up', 0.9),
    'squint': both('eye-{}-slit', 0.8),
}
BOT = {   # nose, mouth: everything below it
    'neutral': {},
    'ah': {'mouth-open': 0.8},
    'oh': {'mouth-open': 0.4, 'mouth-pursing': 0.5},
    'oo': {'mouth-pursing': 0.8, 'mouth-protusion': 0.5},
    'ee': {'mouth-retraction': 0.8, 'mouth-open': 0.15},
    'mm': {'mouth-compression': 0.7},
    'smile': {'mouth-corner-puller': 0.9, 'mouth-upward-retraction': 0.3},
    'sad': {'mouth-depression': 0.7},
    'eh': {'mouth-open': 0.45, 'mouth-retraction': 0.35},
    'f': {'mouth-compression': 0.35, 'mouth-retraction': 0.4, 'mouth-depression': 0.3},
    'sneer': {**both('nose-{}-elevation', 0.6), 'mouth-elevation': 0.4},
}
jobs = []
for spec in argv[2:] or [f'top_{n}' for n in TOP] + [f'bot_{n}' for n in BOT] + ['full_frown+sneer', 'full_raise+ah', 'full_squint+smile']:
    kind, n = spec.split('_', 1)
    if kind == 'top': jobs.append((spec, TOP[n]))
    elif kind == 'bot': jobs.append((spec, BOT[n]))
    else: t, b_ = n.split('+'); jobs.append((spec, {**TOP[t], **BOT[b_]}))
for n, d in jobs:
    for kb in body.data.shape_keys.key_blocks:
        if '-' in kb.name and os.path.exists(os.path.join(UNITS, kb.name + '.target.gz')): kb.value = 0
    for t, w in d.items(): body.data.shape_keys.key_blocks[t].value = w
    sc.render.filepath = f'{OUT}/{n}.png'; bpy.ops.render.render(write_still=True)
