"""
Blender Python script: overlay a GPX track onto a terrain STL and create a 3D-printable path.

Usage (run inside Blender with CLI args):
blender --background --python blender_gpx_overlay.py -- \
    --stl path/to/terrain.stl \
    --gpx path/to/track.gpx \
    --top_left LAT,LON \
    --bottom_right LAT,LON \
    [--path_width MM] [--path_height MM] [--z_offset MM] [--boolean_union yes/no]

Or run directly from the Scripting tab in Blender by editing the DEFAULT_ARGS section.

Behavior change requested by user:
- The script now parses sys.argv **only** when executed as __main__.
- The function `main(args)` requires an arguments dict and will NOT parse sys.argv itself.
"""

import bpy
import bmesh
import sys
import os
import math
import mathutils
import xml.etree.ElementTree as ET
from math import radians, cos

# ----------------------- Utilities -----------------------

def parse_cli_args():
    """Parse args after '--' in Blender's argv (returns dict)."""
    argv = sys.argv
    if '--' not in argv:
        return {}
    idx = argv.index('--') + 1
    args = argv[idx:]
    out = {}
    key = None
    for token in args:
        if token.startswith('--'):
            key = token[2:]
            out[key] = None
        else:
            if key is None:
                continue
            out[key] = token
            key = None
    return out


def ensure_clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)


def import_stl(stl_path):
    if not os.path.isfile(stl_path):
        raise FileNotFoundError(f"STL file not found: {stl_path}")
    bpy.ops.import_mesh.stl(filepath=stl_path)
    obj = bpy.context.selected_objects[0]
    obj.name = 'TerrainModel'
    return obj


def parse_gpx(gpx_path):
    if not os.path.isfile(gpx_path):
        raise FileNotFoundError(f"GPX file not found: {gpx_path}")
    tree = ET.parse(gpx_path)
    root = tree.getroot()
    points = []
    for trkpt in root.findall('.//{*}trkpt'):
        lat = float(trkpt.attrib['lat'])
        lon = float(trkpt.attrib['lon'])
        points.append((lat, lon))
    if not points:
        for wpt in root.findall('.//{*}wpt'):
            lat = float(wpt.attrib['lat'])
            lon = float(wpt.attrib['lon'])
            points.append((lat, lon))
    if not points:
        raise ValueError('No trackpoints (trkpt) or waypoints (wpt) found in GPX')
    return points

EARTH_RADIUS_M = 6371000.0

def latlon_to_local_m(lat, lon, lat0, lon0):
    dlat = radians(lat - lat0)
    dlon = radians(lon - lon0)
    mean_lat = radians((lat + lat0) / 2.0)
    x = dlon * cos(mean_lat) * EARTH_RADIUS_M
    y = dlat * EARTH_RADIUS_M
    return x, y


def compute_gpx_local_coords(gpx_points, ref_lat, ref_lon):
    local = []
    for lat, lon in gpx_points:
        x, y = latlon_to_local_m(lat, lon, ref_lat, ref_lon)
        local.append((x, y))
    return local


def get_bbox_xy(obj):
    deps = bpy.context.evaluated_depsgraph_get()
    obj_eval = obj.evaluated_get(deps)
    mesh = obj_eval.to_mesh()
    xs = [v.co.x for v in mesh.vertices]
    ys = [v.co.y for v in mesh.vertices]
    obj_eval.to_mesh_clear()
    return (min(xs), min(ys)), (max(xs), max(ys))


def raycast_z_at_xy(obj, x, y, depsgraph, z_above=1e3):
    """
    Cast a ray from (x, y, z_above) straight down using the provided depsgraph.
    Returns hit Z (float) if the ray hits the given object, otherwise None.

    Note: Scene.ray_cast signature requires a Depsgraph as the first argument
    in current Blender Python APIs.
    """
    scene = bpy.context.scene
    origin = mathutils.Vector((x, y, z_above))
    direction = mathutils.Vector((0.0, 0.0, -1.0))

    # Scene.ray_cast(depsgraph, origin, direction, distance=...)
    hit, loc, normal, face_index, hit_obj, matrix = scene.ray_cast(depsgraph, origin, direction)

    # If we hit something, check it's the terrain object (by name fallback)
    if hit and hit_obj:
        # sometimes ray_cast returns an evaluated object; compare by object names safely
        if hit_obj == obj or getattr(hit_obj, "name", None) == getattr(obj, "name", None):
            return loc.z
    return None


def nearest_vertex_z(obj, x, y):
    deps = bpy.context.evaluated_depsgraph_get()
    obj_eval = obj.evaluated_get(deps)
    mesh = obj_eval.to_mesh()
    best = None
    best_dist = float('inf')
    for v in mesh.vertices:
        dx = v.co.x - x
        dy = v.co.y - y
        d2 = dx*dx + dy*dy
        if d2 < best_dist:
            best_dist = d2
            best = v.co.z
    obj_eval.to_mesh_clear()
    return best


def create_curve_from_points(points_xyz, name='GPXPath', bevel_depth=0.002):
    curve_data = bpy.data.curves.new(name + 'Curve', type='CURVE')
    curve_data.dimensions = '3D'
    spline = curve_data.splines.new('POLY')
    spline.points.add(len(points_xyz)-1)
    for i, (x, y, z) in enumerate(points_xyz):
        spline.points[i].co = (x, y, z, 1)
    curve_data.bevel_depth = bevel_depth
    curve_data.fill_mode = 'FULL'
    curve_obj = bpy.data.objects.new(name, curve_data)
    bpy.context.collection.objects.link(curve_obj)
    return curve_obj

# def create_pipe_from_points(points_xyz, radius, name='GPXPathPipe', circle_resolution=12):{{{
#     """Create a path curve and use a separate circular curve as the bevel_object to produce a pipe/tube.
#
#
#     radius: radius in Blender units (meters) — e.g. 0.002 for 2mm.
#     circle_resolution: number of control points for circle (affects smoothness).
#     Returns the curve object (with bevel_object assigned).
#     """
#     # create the path curve
#     path_curve = bpy.data.curves.new(name + 'Path', type='CURVE')
#     path_curve.dimensions = '3D'
#     spline = path_curve.splines.new('POLY')
#     spline.points.add(len(points_xyz)-1)
#     for i, (x, y, z) in enumerate(points_xyz):
#         spline.points[i].co = (x, y, z, 1)
#
#     path_curve.fill_mode = 'FULL'
#     path_obj = bpy.data.objects.new(name, path_curve)
#     bpy.context.collection.objects.link(path_obj)
#
#
#     # create a circle curve to use as bevel object
#     circle_name = name + '_BevelCircle'
#     bpy.ops.object.select_all(action='DESELECT')
#     # add bezier circle at origin; operator will create object and make it active
#     bpy.ops.curve.primitive_bezier_circle_add(radius=radius)
#     bevel_circle_obj = bpy.context.active_object
#     bevel_circle_obj.name = circle_name
#     # set resolution (this controls how smooth the tube is)
#     if hasattr(bevel_circle_obj.data, 'resolution_u'):
#         bevel_circle_obj.data.resolution_u = circle_resolution
#
#
#     # assign bevel object to path
#     path_curve.bevel_object = bevel_circle_obj
#     path_curve.resolution_u = 4
#
#
#     return path_obj}}}


def create_pipe_from_points(points_xyz, radius, name='GPXPathPipe', circle_resolution=24):
    """
    Create a path curve and a circular curve to use as a bevel_object to produce a pipe/tube.
    Returns the path object (the tube is generated by Blender using the bevel object).

    points_xyz: list of (x,y,z) tuples
    radius: radius in Blender units
    circle_resolution: number of points used to build the circular profile (higher -> smoother)
    """

    if len(points_xyz) < 2:
        raise ValueError("Need at least two points to make a pipe")

    # ---------- Create path curve datablock ----------
    path_curve = bpy.data.curves.new(name + '_PathCurve', type='CURVE')
    path_curve.dimensions = '3D'
    path_curve.resolution_u = 4

    # Use POLY for exact piecewise linear path (you can use NURBS/BEZIER if you want smooth interpolation)
    spline = path_curve.splines.new('POLY')
    spline.points.add(len(points_xyz) - 1)
    for i, (x, y, z) in enumerate(points_xyz):
        spline.points[i].co = (x, y, z, 1.0)

    # Create object for the path and link it
    path_obj = bpy.data.objects.new(name, path_curve)
    bpy.context.collection.objects.link(path_obj)

    # ---------- Create circular bevel profile as its own Curve datablock ----------
    circle_curve = bpy.data.curves.new(name + '_BevelCurve', type='CURVE')
    circle_curve.dimensions = '2D'   # profile should be 2D

    circ_spline = circle_curve.splines.new('POLY')
    circ_spline.points.add(circle_resolution - 1)

    # Build unit circle in XY plane
    for i in range(circle_resolution):
        angle = (2.0 * math.pi * i) / circle_resolution
        cx = math.cos(angle) * radius
        cy = math.sin(angle) * radius
        circ_spline.points[i].co = (cx, cy, 0.0, 1.0)

    # Close the poly spline (POLY splines have an attribute use_cyclic_u)
    circ_spline.use_cyclic_u = True

    bevel_obj = bpy.data.objects.new(name + '_BevelObject', circle_curve)
    bpy.context.collection.objects.link(bevel_obj)

    # Ensure transforms are clean (no non-uniform scale/rotation)
    bevel_obj.location = (0.0, 0.0, 0.0)
    bevel_obj.rotation_euler = (0.0, 0.0, 0.0)
    bevel_obj.scale = (1.0, 1.0, 1.0)

    # ---------- Assign bevel object to the path curve datablock ----------
    # Important: assign to the curve datablock of the path object
    path_obj.data.bevel_mode = 'OBJECT'
    path_obj.data.bevel_object = bevel_obj
    # Optionally set resolution for path interpolation
    path_obj.data.resolution_u = 6

    # If you want the pipe to use more geometry along the path:
    path_obj.data.bevel_resolution = 4

    return path_obj, bevel_obj

def convert_curve_to_mesh(curve_obj):
    bpy.context.view_layer.objects.active = curve_obj
    curve_obj.select_set(True)
    bpy.ops.object.convert(target='MESH')
    return bpy.context.view_layer.objects.active


def boolean_union(target_obj, tool_obj):
    mod = target_obj.modifiers.new(name='GPX_Bool', type='BOOLEAN')
    mod.operation = 'UNION'
    mod.object = tool_obj
    bpy.context.view_layer.objects.active = target_obj
    bpy.ops.object.modifier_apply(modifier=mod.name)

# def boolean_difference(target_obj, tool_obj):
#     """Robust boolean DIFFERENCE: subtract `tool_obj` from `target_obj`.
#
#     Improvements to avoid accidental UNION results:
#     - Ensures both objects are meshes and converted if needed.
#     - Applies transforms on both objects (location/rotation/scale) before boolean.
#     - Ensures the boolean modifier uses DIFFERENCE and applies it on the target.
#     - Makes the tool object visible and selectable for the operation.
#     - Returns True on success, False on failure.
#     """
#     # Ensure objects exist
#     if target_obj is None or tool_obj is None:
#         print('boolean_union: missing target or tool object')
#         return False
#
#     # Convert curve tool to mesh if needed
#     if tool_obj.type == 'CURVE':
#         bpy.context.view_layer.objects.active = tool_obj
#         tool_obj.select_set(True)
#         try:
#             bpy.ops.object.convert(target='MESH')
#         except Exception as e:
#             print('Failed to convert tool curve to mesh:', e)
#             return False
#         # get the converted mesh object (active)
#         tool_obj = bpy.context.view_layer.objects.active
#
#     # Make sure target is mesh
#     if target_obj.type != 'MESH':
#         bpy.context.view_layer.objects.active = target_obj
#         target_obj.select_set(True)
#         try:
#             bpy.ops.object.convert(target='MESH')
#         except Exception as e:
#             print('Failed to convert target to mesh:', e)
#             return False
#         target_obj = bpy.context.view_layer.objects.active
#
#     # Ensure both are selectable and visible
#     for o in (target_obj, tool_obj):
#         o.hide_set(False)
#         o.hide_viewport = False
#         o.hide_render = False
#         o.select_set(False)
#
#     # Apply transforms to both objects (important for boolean correctness)
#     bpy.context.view_layer.objects.active = target_obj
#     target_obj.select_set(True)
#     try:
#         bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
#     except Exception:
#         # in some contexts this may fail; continue anyway
#         pass
#     target_obj.select_set(False)
#
#     bpy.context.view_layer.objects.active = tool_obj
#     tool_obj.select_set(True)
#     try:
#         bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
#     except Exception:
#         pass
#     tool_obj.select_set(False)
#
#     # Ensure tool is not inside a collection that makes it inactive for the boolean
#     # (just make sure it's linked to the current collection)
#     if tool_obj.name not in bpy.context.collection.objects:
#         bpy.context.collection.objects.link(tool_obj)
#
#     # Create boolean modifier on the target
#     bpy.context.view_layer.objects.active = target_obj
#     target_obj.select_set(True)
#     mod = target_obj.modifiers.new(name='GPX_Diff', type='BOOLEAN')
#     mod.operation = 'DIFFERENCE'
#     mod.object = tool_obj
#     # try to use exact solver for cleaner topology when available
#     try:
#         mod.solver = 'EXACT'
#     except Exception:
#         pass
#
#     # Apply the modifier
#     try:
#         bpy.ops.object.modifier_apply(modifier=mod.name)
#     except Exception as e:
#         print('Boolean apply failed:', e)
#         return False
#
#     return True

def boolean_difference(target_obj, tool_obj):
    """Robust boolean DIFFERENCE: subtract `tool_obj` from `target_obj`.

    Improvements to avoid accidental UNION results:
    - Ensures both objects are meshes and converted if needed.
    - Applies transforms on both objects (location/rotation/scale) before boolean.
    - Remeshes the tool mesh with two remesh modifiers (BLOCKS then VOXEL) to produce a clean solid for boolean.
    - Applies the boolean modifier (DIFFERENCE) on the target.
    - Returns True on success, False on failure.
    """
    # Ensure objects exist
    if target_obj is None or tool_obj is None:
        print('boolean_union: missing target or tool object')
        return False

    # Convert curve tool to mesh if needed
    if tool_obj.type == 'CURVE':
        bpy.context.view_layer.objects.active = tool_obj
        tool_obj.select_set(True)
        try:
            bpy.ops.object.convert(target='MESH')
        except Exception as e:
            print('Failed to convert tool curve to mesh:', e)
            return False
        # get the converted mesh object (active)
        tool_obj = bpy.context.view_layer.objects.active

    # Make sure target is mesh
    if target_obj.type != 'MESH':
        bpy.context.view_layer.objects.active = target_obj
        target_obj.select_set(True)
        try:
            bpy.ops.object.convert(target='MESH')
        except Exception as e:
            print('Failed to convert target to mesh:', e)
            return False
        target_obj = bpy.context.view_layer.objects.active

    # Ensure both are selectable and visible
    for o in (target_obj, tool_obj):
        o.hide_set(False)
        o.hide_viewport = False
        o.hide_render = False
        o.select_set(False)

    # Apply transforms to both objects (important for boolean correctness)
    bpy.context.view_layer.objects.active = target_obj
    target_obj.select_set(True)
    try:
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    except Exception:
        pass
    target_obj.select_set(False)

    bpy.context.view_layer.objects.active = tool_obj
    tool_obj.select_set(True)
    try:
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    except Exception:
        pass
    tool_obj.select_set(False)

    # Ensure tool is linked to current collection
    if tool_obj.name not in bpy.context.collection.objects:
        bpy.context.collection.objects.link(tool_obj)

    # --- Remesh the tool object to produce a solid, boolean-friendly mesh ---
    # We will apply two remesh modifiers in sequence: BLOCKS (octree_depth=11) then VOXEL (voxel_size=0.144773)
    bpy.context.view_layer.objects.active = tool_obj
    tool_obj.select_set(True)

    try:
        rem1 = tool_obj.modifiers.new(name='GPX_Remesh_Blocks', type='REMESH')
        rem1.mode = 'BLOCKS'
        rem1.octree_depth = 11
        # apply
        bpy.ops.object.modifier_apply(modifier=rem1.name)
    except Exception as e:
        print('Failed to apply BLOCKS remesh:', e)
        # continue even if remesh fails

    try:
        rem2 = tool_obj.modifiers.new(name='GPX_Remesh_Voxel', type='REMESH')
        rem2.mode = 'VOXEL'
        rem2.voxel_size = 0.144773
        bpy.ops.object.modifier_apply(modifier=rem2.name)
    except Exception as e:
        print('Failed to apply VOXEL remesh:', e)
        # continue even if remesh fails

    tool_obj.select_set(False)

    # Create boolean modifier on the target
    bpy.context.view_layer.objects.active = target_obj
    target_obj.select_set(True)
    mod = target_obj.modifiers.new(name='GPX_Diff', type='BOOLEAN')
    mod.operation = 'DIFFERENCE'
    mod.object = tool_obj
    try:
        mod.solver = 'EXACT'
    except Exception:
        pass

    # Apply the modifier
    try:
        bpy.ops.object.modifier_apply(modifier=mod.name)
    except Exception as e:
        print('Boolean apply failed:', e)
        return False

    return True


# ----------------------- Main -----------------------

def main(args):
    """Main entry. Requires an args dict with keys: stl, gpx, top_left, bottom_right, optional path_width, path_height, z_offset, boolean_union.
    This function does NOT parse sys.argv; that only happens when the script is run as __main__.
    """
    required = ['stl', 'gpx', 'top_left', 'bottom_right']
    for r in required:
        if r not in args or not args[r]:
            raise ValueError(f"Missing required arg: {r}")

    stl_path = args['stl']
    gpx_path = args['gpx']
    top_left = tuple(map(float, args['top_left'].split(',')))
    bottom_right = tuple(map(float, args['bottom_right'].split(',')))
    path_width_mm = float(args.get('path_width') or 4.0)
    path_height_mm = float(args.get('path_height') or 1.0)
    z_offset_mm = float(args.get('z_offset') or 0.5)
    boolean_union_flag = (str(args.get('boolean_union') or 'no').lower() in ['yes', 'true', '1'])

    mm = 0.001
    bevel_depth = (path_width_mm/2.0) * mm
    path_height = path_height_mm * mm
    z_offset = z_offset_mm * mm

    ensure_clear_scene()
    terrain = import_stl(stl_path)
    gpx_points = parse_gpx(gpx_path)
    ref_lat, ref_lon = top_left
    gpx_local = compute_gpx_local_coords(gpx_points, ref_lat, ref_lon)

    # xs = [p[0] for p in gpx_local]
    # ys = [p[1] for p in gpx_local]
    # gpx_min_x, gpx_min_y = min(xs), min(ys)
    # gpx_max_x, gpx_max_y = max(xs), max(ys)
    # gpx_width_m = gpx_max_x - gpx_min_x
    # gpx_height_m = gpx_max_y - gpx_min_y
    #
    # (tmin_x, tmin_y), (tmax_x, tmax_y) = get_bbox_xy(terrain)
    # terrain_width = tmax_x - tmin_x
    # terrain_height = tmax_y - tmin_y
    #
    # scale_x = terrain_width / gpx_width_m
    # scale_y = terrain_height / gpx_height_m
    # scale = min(scale_x, scale_y)
    #
    # gpx_norm = [((x - gpx_min_x), (y - gpx_min_y)) for x, y in gpx_local]
    # mapped_xy = [(tmin_x + nx * scale, tmin_y + ny * scale) for nx, ny in gpx_norm]


    # Compute terrain bbox in model coordinates
    (tmin_x, tmin_y), (tmax_x, tmax_y) = get_bbox_xy(terrain)
    terrain_width = tmax_x - tmin_x
    terrain_height = tmax_y - tmin_y
    if terrain_width == 0 or terrain_height == 0:
        raise RuntimeError("Terrain bounding box has zero width/height in X/Y.")

    # --- CORRECT GPS -> model mapping using the provided corner args ---
    # Provided corners define the GPS bounding box. Use only those.
    # top_left is reference origin (0,0) in our local meter conversion.
    tl_local_x, tl_local_y = 0.0, 0.0
    br_local_x, br_local_y = latlon_to_local_m(bottom_right[0], bottom_right[1], ref_lat, ref_lon)

    gp_x_min = min(tl_local_x, br_local_x)
    gp_x_max = max(tl_local_x, br_local_x)
    gp_y_min = min(tl_local_y, br_local_y)
    gp_y_max = max(tl_local_y, br_local_y)

    gpx_width_m = gp_x_max - gp_x_min
    gpx_height_m = gp_y_max - gp_y_min
    if gpx_width_m == 0 or gpx_height_m == 0:
        raise ValueError('GPS bbox computed from supplied corners has zero width or height; check your top_left/bottom_right coordinates.')

    # Normalize track points relative to this GPS bbox (0..1)
    # Note: gpx_local points are relative to top_left origin used above
    gpx_norm = [((x - gp_x_min) / gpx_width_m, (y - gp_y_min) / gpx_height_m) for x, y in gpx_local]

    # Map normalized [0..1] -> terrain bbox [tmin..tmax]
    mapped_xy = []
    for nx, ny in gpx_norm:
        mx = tmin_x + nx * terrain_width
        my = tmin_y + ny * terrain_height
        mapped_xy.append((mx, my))
    # --- end GPS -> model mapping ---


    deps = bpy.context.evaluated_depsgraph_get()

    # determine ray start height
    terr_eval = terrain.evaluated_get(deps)
    terr_mesh = terr_eval.to_mesh()
    max_z = max((v.co.z for v in terr_mesh.vertices)) if terr_mesh.vertices else 0.0
    terr_eval.to_mesh_clear()
    ray_start_z = max_z + 10.0

    points_3d = []
    for (mx, my) in mapped_xy:
        z = raycast_z_at_xy(terrain, mx, my, deps, z_above=ray_start_z)
        if z is None:
            z = nearest_vertex_z(terrain, mx, my)
            if z is None:
                z = 0.0
        points_3d.append((mx, my, z + z_offset + path_height/2.0))

    # curve_obj = create_curve_from_points(points_3d, name='GPXPath', bevel_depth=bevel_depth)
    # mesh_obj = convert_curve_to_mesh(curve_obj)
    # mesh_obj.name = 'GPXPathMesh'

    # pipe_radius = (path_width_mm/2.0) * mm   # same as previous bevel, but explicit radius
    # pipe_radius = 0.73
    # path_obj = create_pipe_from_points(points_3d, radius=pipe_radius, name='GPXPathPipe', circle_resolution=16)
    # mesh_obj = convert_curve_to_mesh(path_obj)
    # mesh_obj.name = 'GPXPathPipeMesh'
    #
    # if boolean_union_flag:
    #     boolean_difference(terrain, mesh_obj)
    #     try:
    #         bpy.data.objects.remove(mesh_obj, do_unlink=True)
    #     except Exception:
    #         pass


    # Create two pipes: one for boolean subtraction (slightly larger), one for display
    # pipe_radius = (path_width_mm / 2.0) * mm  # radius in meters
    pipe_radius = 0.73
    boolean_pipe_radius = pipe_radius * 1.1  # increase by 10% for subtraction

    # Create boolean subtraction pipe
    bool_pipe_obj, bool_bevel_obj = create_pipe_from_points(
        points_3d, radius=boolean_pipe_radius, name='GPXPathPipe_Boolean', circle_resolution=16
    )
    bool_mesh_obj = convert_curve_to_mesh(bool_pipe_obj)
    bool_mesh_obj.name = 'GPXPathPipeMesh_Boolean'

    # Create display pipe
    display_pipe_obj, display_bevel_obj = create_pipe_from_points(
        points_3d, radius=pipe_radius, name='GPXPathPipe_Display', circle_resolution=16
    )
    display_mesh_obj = convert_curve_to_mesh(display_pipe_obj)
    display_mesh_obj.name = 'GPXPathPipeMesh_Display'

    # Optionally boolean subtract (larger pipe) from terrain
    if boolean_union_flag:
        boolean_difference(terrain, bool_mesh_obj)
        try:
            bpy.data.objects.remove(bool_mesh_obj, do_unlink=True)
        except Exception:
            pass
        try:
            bpy.data.objects.remove(bool_bevel_obj, do_unlink=True)
        except Exception:
            pass

    # Cleanup bevel objects for display pipe if not needed
    try:
        bpy.data.objects.remove(display_bevel_obj, do_unlink=True)
    except Exception:
        pass






    print('Done. Objects in scene:')
    for obj in bpy.context.scene.objects:
        print(' -', obj.name)

# ----------------------- Defaults for Scripting Tab -----------------------
DEFAULT_ARGS = {
    'stl': 'terrain.stl',
    'gpx': 'hike.gpx',
    'top_left': '00.000,00.0000',
    'bottom_right': '00.000,00.0000',
    'path_width': '4',
    'path_height': '1',
    'z_offset': '0.5',
    'boolean_union': 'yes',

}

if __name__ == "__main__":
    parsed = parse_cli_args()
    if not parsed:
        parsed = DEFAULT_ARGS
    main(parsed)
