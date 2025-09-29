"""
Usage:
    python map-with-photos.py track.gpx photos_dir out.html
"""
import sys
import os
import math
import base64
import io
from datetime import datetime, timezone
from math import radians, cos, sin, asin, sqrt

import gpxpy
from PIL import Image, ExifTags
import exifread
import folium
from folium import IFrame
from folium.plugins import MarkerCluster

# ---------- Config ----------
THUMB_SIZE = (60, 60)
PREVIEW_MAX = (600, 400)
EMBED_IMAGES = True
TIME_MATCHING = True
DOWNSAMPLE_GPX = 1
SMOOTH_SPEED = 1

# ---------- Helpers ----------
def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    R = 6371000
    return R * c

def exif_gps_to_decimal(gps_tags):
    try:
        lat_ref = str(gps_tags.get('GPS GPSLatitudeRef'))
        lon_ref = str(gps_tags.get('GPS GPSLongitudeRef'))
        lat_vals = gps_tags.get('GPS GPSLatitude')
        lon_vals = gps_tags.get('GPS GPSLongitude')
        if not lat_vals or not lon_vals:
            return None
        def _to_deg(values):
            d = float(values.values[0])
            m = float(values.values[1])
            s = float(values.values[2])
            return d + m/60.0 + s/3600.0
        lat = _to_deg(lat_vals)
        lon = _to_deg(lon_vals)
        if lat_ref.upper() == 'S':
            lat = -lat
        if lon_ref.upper() == 'W':
            lon = -lon
        return (lat, lon)
    except Exception:
        return None

def read_exif(filepath):
    with open(filepath, 'rb') as f:
        tags = exifread.process_file(f, details=False, stop_tag='UNDEF')
    return tags

def extract_photo_info(path):
    tags = read_exif(path)
    gps = exif_gps_to_decimal(tags)
    dt = None
    for tag in ('EXIF DateTimeOriginal', 'EXIF DateTimeDigitized', 'Image DateTime'):
        if tag in tags:
            try:
                txt = str(tags[tag])
                dt = datetime.strptime(txt, "%Y:%m:%d %H:%M:%S")
                break
            except Exception:
                continue
    return {'path': path, 'gps': gps, 'datetime': dt}

def create_thumbnail_b64(image_path, thumb_size=THUMB_SIZE, preview_max=PREVIEW_MAX):
    im = Image.open(image_path)

    try:
        for orientation in ExifTags.TAGS.keys():
            if ExifTags.TAGS[orientation] == 'Orientation':
                break
        exif = im._getexif()
        if exif is not None:
            orientation_value = exif.get(orientation)
            if orientation_value == 3:
                im = im.rotate(180, expand=True)
            elif orientation_value == 6:
                im = im.rotate(270, expand=True)
            elif orientation_value == 8:
                im = im.rotate(90, expand=True)
    except Exception:
        pass


    if im.mode not in ("RGB", "RGBA"):
        im = im.convert("RGB")
    thumb = im.copy()
    thumb.thumbnail(thumb_size, Image.LANCZOS)
    bio = io.BytesIO()
    thumb.save(bio, format='JPEG', quality=75)
    thumb_b64 = base64.b64encode(bio.getvalue()).decode('utf-8')
    thumb_mime = 'image/jpeg'
    preview = im.copy()
    preview.thumbnail(preview_max, Image.LANCZOS)
    bio2 = io.BytesIO()
    preview.save(bio2, format='JPEG', quality=80)
    preview_b64 = base64.b64encode(bio2.getvalue()).decode('utf-8')
    preview_mime = 'image/jpeg'
    return thumb_b64, preview_b64, thumb_mime, preview_mime


def add_rectangle_to_map(folium_map, top_left, bottom_right, color="blue", fill=True, fill_opacity=0.2):
    """
    Draw a rectangle on a folium map.

    Parameters:
        folium_map (folium.Map): The map to draw on.
        top_left (tuple): GPS coordinates (lat, lon) for the top-left corner.
        bottom_right (tuple): GPS coordinates (lat, lon) for the bottom-right corner.
        color (str): Outline color of the rectangle.
        fill (bool): Whether to fill the rectangle.
        fill_opacity (float): Opacity of the fill.
    """
    top_right = (top_left[0], bottom_right[1])
    bottom_left = (bottom_right[0], top_left[1])

    bounds = [top_left, top_right, bottom_right, bottom_left, top_left]  # Closed polygon

    folium.PolyLine(bounds, color=color, weight=2).add_to(folium_map)
    folium.Polygon(bounds, color=color, fill=fill, fill_opacity=fill_opacity).add_to(folium_map)

    return folium_map


# ---------- Load GPX ----------
def load_gpx_points(gpx_path, downsample=1):
    with open(gpx_path, 'r', encoding='utf-8') as fh:
        gpx = gpxpy.parse(fh)
    pts = []
    for tr in gpx.tracks:
        for seg in tr.segments:
            for i, p in enumerate(seg.points):
                if i % downsample != 0:
                    continue
                if p.time is None:
                    raise ValueError("GPX has points without timestamps; speed calculation requires time.")
                pts.append({'lat': p.latitude, 'lon': p.longitude, 'time': p.time, 'ele': p.elevation})
    if not pts:
        raise ValueError("No track points found in GPX")
    return pts

# ---------- Compute segment speeds ----------
def compute_segments(track_pts, smooth_window=1):
    segs = []
    n = len(track_pts)
    for i in range(n - 1):
        a = track_pts[i]
        b = track_pts[i + 1]
        dt = (b['time'] - a['time']).total_seconds()
        dist = haversine(a['lon'], a['lat'], b['lon'], b['lat'])
        if dt <= 0 or dist == 0:
            speed_kmh = 0.0
            pace = None
        else:
            speed_kmh = (dist / 1000.0) / (dt / 3600.0)
            pace = (dt / 60.0) / (dist / 1000.0)
        segs.append({
            'coords': [[a['lon'], a['lat']], [b['lon'], b['lat']]],
            'distance_m': dist,
            'delta_s': dt,
            'speed_kmh': speed_kmh,
            'pace_min_per_km': pace,
            'start_time': a['time'],
            'end_time': b['time']
        })
    if smooth_window and smooth_window > 1:
        speeds = [s['speed_kmh'] for s in segs]
        smoothed = []
        for i in range(len(speeds)):
            lo = max(0, i - smooth_window // 2)
            hi = min(len(speeds), i + smooth_window // 2 + 1)
            smoothed.append(sum(speeds[lo:hi]) / (hi - lo))
        for i, s in enumerate(segs):
            s['speed_kmh'] = smoothed[i]
            s['pace_min_per_km'] = 60.0 / s['speed_kmh'] if s['speed_kmh'] > 0 else None
    return segs

def format_pace(p):
    if p is None:
        return "—"
    mins = int(math.floor(p))
    secs = int(round((p - mins) * 60))
    return f"{mins}:{secs:02d} min/km"

def seconds_to_hms(s):
    if s is None:
        return "—"
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{sec:02d}s"
    return f"{sec}s"

# ---------- Color utilities (no branca) ----------
def hex_to_rgb(hexc):
    hexc = hexc.lstrip('#')
    return tuple(int(hexc[i:i+2], 16) for i in (0, 2, 4))

def rgb_to_hex(rgb):
    return '#%02x%02x%02x' % tuple(max(0, min(255, int(round(c)))) for c in rgb)

def lerp(a, b, t):
    return a + (b - a) * t

def interpolate_color(color_stops, t):
    """
    color_stops: list of hex strings, t in [0,1]
    Interpolates across stops.
    """
    if t <= 0:
        return color_stops[0]
    if t >= 1:
        return color_stops[-1]
    n = len(color_stops) - 1
    pos = t * n
    i = int(math.floor(pos))
    frac = pos - i
    c1 = color_stops[i].lstrip('#')
    c2 = color_stops[i+1].lstrip('#')
    r1, g1, b1 = int(c1[0:2],16), int(c1[2:4],16), int(c1[4:6],16)
    r2, g2, b2 = int(c2[0:2],16), int(c2[2:4],16), int(c2[4:6],16)
    r = lerp(r1, r2, frac)
    g = lerp(g1, g2, frac)
    b = lerp(b1, b2, frac)
    return rgb_to_hex((r,g,b))

def make_legend_html(vmin, vmax, color_stops, title='Speed (km/h)'):
    """
    Return a small HTML block with a horizontal gradient and min/max labels.
    """
    grad_colors = ','.join(color_stops)
    html = f"""
    <div style="position: fixed; bottom: 50px; left: 10px; z-index:9999;
                background: white; padding:8px; border-radius:6px; box-shadow:0 2px 6px rgba(0,0,0,0.2);">
      <div style="font-weight:600; margin-bottom:6px;">{title}</div>
      <div style="height:12px; width:180px; background: linear-gradient(90deg, {grad_colors}); border-radius:6px;"></div>
      <div style="display:flex; justify-content:space-between; font-size:12px; margin-top:4px;">
        <div>{vmin:.1f}</div><div>{vmax:.1f}</div>
      </div>
    </div>
    """
    return html

# ---------- Main builder ----------
def build_map(gpx_file, photos_dir, out_html):
    track_pts = load_gpx_points(gpx_file, downsample=DOWNSAMPLE_GPX)
    segments = compute_segments(track_pts, smooth_window=SMOOTH_SPEED)

    total_dist_m = sum(s['distance_m'] for s in segments)
    total_time_s = sum(s['delta_s'] for s in segments)
    moving_time_s = sum(s['delta_s'] for s in segments if s['speed_kmh'] > 0.5)
    avg_speed_kmh = (total_dist_m / 1000.0) / (moving_time_s / 3600.0) if moving_time_s > 0 else 0.0

    speeds = [s['speed_kmh'] for s in segments if s['speed_kmh'] is not None]
    vmin = 0.0
    vmax = 7.0

    # define color stops similar to the previous gradient
    # color_stops = ['#0000ff', '#00ff00', '#ffa500', '#ff0000']  # blue -> green -> orange -> red
    color_stops = [
        '#2b83ba',  # deep teal
        '#4c81b8',  # teal shade
        '#7580b6',  # bluish-purple shade
        '#9c7ec4',  # purple shade
        '#ab47bc'   # deep purple
    ]

    # build features
    features = []
    for s in segments:
        speed = float(s['speed_kmh'])
        # map speed to 0..1
        t = 0.0 if vmax == vmin else (speed - vmin) / (vmax - vmin)
        color = interpolate_color(color_stops, max(0.0, min(1.0, t)))
        pace = s['pace_min_per_km']
        popup_html = f"Speed: {speed:.2f} km/h<br>Pace: {format_pace(pace)}<br>Dist: {s['distance_m']:.1f} m<br>Time: {seconds_to_hms(s['delta_s'])}"
        feat = {
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": s['coords']},
            "properties": {"speed_kmh": speed, "pace": format_pace(pace), "popup": popup_html, "color": color}
        }
        features.append(feat)
    geojson = {"type": "FeatureCollection", "features": features}

    start_center = (track_pts[0]['lat'], track_pts[0]['lon'])
    m = folium.Map(location=start_center, zoom_start=13, tiles='OpenStreetMap', max_zoom=19, update_when_idle=True, keepBuffer=10)
    # folium.TileLayer(
    #     tiles="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    #     attr="OpenStreetMap",
    #     max_zoom=19,
    # keepBuffer=10,
    #     update_when_idle=True
    # ).add_to(m)
    base_coords = [(p['lat'], p['lon']) for p in track_pts]
    folium.PolyLine(base_coords, color='#AAAAAA', weight=2, opacity=0.5).add_to(m)

    def style_function(feature):
        return {
            'color': feature['properties'].get('color', '#000000'),
            'weight': 4,
            'opacity': 0.9
        }

    gj = folium.GeoJson(geojson, style_function=style_function,
                        tooltip=folium.GeoJsonTooltip(fields=['speed_kmh','pace'],
                                                     aliases=['Speed (km/h):','Pace:'],
                                                     localize=True))
    gj.add_to(m)

    # add legend (no branca)
    legend = make_legend_html(vmin, vmax, color_stops, title='Speed (km/h)')
    # folium.Element expects proper HTML; add to map root
    m.get_root().html.add_child(folium.Element(legend))

    # small stats box (top-left)
    stats_html = f"""
    <div style="position: fixed; top: 10px; left: 10px; z-index:9999;
                background: white; padding:8px; border-radius:6px; box-shadow: 0 2px 6px rgba(0,0,0,0.2);">
      <b>Stats</b><br>
      Distance: {total_dist_m/1000.0:.2f} km<br>
      Moving time: {seconds_to_hms(moving_time_s)}<br>
      Avg speed: {avg_speed_kmh:.2f} km/h
    </div>
    """
    m.get_root().html.add_child(folium.Element(stats_html))

    # --- photos (same as before) ---
    exts = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
    photo_files = [os.path.join(photos_dir, f) for f in sorted(os.listdir(photos_dir)) if f.endswith(exts)]
    photos = []
    for p in photo_files:
        try:
            info = extract_photo_info(p)
            photos.append(info)
        except Exception as e:
            print("Skipping", p, "EXIF read error:", e)
    mapped = []
    for ph in photos:
        if ph['gps'] is not None:
            lat, lon = ph['gps']
            mapped.append({'path': ph['path'], 'lat': lat, 'lon': lon, 'datetime': ph['datetime']})
        else:
            if TIME_MATCHING and ph['datetime'] is not None:
                best = None
                best_dt_diff = None
                target = ph['datetime']
                for tp in track_pts:
                    if tp['time'] is None:
                        continue
                    dt_tp = tp['time']
                    if dt_tp.tzinfo is not None:
                        dt_tp: datetime = dt_tp.astimezone(timezone.utc).replace(tzinfo=None)
                        dt_tp = dt_tp.replace(hour=dt_tp.hour + 2)
                        # dt_tp = dt_tp.replace(tzinfo=None)
                    diff = abs((dt_tp - target).total_seconds())
                    if best is None or diff < best_dt_diff:
                        best = tp
                        best_dt_diff = diff
                if best:
                    mapped.append({'path': ph['path'], 'lat': best['lat'], 'lon': best['lon'], 'datetime': ph['datetime']})
            else:
                print("No GPS in EXIF and time-matching disabled — skipping:", ph['path'])

    # hover CSS/JS (same overlay preview approach)
    hover_css = f"""
    <style>
      .photo-thumb {{ width: {THUMB_SIZE[0]}px; height: {THUMB_SIZE[1]}px; object-fit: cover; border-radius: 4px;
                      box-shadow: 0 1px 4px rgba(0,0,0,0.25); cursor: pointer; pointer-events: auto; }}
      .photo-hover {{ position: absolute; z-index: 1000000; max-width: 320px; max-height: 240px; border-radius: 6px;
                      box-shadow: 0 6px 20px rgba(0,0,0,0.45); pointer-events: none; transform-origin: top left; }}
    </style>
    """
    m.get_root().html.add_child(folium.Element(hover_css))

    hover_js = """
    <script>
    (function() {
      function attachHoverPreview() {
        var container = document.querySelector('.leaflet-container');
        if (!container) { setTimeout(attachHoverPreview, 200); return; }
        document.querySelectorAll('.photo-thumb').forEach(function(img) {
          if (img._hoverAttached) return; img._hoverAttached = true;
          img.addEventListener('mouseenter', function(ev) {
            var src = img.getAttribute('data-preview'); if (!src) return;
            var preview = document.createElement('img'); preview.className = 'photo-hover'; preview.src = src;
            var rectMap = container.getBoundingClientRect(); var rectImg = img.getBoundingClientRect();
            var left = (rectImg.left - rectMap.left) + rectImg.width + 8; var top  = (rectImg.top  - rectMap.top) - 8;
            var maxWidth = Math.min(320, rectMap.width * 0.6); var previewWidth = maxWidth;
            if (left + previewWidth > rectMap.width) { left = (rectImg.left - rectMap.left) - previewWidth - 12; }
            if (top < 4) top = rectImg.top - rectMap.top;
            preview.style.left = left + 'px'; preview.style.top = top + 'px';
            container.appendChild(preview); img._previewEl = preview;
          });
          img.addEventListener('mouseleave', function(ev) { if (img._previewEl) { img._previewEl.remove(); img._previewEl = null; }});
          img.addEventListener('click', function(ev) { if (img._previewEl) { img._previewEl.remove(); img._previewEl = null; }});
        });
      }
      attachHoverPreview();
      var mapRoot = document.querySelector('#map') || document.body;
      var obs = new MutationObserver(function() { attachHoverPreview(); });
      obs.observe(mapRoot, { childList: true, subtree: true });
    })();
    </script>
    """
    m.get_root().html.add_child(folium.Element(hover_js))

    cluster = MarkerCluster().add_to(m)
    if mapped:
        for item in mapped:
            path = item['path']; lat = item['lat']; lon = item['lon']; fname = os.path.basename(path)
            dtstr = item['datetime'].isoformat() if item.get('datetime') else ''
            if EMBED_IMAGES:
                try:
                    thumb_b64, preview_b64, thumb_mime, preview_mime = create_thumbnail_b64(path)
                    thumb_src = f"data:{thumb_mime};base64,{thumb_b64}"
                    preview_src = f"data:{preview_mime};base64,{preview_b64}"
                except Exception as e:
                    print("Failed to create thumbnail for", path, e)
                    continue
            else:
                thumb_src = path; preview_src = path
            html = f"""<div style="position:relative; display:inline-block;">
                        <img class="photo-thumb" src="{thumb_src}" data-preview="{preview_src}" title="{fname}">
                       </div>"""
            icon = folium.DivIcon(html=html, icon_size=(THUMB_SIZE[0], THUMB_SIZE[1]),
                                  icon_anchor=(THUMB_SIZE[0]//2, THUMB_SIZE[1]//2))
            popup_html = f"""
            <div style="max-width: 650px;">
              <h4 style="margin:0 0 6px 0;">{fname}</h4>
              <img src="{preview_src}" style="max-width:100%; height:auto; display:block; margin-bottom:6px; border-radius:4px;" />
              <div style="font-size:90%; color:#333">Location: {lat:.6f}, {lon:.6f}</div>
              <div style="font-size:90%; color:#666">Time: {dtstr}</div>
            </div>
            """
            iframe = IFrame(popup_html, width=PREVIEW_MAX[0]+40, height=PREVIEW_MAX[1]+120)
            popup = folium.Popup(iframe, max_width=PREVIEW_MAX[0]+60)
            folium.Marker(location=(lat, lon), icon=icon, popup=popup).add_to(cluster)

    # add_rectangle_to_map(
    #     m,
    #     top_left=(49.40598, 17.76561),
    #     bottom_right=(49.35325, 17.87200),
    #     color="red",
    #     fill=True,
    #     fill_opacity=0.3
    # )
    #
    # add_rectangle_to_map(
    #     m,
    #     top_left=(49.412, 17.7645),
    #     bottom_right=(49.342, 17.8845),
    #     color="blue",
    #     fill=True,
    #     fill_opacity=0.3
    # )



    m.save(out_html)
    print(f"Saved map with speed overlay to {out_html}")
    print(f"Total distance: {total_dist_m/1000.0:.2f} km, moving time {seconds_to_hms(moving_time_s)}, avg speed {avg_speed_kmh:.2f} km/h")

# ---------- CLI ----------
def main():
    if len(sys.argv) < 4:
        print("Usage: python gpx_with_speed_nobranca.py track.gpx photos_dir out.html")
        sys.exit(1)
    gpx_file = sys.argv[1]; photos_dir = sys.argv[2]; out_html = sys.argv[3]
    if not os.path.isfile(gpx_file):
        print("GPX file not found:", gpx_file); sys.exit(1)
    if not os.path.isdir(photos_dir):
        print("Photos directory not found:", photos_dir); sys.exit(1)
    build_map(gpx_file, photos_dir, out_html)

if __name__ == "__main__":
    main()
