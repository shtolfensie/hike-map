import gpxpy
import folium

def load_gpx_tracks(path):
    with open(path, 'r', encoding='utf-8') as f:
        gpx = gpxpy.parse(f)
    tracks = []
    for tr in gpx.tracks:
        for seg in tr.segments:
            coords = [(p.latitude, p.longitude, p.elevation) for p in seg.points]
            if coords:
                tracks.append(coords)
    return tracks

def main(infile, out_html="map.html"):
    tracks = load_gpx_tracks(infile)
    if not tracks:
        raise SystemExit("No track points found.")

    # center map on first point
    first = tracks[0][0]
    m = folium.Map(location=(first[0], first[1]), zoom_start=13, tiles="OpenStreetMap")

    # add several tile options (user can toggle in the control)
    # folium.TileLayer('Stamen Terrain').add_to(m)
    # folium.TileLayer('Stamen Toner').add_to(m)
    # folium.TileLayer('CartoDB positron').add_to(m)
    folium.LayerControl().add_to(m)

    # plot each track segment as a PolyLine; color by segment index
    for i, seg in enumerate(tracks):
        latlons = [(lat, lon) for lat, lon, _e in seg]
        folium.PolyLine(latlons, weight=4, opacity=0.9,
                        popup=f"segment {i}, {len(latlons)} pts").add_to(m)
        # optionally add start/end markers
        folium.CircleMarker(latlons[0], radius=4, color='green', fill=True, popup="start").add_to(m)
        folium.CircleMarker(latlons[-1], radius=4, color='red', fill=True, popup="end").add_to(m)

    m.save(out_html)
    print("Saved map to", out_html)

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python gpx_to_folium.py input.gpx [out.html]")
        raise SystemExit(1)
    infile = sys.argv[1]
    out_html = sys.argv[2] if len(sys.argv) > 2 else "map.html"
    main(infile, out_html)
