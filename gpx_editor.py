"""
gpx_editor.py

Usage:
    python gpx_editor.py input.gpx [-o output.gpx]

Controls in the Matplotlib window:
    - Draw a selection with the mouse (lasso). Selection becomes active immediately.
    - Press 'd' to discard currently selected points.
    - Press 'k' to keep (re-include) currently selected points.
    - Press 'u' to undo last change.
    - Press 'r' to reset to the original loaded GPX.
    - Press 's' to save kept points to output file (default: input_edited.gpx or provided -o).
    - Press 'q' or close the window to quit.
"""

import argparse
import sys
import os
from collections import deque

import gpxpy
import gpxpy.gpx
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.widgets import LassoSelector

type GpxFlatPoints = list[dict]

# --- Helper: read GPX -> flattened list of points (lat, lon, elevation, time) ---
def load_gpx_flat(filename: str) -> GpxFlatPoints:
    with open(filename, 'r', encoding='utf-8') as f:
        gpx = gpxpy.parse(f)

    points: list[dict] = []
    # preserve original ordering (tracks -> segments -> points)
    for tr in gpx.tracks:
        for seg in tr.segments:
            for p in seg.points:
                points.append({
                    'latitude': p.latitude,
                    'longitude': p.longitude,
                    'elevation': p.elevation,
                    'time': p.time
                })
    if not points:
        raise ValueError("No track points found in GPX file.")
    return points

# --- Helper: write kept points to a GPX file ---
def save_gpx_from_mask(orig_points: GpxFlatPoints, mask: np.ndarray, out_filename: str):
    """
    orig_points: list of dicts with lat/lon/elevation/time in original order
    mask: boolean array of same length indicating which points to keep
    Writes contiguous runs of True as separate track segments.
    """
    gpx_new = gpxpy.gpx.GPX()
    tr = gpxpy.gpx.GPXTrack()
    gpx_new.tracks.append(tr)
    # Build contiguous segments
    i = 0
    n = len(mask)
    while i < n:
        # find next True run
        while i < n and not mask[i]:
            i += 1
        if i >= n:
            break
        # start of run
        j = i
        while j < n and mask[j]:
            j += 1
        # create a segment from i..j-1
        seg = gpxpy.gpx.GPXTrackSegment()
        for k in range(i, j):
            p = orig_points[k]
            seg.points.append(gpxpy.gpx.GPXTrackPoint(p['latitude'], p['longitude'],
                                                       elevation=p['elevation'],
                                                       time=p['time']))
        tr.segments.append(seg)
        i = j
    with open(out_filename, 'w', encoding='utf-8') as f:
        f.write(gpx_new.to_xml())

# --- Main interactive editor class ---
class GPXEditor:
    def __init__(self, points: GpxFlatPoints):
        """
        points: list of dicts with latitude/longitude/elevation/time
        """
        self.orig_points = points
        self.n = len(points)
        # Convert to numpy arrays for plotting and selection (x=lon, y=lat)
        self.x = np.array([p['longitude'] for p in points])
        self.y = np.array([p['latitude'] for p in points])

        # mask: True = kept; start with all True
        self.mask = np.ones(self.n, dtype=bool)
        # history for undo (deque of masks)
        self.history = deque()
        # current selection indices (boolean or list)
        self.current_selection = np.zeros(self.n, dtype=bool)

        # Setup plot
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.ax.set_title("GPX editor — Lasso select, 'd' discard, 'k' keep, 'u' undo, 's' save")
        self.ax.set_xlabel("Longitude")
        self.ax.set_ylabel("Latitude")
        # Plot scatter for all points; we will update colors by re-drawing
        self.kept_scatter = None
        self.discarded_scatter = None
        self.selected_scatter = None

        # Lasso selector
        self.lasso = LassoSelector(self.ax, onselect=self.on_lasso_select)
        # Connect keypress events
        self.cid_key = self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        # Initial draw
        self.redraw()

    def on_lasso_select(self, verts):
        """Called when lasso selection completes. verts is list of (x,y) vertices."""
        path = Path(verts)
        points_xy = np.column_stack((self.x, self.y))
        new_selection = path.contains_points(points_xy)
        self.current_selection = new_selection
        self.redraw()
        num = np.count_nonzero(self.current_selection)
        self.ax.set_title(f"Selected {num} points. Press 'd' to discard, 'k' to keep, 'u' undo, 's' save.")
        self.fig.canvas.draw_idle()

    def push_history(self):
        # store a copy of current mask for undo
        self.history.append(self.mask.copy())
        # limit history size
        if len(self.history) > 50:
            self.history.popleft()

    def undo(self):
        if not self.history:
            print("Nothing to undo.")
            return
        self.mask = self.history.pop()
        self.current_selection = np.zeros(self.n, dtype=bool)
        self.redraw()
        print("Undo: restored previous mask.")

    def discard_selection(self):
        if not np.any(self.current_selection):
            print("No points selected to discard.")
            return
        self.push_history()
        self.mask[self.current_selection] = False
        self.current_selection = np.zeros(self.n, dtype=bool)
        self.redraw()
        print(f"Discarded selected points. Kept points: {np.count_nonzero(self.mask)}")

    def keep_selection(self):
        if not np.any(self.current_selection):
            print("No points selected to keep.")
            return
        self.push_history()
        self.mask[self.current_selection] = True
        self.current_selection = np.zeros(self.n, dtype=bool)
        self.redraw()
        print(f"Kept selected points. Kept points: {np.count_nonzero(self.mask)}")

    def reset(self):
        self.push_history()
        self.mask = np.ones(self.n, dtype=bool)
        self.current_selection = np.zeros(self.n, dtype=bool)
        self.redraw()
        print("Reset: all points restored (kept).")

    def redraw(self):
        # Clear axes and replot
        self.ax.cla()
        self.ax.set_xlabel("Longitude")
        self.ax.set_ylabel("Latitude")
        # Plot discarded (False) as light gray small points
        discarded_idx = ~self.mask
        kept_idx = self.mask

        if np.any(discarded_idx):
            self.discarded_scatter = self.ax.scatter(self.x[discarded_idx], self.y[discarded_idx],
                                                     s=5, alpha=0.5, label='discarded')
        if np.any(kept_idx):
            # For kept points, plot line connecting them to visualize track; but only between consecutive kept points.
            # We'll draw a simple line by plotting all kept points in order; gaps will connect across removed sections.
            # To prevent connecting across removed parts we plot contiguous runs as separate line segments.
            runs = self._contiguous_runs(kept_idx)
            for run in runs:
                si, ei = run
                self.ax.plot(self.x[si:ei+1], self.y[si:ei+1], linewidth=1.2)
            self.kept_scatter = self.ax.scatter(self.x[kept_idx], self.y[kept_idx], s=8, label='kept')
        # Selected points highlight
        if np.any(self.current_selection):
            self.selected_scatter = self.ax.scatter(self.x[self.current_selection], self.y[self.current_selection],
                                                    s=30, edgecolors='k', facecolors='none', linewidths=0.8, label='selection')

        self.ax.legend(loc='upper right')
        kept_count = np.count_nonzero(self.mask)
        self.ax.set_title(f"Kept points: {kept_count} / {self.n}")

        self.fig.canvas.draw_idle()

    def _contiguous_runs(self, bool_idx):
        """Return list of (start, end) inclusive indices where bool_idx is True in contiguous runs."""
        runs = []
        i = 0
        n = len(bool_idx)
        while i < n:
            if bool_idx[i]:
                start = i
                j = i + 1
                while j < n and bool_idx[j]:
                    j += 1
                runs.append((start, j-1))
                i = j
            else:
                i += 1
        return runs

    def on_key(self, event):
        key = event.key
        if key is None:
            return
        key = key.lower()
        if key == 'd':
            self.discard_selection()
        elif key == 'k':
            self.keep_selection()
        elif key == 'u':
            self.undo()
        elif key == 'r':
            self.reset()
        elif key == 's':
            # prompt for filename via console input (blocking) — simpler than GUI file dialog
            default = "edited_output.gpx"
            out = input(f"Enter output GPX filename (default: {default}): ").strip()
            if out == '':
                out = default
            try:
                save_gpx_from_mask(self.orig_points, self.mask, out)
                print(f"Saved {np.count_nonzero(self.mask)} points to {out}")
            except Exception as e:
                print("Error saving GPX:", e)
        elif key == 'q':
            print("Quit requested.")
            plt.close(self.fig)

# --- CLI and run ---
def main():
    parser = argparse.ArgumentParser(description="Simple GPX editor using Matplotlib Lasso selection.")
    parser.add_argument("input", help="Input GPX filename")
    parser.add_argument("-o", "--output", help="Default output filename (optional). If not given you'll be prompted at save time.")
    args = parser.parse_args()

    infile: str = args.input
    if not os.path.isfile(infile):
        print("Input file not found:", infile)
        sys.exit(1)

    try:
        pts = load_gpx_flat(infile)
    except Exception as e:
        print("Failed to load GPX:", e)
        sys.exit(1)

    editor = GPXEditor(pts)

    if args.output:  # TODO(filip): rework
        # If user provided default output, monkeypatch input() to supply it when 's' pressed
        orig_input = __builtins__['input'] if 'input' in __builtins__ else input
        def patched_input(prompt=''):
            # restore original immediately
            __builtins__['input'] = orig_input
            print(prompt + args.output)
            return args.output
        __builtins__['input'] = patched_input

    plt.show()
    # After window closed, if output was provided and saving not triggered, ask to save once more
    if args.output:
        # If user didn't save during session, prompt in console
        resp = input(f"Do you want to save edited GPX to '{args.output}' now? [y/N]: ").strip().lower()
        if resp == 'y':
            try:
                save_gpx_from_mask(pts, editor.mask, args.output)
                print("Saved to", args.output)
            except Exception as e:
                print("Failed to save:", e)
        else:
            print("Not saved.")

if __name__ == "__main__":
    main()
