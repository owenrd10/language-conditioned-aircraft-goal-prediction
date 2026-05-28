"""
Recreate the N624AQ Session 6 flight path chart using matplotlib.

Reads:
  - n624aq_session6_combined.json (flight data: true path, GoalPredictor and
    TrajAirNet predictions, per-sample intent_label, FDE values)

Output:
  - flight_path_reference.png
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import matplotlib.image as mpimg


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
with open("n624aq_session6_combined.json") as f:
    data = json.load(f)

df = pd.DataFrame(data["samples"])


# ---------------------------------------------------------------------------
# 2. Rotate the coordinate frame so the runway sits along y = 0
# ---------------------------------------------------------------------------
sx, sy = df["true_x"].iloc[0],  df["true_y"].iloc[0]
ex, ey = df["true_x"].iloc[-1], df["true_y"].iloc[-1]
theta = -np.arctan2(sy - ey, sx - ex)
cos_t, sin_t = np.cos(theta), np.sin(theta)

"""
Recreate the N624AQ Session 6 flight path chart using matplotlib.

Reads:
  - n624aq_session6_combined.json
  - Butler Runway v2.png
  - topdownplaneview.png

Output:
  - flight_path_reference.png
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import matplotlib.image as mpimg
from matplotlib.transforms import Affine2D


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
with open("n624aq_session6_combined.json") as f:
    data = json.load(f)

df = pd.DataFrame(data["samples"])


# ---------------------------------------------------------------------------
# 2. Rotate the coordinate frame so the runway sits along y = 0
# ---------------------------------------------------------------------------
sx, sy = df["true_x"].iloc[0],  df["true_y"].iloc[0]
ex, ey = df["true_x"].iloc[-1], df["true_y"].iloc[-1]
theta = -np.arctan2(sy - ey, sx - ex)
cos_t, sin_t = np.cos(theta), np.sin(theta)


def rotate(x_m, y_m):
    x =  cos_t * (x_m / 1000.0) - sin_t * (y_m / 1000.0)
    y = -(sin_t * (x_m / 1000.0) + cos_t * (y_m / 1000.0))
    return x, y


df["true_x_km"], df["true_y_km"] = rotate(df["true_x"],     df["true_y"])
df["gp_x_km"],   df["gp_y_km"]   = rotate(df["gp_pred_x"],  df["gp_pred_y"])
df["tan_x_km"],  df["tan_y_km"]  = rotate(df["tan_pred_x"], df["tan_pred_y"])


# ---------------------------------------------------------------------------
# 2.5 Choose where plotting starts and which intents are visible
# ---------------------------------------------------------------------------
START_FRACTION = 0.45
# 0.0 = start at beginning
# 0.5 = start halfway through dataset
# 0.75 = start three-fourths through dataset

START_FRAME = None
# Optional: set to an exact frame number, like 450
# If START_FRAME is not None, it overrides START_FRACTION

VISIBLE_INTENTS = {3, 9}
# None = show all intents
# {3, 11} = show only intents 3 and 11
# {9} = show only intent 9

# GoalPredictor-only cleanup:
# removes GP prediction points before the first frame where intent_label == 9.
GP_STARTS_AT_FIRST_INTENT = 9
# Set to None if you do NOT want this filter.

if not 0.0 <= START_FRACTION <= 1.0:
    raise ValueError("START_FRACTION must be between 0.0 and 1.0")

if START_FRAME is not None:
    start_frame = START_FRAME
else:
    start_index = int((len(df) - 1) * START_FRACTION)
    start_frame = df["frame"].iloc[start_index]


# Full true trajectory path:
# affected by START_FRAME, but NOT affected by VISIBLE_INTENTS
path_df = df[df["frame"] >= start_frame].copy()

if path_df.empty:
    raise ValueError(
        f"No path data found at or after frame {start_frame}. "
        "Check START_FRAME or START_FRACTION."
    )


# Prediction points and callouts:
# affected by both START_FRAME and VISIBLE_INTENTS
plot_df = path_df.copy()

if VISIBLE_INTENTS is not None:
    plot_df = plot_df[plot_df["intent_label"].isin(VISIBLE_INTENTS)].copy()

if plot_df.empty:
    raise ValueError(
        f"No prediction/callout data found after applying filters. "
        f"start_frame={start_frame}, VISIBLE_INTENTS={VISIBLE_INTENTS}"
    )


# GoalPredictor points:
# same as plot_df, except remove GP points before the first intent 9 frame.
gp_plot_df = plot_df.copy()
gp_start_frame = None

if GP_STARTS_AT_FIRST_INTENT is not None:
    gp_start_matches = path_df.loc[
        path_df["intent_label"] == GP_STARTS_AT_FIRST_INTENT,
        "frame"
    ]

    if not gp_start_matches.empty:
        gp_start_frame = gp_start_matches.iloc[0]
        gp_plot_df = gp_plot_df[gp_plot_df["frame"] >= gp_start_frame].copy()


# ---------------------------------------------------------------------------
# 3. Find radio call positions
# ---------------------------------------------------------------------------
short_text = [
    'Turning downwind\nrunway 8 Butler',
    'Turning base\nrunway 8',
    'Short final 8\ntouch & go,\nleft closed traffic',
    'Crosswind\nrunway 8',
    'Butler County Traffic\nWarrior 624AQ downwind\nrunway 8 Butler',
    'Turning base\nrunway 8',
    'Butler Traffic Warrior\n624AQ turning final\nrunway 8 full stop\nButler',
]

df["prev_intent"] = df["intent_label"].shift(1)
all_transitions = df[df["intent_label"] != df["prev_intent"]]
all_transitions = all_transitions[all_transitions["prev_intent"].notna()].reset_index(drop=True)

all_transitions["call_number"] = np.arange(1, len(all_transitions) + 1)


def get_call_text(call_number):
    idx = call_number - 1
    if idx < len(short_text):
        return short_text[idx]
    return "Radio call"


all_transitions["call_text"] = all_transitions["call_number"].apply(get_call_text)

# Only keep radio calls that occur in the plotted section
transitions = all_transitions[all_transitions["frame"] >= start_frame].copy()

# Radio callouts ARE affected by VISIBLE_INTENTS
if VISIBLE_INTENTS is not None:
    transitions = transitions[
        transitions["intent_label"].isin(VISIBLE_INTENTS)
    ].copy()

call_pts = list(zip(transitions["true_x_km"], transitions["true_y_km"]))
call_intents = transitions["intent_label"].astype(int).tolist()
call_numbers = transitions["call_number"].astype(int).tolist()
call_texts = transitions["call_text"].tolist()
call_frames = transitions["frame"].tolist()


# ---------------------------------------------------------------------------
# 4. FDE summary numbers for the title
# ---------------------------------------------------------------------------
gp_fde_mean = gp_plot_df["gp_fde_m"].mean() if not gp_plot_df.empty else np.nan
tan_fde_mean = plot_df["tan_fde_m"].mean()
gap_ratio = tan_fde_mean / gp_fde_mean if gp_fde_mean and not np.isnan(gp_fde_mean) else np.nan


# ---------------------------------------------------------------------------
# 5. Build the figure
# ---------------------------------------------------------------------------
intent_colors = {3: "#e6194b", 9: "#4363d8", 11: "#3cb44b"}

intent_names = {
    3: "Final/Stop",
    9: "Downwind",
    11: "Base/Crosswind",
}


def tint(color, amount=0.85):
    """Blend `color` toward white by `amount`."""
    r, g, b = mcolors.to_rgb(color)
    return (
        r + (1 - r) * amount,
        g + (1 - g) * amount,
        b + (1 - b) * amount,
    )


def make_near_white_transparent(img, threshold=0.96):
    """
    Makes near-white background transparent.
    Useful for black-and-white plane PNGs with white backgrounds.
    """
    img = np.asarray(img).copy()

    if img.dtype.kind in "ui":
        img = img.astype(float) / 255.0

    if img.shape[-1] == 3:
        alpha = np.ones(img.shape[:2])
        img = np.dstack([img, alpha])

    rgb = img[:, :, :3]
    near_white = np.all(rgb > threshold, axis=2)
    img[:, :, 3] = np.where(near_white, 0.0, img[:, :, 3])

    return img


def get_heading_angle_at_frame(data, frame, lookaround=3):
    """
    Returns heading angle in degrees using nearby true-path points.
    Angle convention:
      0 deg = +x direction
      90 deg = +y direction
    """
    if len(data) < 2:
        return 90.0

    frames = data["frame"].to_numpy()
    nearest_pos = int(np.argmin(np.abs(frames - frame)))

    prev_pos = max(nearest_pos - lookaround, 0)
    next_pos = min(nearest_pos + lookaround, len(data) - 1)

    if prev_pos == next_pos:
        return 90.0

    dx = data["true_x_km"].iloc[next_pos] - data["true_x_km"].iloc[prev_pos]
    dy = data["true_y_km"].iloc[next_pos] - data["true_y_km"].iloc[prev_pos]

    if dx == 0 and dy == 0:
        return 90.0

    return np.degrees(np.arctan2(dy, dx))


def draw_rotated_image(ax, img, x, y, width, height, angle_deg, zorder=8, alpha=1.0):
    """
    Draws an image centered at (x, y), rotated in data coordinates.
    """
    transform = Affine2D().rotate_deg_around(x, y, angle_deg) + ax.transData

    ax.imshow(
        img,
        extent=[
            x - width / 2,
            x + width / 2,
            y - height / 2,
            y + height / 2,
            ],
        transform=transform,
        aspect="auto",
        zorder=zorder,
        alpha=alpha,
        interpolation="bilinear",
    )


def add_direction_triangles(ax, data, x_col, y_col, color):
    """
    Adds triangle markers along the true path to show travel direction.
    """
    if len(data) < 3:
        return

    triangle_count = 15
    marker_size = 15

    # Unrotated triangle marker points upward, so treat that as 90 degrees.
    triangle_nose_points_deg = 90

    indices = np.linspace(1, len(data) - 2, triangle_count, dtype=int)
    indices = np.unique(indices)

    for idx in indices:
        prev_idx = max(idx - 3, 0)
        next_idx = min(idx + 3, len(data) - 1)

        dx = data[x_col].iloc[next_idx] - data[x_col].iloc[prev_idx]
        dy = data[y_col].iloc[next_idx] - data[y_col].iloc[prev_idx]

        if dx == 0 and dy == 0:
            continue

        heading_deg = np.degrees(np.arctan2(dy, dx))
        marker_rotation = heading_deg - triangle_nose_points_deg

        ax.plot(
            [data[x_col].iloc[idx]],
            [data[y_col].iloc[idx]],
            linestyle="None",
            marker=(3, 0, marker_rotation),
            markersize=marker_size,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=1,
            zorder=0,
        )


fig, ax = plt.subplots(figsize=(10.5, 7.5), dpi=150)
fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.09)


# ---------------------------------------------------------------------------
# Runway image overlay
# ---------------------------------------------------------------------------
runway_img = mpimg.imread("Butler Runway v2.png")

runway_center_x = 0.95
runway_center_y = 0.0
runway_width_km = 2.0
runway_height_km = 0.3

ax.imshow(
    runway_img,
    extent=[
        runway_center_x - runway_width_km / 2,
        runway_center_x + runway_width_km / 2,
        runway_center_y - runway_height_km / 2,
        runway_center_y + runway_height_km / 2,
        ],
    aspect="auto",
    zorder=1,
    alpha=0.8,
)


# ---------------------------------------------------------------------------
# Plane image for radio call markers
# ---------------------------------------------------------------------------
PLANE_IMAGE_FILE = ("topdownplaneview.png")

plane_img = mpimg.imread(PLANE_IMAGE_FILE)
#plane_img = make_near_white_transparent(plane_img, threshold=1)

plane_width_km = 0.75
plane_height_km = 0.75

# Your plane image is nose-up by default, meaning it points toward +y.
plane_image_nose_points_deg = 90

# Fine-tune this if the icon appears slightly off.
plane_rotation_offset_deg = 0


# ---------------------------------------------------------------------------
# TrajAirNet prediction cloud
# Affected by VISIBLE_INTENTS
# ---------------------------------------------------------------------------
for intent, edge_color in intent_colors.items():
    mask = plot_df["intent_label"] == intent

    ax.scatter(
        plot_df.loc[mask, "tan_x_km"],
        plot_df.loc[mask, "tan_y_km"],
        s=45,
        facecolors=edge_color,
        edgecolors=edge_color,
        linewidths=0.8,
        zorder=2,
        marker="o",
        alpha=0.3
    )


# ---------------------------------------------------------------------------
# GoalPredictor prediction cloud
# Affected by VISIBLE_INTENTS and GP_STARTS_AT_FIRST_INTENT
# ---------------------------------------------------------------------------
for intent, color in intent_colors.items():
    mask = gp_plot_df["intent_label"] == intent

    ax.scatter(
        gp_plot_df.loc[mask, "gp_x_km"],
        gp_plot_df.loc[mask, "gp_y_km"],
        marker="d",
        s=90,
        c=color,
        alpha=0.3,
        edgecolors="black",
        zorder=3,
    )


# ---------------------------------------------------------------------------
# True path
# NOT affected by VISIBLE_INTENTS
# ---------------------------------------------------------------------------
ax.plot(
    path_df["true_x_km"],
    path_df["true_y_km"],
    color="#000000",
    linewidth=6,
    zorder=0,
    alpha=.8
)

add_direction_triangles(
    ax,
    path_df,
    "true_x_km",
    "true_y_km",
    color="#000000",
)


# ---------------------------------------------------------------------------
# Path start and path end
# NOT affected by VISIBLE_INTENTS
# ---------------------------------------------------------------------------
ax.scatter(
    [path_df["true_x_km"].iloc[0]],
    [path_df["true_y_km"].iloc[0]],
    s=160,
    c="#33d633",
    edgecolors="black",
    linewidths=1.2,
    zorder=6,
)

ax.scatter(
    [path_df["true_x_km"].iloc[-1]],
    [path_df["true_y_km"].iloc[-1]],
    s=140,
    c="yellow",
    marker="s",
    edgecolors="black",
    linewidths=1.0,
    zorder=6,
)

ax.text(
    path_df["true_x_km"].iloc[-1] + 0.15,
    path_df["true_y_km"].iloc[-1],
    "",
    ha="left",
    va="center",
    fontsize=8,
    color="black",
    zorder=7,
    )


# ---------------------------------------------------------------------------
# Radio call markers as rotated plane images
# Affected by VISIBLE_INTENTS
# ---------------------------------------------------------------------------
for call_number, (x, y), frame in zip(call_numbers, call_pts, call_frames):
    heading_deg = get_heading_angle_at_frame(path_df, frame, lookaround=3)

    image_rotation_deg = (
            heading_deg
            - plane_image_nose_points_deg
            + plane_rotation_offset_deg
    )

    draw_rotated_image(
        ax,
        plane_img,
        x,
        y,
        width=plane_width_km,
        height=plane_height_km,
        angle_deg=image_rotation_deg,
        zorder=8,
        alpha=1.0,
    )


# ---------------------------------------------------------------------------
# Callout offsets by original radio call number
# ---------------------------------------------------------------------------
offsets_by_call_number = {
    1: (-1.1, -2.2),
    2: ( 0.4,  2.1),
    3: (-0.2, -2.2),
    4: (-2.6, -1.7),
    5: (-2.4,  2.8),
    6: (-1.2,  2.1),
    7: (-0.7, 3.0),
}


for call_number, (x, y), txt, intent in zip(
        call_numbers,
        call_pts,
        call_texts,
        call_intents,
):
    dx, dy = offsets_by_call_number.get(call_number, (0.8, 1.5))

    color = intent_colors.get(intent, "black")
    label = f'"{txt}"'

    ax.annotate(
        label,
        xy=(x, y),
        xycoords="data",
        xytext=(x + dx, y + dy),
        textcoords="data",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.6",
            fc=tint(color, 0.85),
            ec=color,
            lw=1.8,
        ),
        arrowprops=dict(
            arrowstyle="-",
            color=color,
            lw=1.4,
            shrinkA=2,
            shrinkB=4,
        ),
        zorder=9,
    )


# ---------------------------------------------------------------------------
# Legend inside the axes, upper-right corner
# ---------------------------------------------------------------------------
if VISIBLE_INTENTS is None:
    visible_intents_for_legend = sorted(intent_colors.keys())
else:
    visible_intents_for_legend = [
        intent for intent in sorted(VISIBLE_INTENTS)
        if intent in intent_colors
    ]

legend_elements = [
    plt.Line2D([0], [0], color="#000000",linewidth=4, label="True path"),
]
'''
for intent in visible_intents_for_legend:
    legend_elements.append(
        mpatches.Patch(
            color=intent_colors[intent],
            label=f"GP intent {intent} ({intent_names.get(intent, 'Unknown')})",

        )
    )
'''

legend_elements.extend([

    plt.Line2D(
        [0], [0],
        marker="<",
        color="w",
        markerfacecolor="#000000",
        markeredgecolor="white",
        markersize=10,
        label="Path direction",
    ),

    plt.Line2D(
        [0], [0],
        marker="d",
        color="w",
        markerfacecolor="#4a62d1",
        markeredgecolor="black",
        markersize=9,
        label="Goal Predictor\n(downwind)",
    ),
    plt.Line2D(
        [0], [0],
        marker="d",
        color="w",
        markerfacecolor="#d3354f",
        markeredgecolor="black",
        markersize=9,
        label="Goal Predictor\n(upwind)",
    ),
    plt.Line2D(
        [0], [0],
        marker="o",
        color="w",
        markerfacecolor="#4a62d1",
        markeredgecolor="none",
        markersize=9,
        label="TrajAirNet\n(downwind)",
    ),
    plt.Line2D(
        [0], [0],
        marker="o",
        color="w",
        markerfacecolor="#d3354f",
        markeredgecolor="none",
        markersize=9,
        label="TrajAirNet\n(upwind)",
    ),



    plt.Line2D(
        [0], [0],
        marker="o",
        color="w",
        markerfacecolor="#33d633",
        markeredgecolor="black",
        markersize=10,
        label="Path start",
    ),

    plt.Line2D(
        [0], [0],
        marker="s",
        color="w",
        markerfacecolor="yellow",
        markeredgecolor="black",
        markersize=9,
        label="Path end",
    ),
])

ax.legend(
    handles=legend_elements,
    loc="upper right",
    bbox_to_anchor=(1.005, 0.98),
    frameon=True,
    framealpha=0.95,
    edgecolor="black",
    fontsize=9,
    borderpad=0.7,
    labelspacing=0.5,
)


# ---------------------------------------------------------------------------
# Axes setup
# ---------------------------------------------------------------------------
ax.set_xlim(-4, 6.0)
ax.set_ylim(-1.0, 5.0)

ax.set_xlabel("East (km)", fontsize=11)
ax.set_ylabel("North (km)", fontsize=11)

ax.grid(True, alpha=0.35, linestyle="-", linewidth=0.5)
ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------------
title_main = (
    "Predictions from GoalPredictor and TrajAirNet vs true path of N624AQ"
)

intent_filter_text = (
    "all intents" if VISIBLE_INTENTS is None
    else "intents " + ", ".join(str(i) for i in sorted(VISIBLE_INTENTS))
)

gp_start_text = (
    "no GP start filter" if gp_start_frame is None
    else f"GP shown from frame {gp_start_frame}"
)

#title_sub = ()

fig.suptitle(
    title_main,
    #title_main + "\n" + title_sub,
    fontsize=17,
    fontweight="bold",
    y=0.97,
    )


plt.savefig(
    "flight_path_reference.png",
    dpi=150,
    bbox_inches="tight",
    facecolor="white",
)

plt.show()