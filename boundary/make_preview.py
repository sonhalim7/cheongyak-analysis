"""최종 GeoJSON의 모양 확인용 미리보기 PNG 1장(지도 제품 아님). 시도별 색으로만 구분."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MP
from matplotlib.collections import PatchCollection
HERE = os.path.dirname(os.path.abspath(__file__))
fs = json.load(open(os.path.join(HERE, "sido_city_boundary.geojson"), encoding="utf-8"))["features"]
sidos = sorted({f["properties"]["sido"] for f in fs}); cm = plt.get_cmap("tab20")
fig, ax = plt.subplots(figsize=(8, 10), dpi=110)
for f in fs:
    g = f["geometry"]; polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    ps = [MP(p[0], closed=True) for p in polys]
    ax.add_collection(PatchCollection(ps, facecolor=cm(sidos.index(f["properties"]["sido"]) % 20), edgecolor="k", linewidth=0.25))
ax.set_xlim(124.5, 131.0); ax.set_ylim(33.0, 38.7); ax.set_aspect(1 / 0.8); ax.axis("off")
ax.set_title(f"preview only: {len(fs)} city-level shapes, color = sido (16)", fontsize=10)
fig.savefig(os.path.join(HERE, "preview_sido_city.png"), bbox_inches="tight"); print("ok")
