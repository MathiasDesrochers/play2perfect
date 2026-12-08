"""Lane TO, TO2: the training curves (TensorBoard, per epoch, against env-steps) of the four pilot runs side by side."""
import json
import sys
import statistics
from pathlib import Path

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
ARMS = ["base", "effort", "contact", "both"]
T = {
    "lift": "episode_cumulative/lift_bonus_rew",
    "kp": "episode_cumulative/keypoint_rew",
    "fall": "episode_final/done_fall",
    "goals": "episode_final/successes",
    "fps": "performance/step_inference_rl_update_fps",
}
data = {a: json.loads((D / f"tb_{a}.json").read_text()) for a in ARMS}


def window(series, center, half=5e6):
    v = [y for x, y in series if abs(x - center) <= half]
    return statistics.fmean(v) if v else float("nan")


def first_cross(series, level, smooth=50):
    xs = [x for x, _ in series]
    ys = [y for _, y in series]
    for i in range(smooth, len(ys)):
        if statistics.fmean(ys[i - smooth:i]) >= level:
            return xs[i] / 1e6
    return None


marks = [50e6, 100e6, 150e6, 200e6, 250e6, 300e6, 350e6, 400e6, 450e6]
for k in ("lift", "kp", "fall", "goals"):
    print(f"== {k} (mean over +-5 M env-steps)")
    print(f"{'M env-steps':>12}" + "".join(f"{a:>10}" for a in ARMS))
    for m in marks:
        print(f"{m / 1e6:>12.0f}" + "".join(f"{window(data[a][T[k]], m):>10.3f}" for a in ARMS))
print("== lift bonus per episode first >= level (50-epoch moving mean), M env-steps")
for lvl in (50, 100, 200, 250):
    print(f"{lvl:>5}" + "".join(f"{str(first_cross(data[a][T['lift']], lvl)):>10}" for a in ARMS))
print("== max env-steps (M), median fps total, last 200-epoch means")
for a in ARMS:
    s = data[a][T["fps"]]
    last = lambda k: statistics.fmean(y for _, y in data[a][T[k]][-200:])  # noqa: E731
    print(f"{a:>8} max {s[-1][0] / 1e6:.1f} fps_median {statistics.median(y for _, y in s):.0f} "
          f"lift {last('lift'):.1f} kp {last('kp'):.2f} fall {last('fall'):.3f} goals {last('goals'):.4f}")
