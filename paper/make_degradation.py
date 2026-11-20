"""Fig. "SER after controlled edits" on the 606 GRW samples: the ground-truth motion scaled toward the mean pose, shifted in
time, or mixed with a gesture for another word; generators as generated and with a held-out person's gesture for the
word blended in. Writes paper/out/degradation.pdf (+ .png) and prints the plotted values and the numbers the text quotes.

    python paper/make_degradation.py
"""
from __future__ import annotations

import numpy as np

from common import XLIM, XTICKS, load, out_dir, sans_style

TEAL, BLUE, PURPLE, ORANGE, GREEN, GREY = "#0f766e", "#2b6fd6", "#6d4bc3", "#e0662a", "#15803d", "#64748b"


def groups(r):
    m = r["generators_mean_of_10"]
    return [("Ground-truth motion", TEAL, [("", r["ground_truth"])]),
            ("Smaller movement", BLUE, [(f"scale {k}", r["scale"][k]) for k in ("0.75", "0.5", "0.25")]),
            ("Time shift, later", PURPLE, [(f"{k} s", r["shift"][f"+{k}"]) for k in ("0.5", "1", "2")]),
            ("Time shift, earlier", PURPLE, [(f"{k} s", r["shift"][f"-{k}"]) for k in ("0.5", "1", "2")]),
            ("Mixed with other word", ORANGE, [(f"{int(100 * float(k))}%", r["mix"][k]) for k in ("0.25", "0.5", "0.75")]),
            ("Generators (mean of 10)", GREEN, [("as generated", m["as_generated"]), ("50% blended gesture for word", m["word_gesture_0.5"]),
                                               ("100% blended gesture for word", m["word_gesture_1.0"])]),
            ("Floors", GREY, [("no-gesture floor", r["floors"]["no_gesture"]), ("other-word floor", r["floors"]["other_word"])])]


def draw(r):
    rows = []
    for title, col, items in groups(r):
        if items[0][0] == "":
            rows.append((title, items[0][1], col, True)); continue
        rows.append((title, None, col, True))
        rows += [(lab, v, col, False) for lab, v in items]
    ng, ow = r["floors"]["no_gesture"], r["floors"]["other_word"]
    plt = sans_style()
    fig, ax = plt.subplots(figsize=(3.35, 3.1))
    y, cur = [], 0.0                          # a header sits 0.8 row above its first item; items 0.85 apart; 0.95 before a header
    for k, (lab, v, col, bold) in enumerate(rows):
        if k:
            cur -= 0.8 if rows[k - 1][1] is None else (0.95 if bold else 0.85)
        y.append(cur)
    y = np.array(y) - y[-1]; n = y[0] + 1
    ax.axvspan(min(ow[0], ng[0]), max(ow[0], ng[0]), color="#e5e7eb", zorder=0, lw=0)
    ax.axvline(1500, color="#334155", lw=0.8, ls=(0, (4, 2)), zorder=1)
    for yi, (lab, v, col, bold) in zip(y, rows):
        if v is None:
            continue
        ax.plot([v[1], v[2]], [yi, yi], color=col, lw=1.6, solid_capstyle="butt", zorder=2)
        ax.plot(v[0], yi, "o", ms=3.6, color=col, mec="white", mew=0.5, zorder=3)
        ax.text(v[2] + 6, yi, f"{v[0]:.0f}", va="center", ha="left", fontsize=6, color="#374151",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4), zorder=4)
    ax.set_yticks(y); ax.set_yticklabels([x[0] for x in rows], fontsize=6.2)
    for t, (lab, v, col, bold) in zip(ax.get_yticklabels(), rows):
        t.set_fontweight("bold" if bold else "normal"); t.set_color("#111827" if bold else col)
    for k, (lab, v, col, bold) in enumerate(rows):
        if bold and k:
            ax.axhline(0.5 * (y[k] + y[k - 1]), color="#e5e7eb", lw=0.6, zorder=0)
    ax.set_xlim(*XLIM); ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks(XTICKS); ax.tick_params(axis="x", labelsize=6.2, length=2, pad=1.5)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.text(1495, n - 0.45, "typical gesture (1500)", ha="right", va="bottom", fontsize=5.8, color="#334155")
    ax.text(0.5 * (ow[0] + ng[0]), n - 0.45, "floors", ha="center", va="bottom", fontsize=5.8, color=GREY)
    ax.set_xlabel("SER against references (95% CI)", fontsize=6.5, labelpad=1.5)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.5)
    fig.subplots_adjust(left=0.44, right=0.97, top=0.97, bottom=0.08)
    out = out_dir()
    fig.savefig(out / "degradation.pdf", transparent=True); fig.savefig(out / "degradation.png", dpi=300, transparent=True)
    plt.close(fig)
    return rows, out / "degradation.pdf"


def main():
    r = load("degradation.json")
    rows, path = draw(r)
    for lab, v, _, bold in rows:
        print(f"{lab:32s}" + ("" if v is None else f" {v[0]:.0f} [{v[1]:.0f}, {v[2]:.0f}]"))
    print("wrote", path)

    print("\n== text")
    m = r["generators_mean_of_10"]
    print(f"blending a gesture for the word (mean of 10 generators): {m['as_generated'][0]:.0f} -> "
          f"{m['word_gesture_0.5'][0]:.0f} (50%) -> {m['word_gesture_1.0'][0]:.0f} (100%)")
    print(f"blending a gesture for an unrelated word: {m['as_generated'][0]:.0f} -> "
          f"{m['other_word_gesture_0.5'][0]:.0f} (50%) -> {m['other_word_gesture_1.0'][0]:.0f} (100%)")
    G = r["generators"]
    for f in ("0.5", "1"):
        up = [g for g, x in G.items() if x[f"word_gesture_{f}"][0] > x["as_generated"][0]]
        down = [g for g, x in G.items() if x[f"other_word_gesture_{f}"][0] < x["as_generated"][0]]
        miss = {g: round(G[g][f"other_word_gesture_{f}"][0] - G[g]["as_generated"][0]) for g in G if g not in down}
        print(f"blend {float(f):.0%}: word gesture raises the SER for {len(up)} of {len(G)} generators, unrelated gesture "
              f"lowers it for {len(down)} of {len(G)}" + (f" (exceptions, SER change: {miss})" if miss else ""))
    mono = all(a[0] > b[0] for a, b in zip(*[[r["scale"][k] for k in ("1", "0.75", "0.5", "0.25")][i:] for i in (0, 1)]))
    print(f"scaling lowers the SER step by step: {mono}")


if __name__ == "__main__":
    main()
