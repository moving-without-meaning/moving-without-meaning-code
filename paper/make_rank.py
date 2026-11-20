"""Fig. "Benchmark ranking": SER of each generator, the ground-truth motion and the two floors, out of domain (GRW and
Seamless, amber) and in domain (BEAT2, indigo), with 95% intervals. Rows are sorted by out-of-domain SER.

Marks: * = significantly above the other-word floor (Bonferroni over the generator rows; marks listed as not robust over
inference seeds are dropped), dagger = significantly below the top generator (55-pair test).

    python paper/make_rank.py                                   # paper figure -> paper/out/rank.pdf, rank.png, rank_cites.tex
    python paper/make_rank.py --leaderboard paper/out/leaderboard.json --name rank_mine   # with your generator added

rank_cites.tex holds one \\cite per generator row for a LaTeX overpic overlay, as in the paper.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common import AMBER, GREY, INDIGO, INK, RESULTS, XLIM, XTICKS, load, out_dir, sans_style

FS = 6.2
CITE_W_IN = 0.21                     # room right of each generator name for the LaTeX \cite overlay (inches)


def separated(pairs: dict | None, dom: str) -> set:
    if not pairs or dom not in pairs:
        return set()
    return {tuple(k.split("|")) for k, v in pairs[dom]["pairs"].items() if v["separated"]}


def marks(board: dict, pairs: dict | None) -> dict:
    """{(system, domain): '*', '†', '*†' or ''} for every generator."""
    S = board["systems"]
    gens = [k for k, s in S.items() if s["kind"] == "generator"]
    skip = {(x["system"], x["domain"]) for x in board.get("floor_marks_not_robust", [])}
    out = {}
    for dom in ("ood", "beat2"):
        top = max(gens, key=lambda g: S[g][dom]["ser"][0])
        sep = separated(pairs, dom)
        for g in gens:
            star = S[g]["minus_floor"]["other_word"][dom]["ci_bonf"][0] > 0 and (g, dom) not in skip
            dag = g != top and tuple(sorted((g, top))) in sep
            out[(g, dom)] = ("*" if star else "") + ("†" if dag else "")
    return out


def draw(board: dict, pairs: dict | None, stem: str):
    plt = sans_style()
    from matplotlib.transforms import blended_transform_factory
    S = board["systems"]
    gens = sorted((k for k, s in S.items() if s["kind"] == "generator"), key=lambda k: -S[k]["ood"]["ser"][0])
    rows = [("Ground-truth motion", "ground_truth", True), ("Generators", None, True)]
    rows += [(S[k]["name"], k, False) for k in gens]
    rows += [("Floors", None, True), ("no-gesture floor", "no_gesture", False), ("other-word floor", "other_word", False)]
    n = len(rows); y = np.arange(n)[::-1]
    mk = marks(board, pairs)
    DOM = [("ood", AMBER, "#fbe7d3", +0.15, "Out of domain (GRW, Seamless)"), ("beat2", INDIGO, "#e3e6fb", -0.15, "In domain (BEAT2)")]

    fig, ax = plt.subplots(figsize=(3.35, 3.8 * n / 16))
    ax.axvline(1500, color="#334155", lw=0.8, ls=(0, (4, 2)), zorder=1)
    for yi in y[1:]:
        ax.add_line(plt.Line2D([-0.63, 1], [yi + 0.5, yi + 0.5], transform=blended_transform_factory(ax.transAxes, ax.transData),
                               color="#e5e7eb", lw=0.5, zorder=0.5, clip_on=False))
    for dom, col, band, dy, lab in DOM:
        ng, ow = S["no_gesture"][dom]["ser"], S["other_word"][dom]["ser"]
        ax.axvspan(min(ow[0], ng[0]), max(ow[0], ng[0]), color=band, zorder=0.6, lw=0, alpha=0.75)
        for yi, (_, k, _) in zip(y, rows):
            if k is None:
                continue
            v = S[k][dom]["ser"]; yy = yi + dy
            m = mk.get((k, dom), "")
            ax.plot([v[1], v[2]], [yy, yy], color=col, lw=0.9, solid_capstyle="butt", zorder=2)
            ax.plot(v[0], yy, "o", ms=2.8, color=col, mec="white", mew=0.4, zorder=3)
            left = v[2] + 5 < 1500 < v[2] + 5 + 8 * len(f"{v[0]:.0f}{m}")     # a label crossing the 1500 line goes left
            ax.text(v[1] - 5 if left else v[2] + 5, yy, f"{v[0]:.0f}{m}", va="center", ha="right" if left else "left",
                    fontsize=5.4, color=col, zorder=4)
        ax.plot([], [], "-o", color=col, lw=0.9, ms=2.8, mec="white", mew=0.4, label=lab)
    ax.set_xlim(*XLIM); ax.set_ylim(-0.7, n - 0.3)
    ax.set_xticks(XTICKS)
    ax.tick_params(axis="x", labelsize=FS, length=2, pad=1.5)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_yticks(y); ax.set_yticklabels(["" if k in gens else lab for lab, k, _ in rows], fontsize=FS)
    for tl, (_, k, bold) in zip(ax.get_yticklabels(), rows):
        tl.set_fontweight("bold" if bold else "normal"); tl.set_color(INK if bold or k not in ("no_gesture", "other_word") else GREY)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.5)
    ax.set_xlabel("SER against references (95% CI)", fontsize=6.5, labelpad=2)
    fig.legend(loc="upper center", ncol=2, fontsize=6, frameon=False, handlelength=1.6, columnspacing=1.2,
               bbox_to_anchor=(0.5, 1.0), borderaxespad=0.2)
    fig.subplots_adjust(left=0.45, right=0.985, top=1 - 0.05 * 16 / n, bottom=0.085 * 16 / n)
    # generator names drawn by hand, ending CITE_W_IN left of the tick-label edge, so LaTeX can put \cite{} after them
    fig.canvas.draw()
    W_IN, H_IN = fig.get_size_inches()
    x_end = ax.get_position().x0 - (2 / 72) / W_IN - CITE_W_IN / W_IN
    cites = []
    for yi, (lab, k, _) in zip(y, rows):
        if k not in gens:
            continue
        yf = ax.transData.transform((XLIM[0], yi))[1] / (fig.dpi * H_IN)
        ax.text(x_end, yf, lab, transform=fig.transFigure, ha="right", va="center", fontsize=FS, color=INK)
        if S[k].get("cite"):
            cites.append((100 * (x_end + 3 / 72 / W_IN) * W_IN / H_IN, 100 * yf, S[k]["cite"]))
    out = out_dir()
    lines = [f"% generated by make_rank.py: \\cite marks for the generator rows of {stem}.pdf (overpic, percent coordinates)"]
    lines += [f"\\put({x:.2f},{yy:.2f}){{\\makebox(0,0)[l]{{\\scriptsize\\cite{{{key}}}}}}}" for x, yy, key in cites]
    (out / f"{stem}_cites.tex").write_text("\n".join(lines) + "\n")
    fig.savefig(out / f"{stem}.pdf", transparent=True); fig.savefig(out / f"{stem}.png", dpi=300, facecolor="white")
    plt.close(fig)
    return gens, mk, out / f"{stem}.pdf"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leaderboard", default=str(RESULTS / "leaderboard.json"))
    ap.add_argument("--pairs", default=str(RESULTS / "pair_tests.json"), help="pair tests; use '' to skip the dagger marks")
    ap.add_argument("--name", default="rank")
    a = ap.parse_args(argv)
    board = load(Path(a.leaderboard).name, Path(a.leaderboard).parent)
    pairs = load(Path(a.pairs).name, Path(a.pairs).parent) if a.pairs else None
    gens, mk, path = draw(board, pairs, a.name)
    S = board["systems"]
    print(f"{'row':28s} {'out of domain SER':>24s} {'BEAT2 SER':>24s}")
    for k in ["ground_truth", *gens, "no_gesture", "other_word"]:
        c = [f"{S[k][d]['ser'][0]:.0f}{mk.get((k, d), '')} [{S[k][d]['ser'][1]:.0f}, {S[k][d]['ser'][2]:.0f}]" for d in ("ood", "beat2")]
        print(f"{S[k]['name']:28s} {c[0]:>24s} {c[1]:>24s}")
    print("wrote", path)


if __name__ == "__main__":
    main()
