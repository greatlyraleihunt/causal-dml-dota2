# viz_all.py - ВСЕ графики по результатам run_dml.py в одном скрипте.
#   python viz_all.py                       (папка result_draft, все графики + 3D)
#   python viz_all.py --dir ...\result_slot --top 30 --no-3d
# Результат: <dir>/plots/*.png и 3d_dota.html
#
#  00_dashboard        сводка одной картинкой: ключевые числа + 4 мини-графика
#  01_forest_win       ATE с CI, ромб = наивная разница, цвет = E-value
#  02_naive_vs_ate     что изменила поправка (диагональ = ничего)
#  03_robustness_map   ATE против E-value (устойчивость к скрытым конфаундерам)
#  04_sides            повторяемость Radiant/Dire
#  05_win_vs_duration  победа против длительности
#  06-08_imp_*         IMP героя / союзников
#  09_distribution     гистограмма + QQ + Шапиро: наивный винрейт против ATE
#  10_candles_stages   «гантели» наивный -> ATE: все матчи / короткие / средние / длинные
#  11_position_boxes   по позициям: наивный минус ATE для каждой стадии
#  12_position_map     «цветок ролей»: облака позиций, наивный против ATE по стадиям
#  13_position_bars    средний ATE и средняя поправка по позициям
#  3d_dota.html        два интерактивных 3D графика (нужен интернет для plotly.js)
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from scipy import stats

from config import ROOT
BG, FG, GRID, MUTED = "#fbfaf7", "#26262b", "#e4e1d8", "#8c887c"
GOOD, BAD, BLUE, GOLD = "#2a9d8f", "#d1495b", "#3d5a80", "#e9a23b"
POS_COL = {1: "#3d5a80", 2: "#e9a23b", 3: "#2a9d8f", 4: "#d1495b", 5: "#8d6ab8"}
STAGES = [("short", "Короткие (<30 мин)"), ("mid", "Средние (30-45)"), ("long", "Длинные (>45)")]
PCT = mtick.PercentFormatter(xmax=1.0, decimals=1)

DATA_DIR = ROOT / "data"


plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 150, "axes.facecolor": BG, "figure.facecolor": BG,
    "axes.edgecolor": GRID, "axes.labelcolor": FG, "text.color": FG, "xtick.color": FG,
    "ytick.color": FG, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 12,
})


# ---------------- данные ----------------
def e_value(rr):
    rr = max(rr, 1.0 / rr)
    return rr + np.sqrt(rr * (rr - 1))


def e_ci(ate, lo, hi, p0=0.5):
    if not (0 < p0 + ate < 1):
        return np.nan, np.nan
    ev = e_value((p0 + ate) / p0)
    if lo <= 0 <= hi:
        return ev, 1.0
    return ev, e_value((p0 + (lo if ate > 0 else hi)) / p0)


def naive_table(wide_path):
    """Наивные винрейты героя на позиции: общий и по стадиям длительности."""
    df = pd.read_csv(wide_path)
    dur = df["duration"] / (60 if df["duration"].median() > 300 else 1)
    parts = []
    for side in ("radiant", "dire"):
        win = df["radiant_win"] if side == "radiant" else 1 - df["radiant_win"]
        for i in range(1, 6):
            parts.append(pd.DataFrame({"hero_id": df[f"{side}_hero_{i}"], "position": df[f"{side}_pos_{i}"],
                                       "win": win, "dur": dur}))
    d = pd.concat(parts, ignore_index=True)
    d = d[(d["position"] >= 1) & (d["position"] <= 5) & (d["hero_id"] > 0)]
    d["stage"] = np.select([d["dur"] < 30, d["dur"] <= 45], ["short", "mid"], "long")
    g = d.groupby(["hero_id", "position"])["win"].agg(["sum", "count"]).reset_index()
    tot = d.groupby("position")["win"].agg(tot_sum="sum", tot_n="count").reset_index()
    g = g.merge(tot, on="position")
    g["winrate"] = g["sum"] / g["count"]
    g["naive_diff"] = g["winrate"] - (g["tot_sum"] - g["sum"]) / (g["tot_n"] - g["count"])
    g["naive_win"] = g["winrate"] - 0.5
    for s, _ in STAGES:
        x = d[d["stage"] == s].groupby(["hero_id", "position"])["win"].mean().rename(f"naive_{s}") - 0.5
        g = g.merge(x.reset_index(), on=["hero_id", "position"], how="left")
    return g[["hero_id", "position", "winrate", "naive_diff", "naive_win"] + [f"naive_{s}" for s, _ in STAGES]]


def load(dirp, wide, min_treated):
    frames = {s: pd.read_csv(dirp / f"results_dml_{s}.csv")
              for s in ("pooled", "radiant", "dire") if (dirp / f"results_dml_{s}.csv").exists()}
    if not frames:
        raise SystemExit(f"Нет results_dml_*.csv в {dirp}")
    d = frames.get("pooled", next(iter(frames.values()))).copy()
    d = d[d["n_treated"] >= min_treated].dropna(subset=["ate_win", "se_win"])
    d["label"] = d["hero_name"] + " p" + d["position"].astype(int).astype(str)
    ev = [e_ci(r.ate_win, r.ci_lo_win, r.ci_hi_win) for r in d.itertuples()]
    d["e_value"], d["e_value_ci"] = [e[0] for e in ev], [e[1] for e in ev]
    d = d.merge(naive_table(wide), on=["hero_id", "position"], how="left")
    return d.reset_index(drop=True), frames


# ---------------- утилиты ----------------
def annotate(ax, d, x, y, key=None, max_labels=60):
    """Подписи точек без наложений."""
    key = key if key is not None else (d[x].abs() + d[y].abs())
    idx = key.sort_values(ascending=False).index[:max_labels]
    ax.figure.canvas.draw()
    tr, placed = ax.transData.transform, []
    cands = [(6, 5, "left"), (6, -11, "left"), (-6, 5, "right"), (-6, -11, "right"),
             (0, 13, "center"), (0, -17, "center"), (12, 14, "left"), (-12, -18, "right")]
    for i in idx:
        r = d.loc[i]
        px, py = tr((r[x], r[y]))
        w, h = 5.2 * len(r["label"]), 10
        best = None
        for ox, oy, ha in cands:
            x0 = px + ox - (w if ha == "right" else (w / 2 if ha == "center" else 0))
            box = (x0, py + oy, x0 + w, py + oy + h)
            if not any(box[0] < p[2] and box[2] > p[0] and box[1] < p[3] and box[3] > p[1] for p in placed):
                best = (ox, oy, ha, box)
                break
        if best is None:
            best = (*cands[0], (px, py, px + w, py + h))
        placed.append(best[3])
        ax.annotate(r["label"], (r[x], r[y]), xytext=best[:2], textcoords="offset points",
                    fontsize=6.5, color=FG, ha=best[2], va="bottom")


def save(fig, path, name):
    fig.savefig(path / name, bbox_inches="tight")
    plt.close(fig)
    print("  ", name)


def sizes(d, k=220):
    return 20 + d["n_treated"] / d["n_treated"].max() * k


def zero_lines(ax):
    ax.axhline(0, color=FG, lw=0.8)
    ax.axvline(0, color=FG, lw=0.8)


def diag(ax, lim):
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=1, ls="--")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)


# ---------------- графики ----------------
def p_dashboard(d, frames, out):
    dn = d.dropna(subset=["naive_diff"])
    corr = np.corrcoef(dn["naive_diff"], dn["ate_win"])[0, 1] if len(dn) > 2 else np.nan
    sig = int((d["e_value_ci"] > 1.0001).sum())
    side = np.nan
    if "radiant" in frames and "dire" in frames:
        m = frames["radiant"].merge(frames["dire"], on=["hero_id", "position"], suffixes=("_r", "_d")).dropna(
            subset=["ate_win_r", "ate_win_d"])
        side = np.corrcoef(m["ate_win_r"], m["ate_win_d"])[0, 1] if len(m) > 2 else np.nan
    fig = plt.figure(figsize=(15, 9))
    fig.suptitle("Dota 2: причинный эффект героев на победу (DML) - сводка", fontsize=17, fontweight="bold", y=0.99)
    gs = fig.add_gridspec(3, 4, height_ratios=[0.55, 1.6, 1.6], hspace=0.5, wspace=0.35)
    tiles = [("героев × позиций", f"{len(d)}"), ("значимых (CI без 0)", f"{sig} ({sig / len(d):.0%})"),
             ("корр. наивный ↔ ATE", f"{corr:.2f}"), ("корр. Radiant ↔ Dire", f"{side:.2f}")]
    for k, (t, v) in enumerate(tiles):
        ax = fig.add_subplot(gs[0, k])
        ax.axis("off")
        ax.text(0.5, 0.58, v, ha="center", fontsize=24, fontweight="bold", color=BLUE)
        ax.text(0.5, 0.12, t, ha="center", fontsize=10, color=MUTED)
    a = fig.add_subplot(gs[1:, :2])
    top = d.reindex(d["ate_win"].abs().sort_values(ascending=False).index[:18]).sort_values("ate_win")
    a.barh(top["label"], top["ate_win"], color=np.where(top["ate_win"] > 0, GOOD, BAD))
    a.errorbar(top["ate_win"], top["label"], xerr=1.96 * top["se_win"], fmt="none", ecolor=FG, lw=0.8)
    a.axvline(0, color=FG, lw=1)
    a.xaxis.set_major_formatter(PCT)
    a.set_title("Топ-18 по силе эффекта (95% CI)")
    a.tick_params(axis="y", labelsize=8)
    b = fig.add_subplot(gs[1, 2:])
    if len(dn):
        lim = max(dn["naive_diff"].abs().max(), dn["ate_win"].abs().max()) * 1.1
        b.scatter(dn["naive_diff"], dn["ate_win"], s=sizes(dn, 90), c=BLUE, alpha=0.7, edgecolor=FG, lw=0.4)
        diag(b, lim)
        b.xaxis.set_major_formatter(PCT)
        b.yaxis.set_major_formatter(PCT)
    b.set_title("Наивный винрейт vs ATE")
    c = fig.add_subplot(gs[2, 2:])
    c.hist(d["ate_win"], bins=25, color=BLUE, alpha=0.85, edgecolor=BG)
    c.axvline(0, color=FG, ls="--")
    c.xaxis.set_major_formatter(PCT)
    c.set_title("Распределение ATE")
    save(fig, out, "00_dashboard.png")


def p_forest(d, out, top):
    d = d.reindex(d["ate_win"].abs().sort_values(ascending=False).index[:top]).sort_values("ate_win")
    fig, ax = plt.subplots(figsize=(9, max(4, 0.33 * len(d) + 1.5)))
    y = np.arange(len(d))
    ax.hlines(y, d["ci_lo_win"], d["ci_hi_win"], color=MUTED, lw=1.4, zorder=2)
    has = d["naive_diff"].notna()
    ax.hlines(y[has], d.loc[has, "naive_diff"], d.loc[has, "ate_win"], color="#c9c5b8", lw=1, ls=":")
    sc = ax.scatter(d["ate_win"], y, c=d["e_value_ci"], cmap="viridis", vmin=1.0,
                    vmax=max(1.5, d["e_value_ci"].max()), s=60, zorder=3, edgecolor=FG, lw=0.5, label="ATE (DML)")
    ax.scatter(d["naive_diff"], y, marker="D", s=34, facecolor="none", edgecolor=BAD, lw=1.3, zorder=3,
               label="наивная разница")
    ax.axvline(0, color=FG, lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(d["label"], fontsize=8)
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlabel("Эффект на вероятность победы, 95% CI")
    ax.set_title("Причинный эффект героя и разница с обычным винрейтом")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.colorbar(sc, ax=ax, pad=0.02, shrink=0.6).set_label("E-value (граница CI)")
    save(fig, out, "01_forest_win.png")


def p_naive(d, out):
    d = d.dropna(subset=["naive_diff"])
    fig, ax = plt.subplots(figsize=(7.5, 7))
    zero_lines(ax)
    diag(ax, max(d["naive_diff"].abs().max(), d["ate_win"].abs().max()) * 1.12)
    sc = ax.scatter(d["naive_diff"], d["ate_win"], c=d["e_value_ci"], cmap="viridis", vmin=1.0,
                    vmax=max(1.5, d["e_value_ci"].max()), s=sizes(d), edgecolor=FG, lw=0.5, alpha=0.9)
    annotate(ax, d, "naive_diff", "ate_win", key=(d["ate_win"] - d["naive_diff"]).abs(), max_labels=25)
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("Наивная разница винрейтов (герой − остальные на позиции)")
    ax.set_ylabel("ATE (DML)")
    ax.set_title("Что изменила поправка: на диагонали - ничего")
    fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.02).set_label("E-value (CI)")
    save(fig, out, "02_naive_vs_ate.png")


def p_map(d, out):
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.axhline(1.0, color=FG, lw=0.8)
    ax.axvline(0, color=FG, lw=0.8)
    ax.axhline(1.2, color=BAD, lw=1, ls="--")
    ax.text(0, 1.205, " хрупко", color=BAD, fontsize=8, va="bottom")
    ax.scatter(d["ate_win"], d["e_value_ci"], s=sizes(d, 260), c=np.where(d["ate_win"] > 0, GOOD, BAD),
               alpha=0.75, edgecolor=FG, lw=0.5)
    sig = d[d["e_value_ci"] > 1.0001]
    annotate(ax, sig, "ate_win", "e_value_ci", key=sig["e_value_ci"] - 1)
    ax.text(0.99, 0.02, f"{len(d) - len(sig)} точек на линии 1.0 - эффект незначим, не подписаны",
            transform=ax.transAxes, ha="right", fontsize=8, color=MUTED)
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlabel("ATE на победу")
    ax.set_ylabel("E-value: насколько силён должен быть скрытый фактор")
    ax.set_title("Карта устойчивости (размер точки - число игр)")
    save(fig, out, "03_robustness_map.png")


def p_sides(frames, out, mt):
    if "radiant" not in frames or "dire" not in frames:
        return
    m = frames["radiant"].merge(frames["dire"], on=["hero_id", "hero_name", "position"], suffixes=("_r", "_d"))
    m = m[(m["n_treated_r"] >= mt) & (m["n_treated_d"] >= mt)].dropna(subset=["ate_win_r", "ate_win_d"]).reset_index(drop=True)
    if m.empty:
        return
    m["label"] = m["hero_name"] + " p" + m["position"].astype(int).astype(str)
    fig, ax = plt.subplots(figsize=(7.5, 7))
    zero_lines(ax)
    diag(ax, max(m["ate_win_r"].abs().max(), m["ate_win_d"].abs().max()) * 1.15)
    ax.errorbar(m["ate_win_r"], m["ate_win_d"], xerr=1.96 * m["se_win_r"], yerr=1.96 * m["se_win_d"],
                fmt="none", ecolor="#c9c5b8", lw=0.8, zorder=1)
    ax.scatter(m["ate_win_r"], m["ate_win_d"], s=50, c=[POS_COL[int(p)] for p in m["position"]],
               edgecolor=FG, lw=0.5, zorder=2)
    annotate(ax, m, "ate_win_r", "ate_win_d", max_labels=40)
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    r = np.corrcoef(m["ate_win_r"], m["ate_win_d"])[0, 1]
    ax.set_xlabel("ATE на Radiant")
    ax.set_ylabel("ATE на Dire")
    ax.set_title(f"Повторяемость между сторонами (r = {r:.2f})")
    save(fig, out, "04_sides.png")


def p_scatter(d, out, name, x, y, xl, yl, title, color=None, eq=False):
    if x not in d or y not in d:
        return
    dd = d.dropna(subset=[x, y]).reset_index(drop=True)
    if dd.empty:
        return
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    zero_lines(ax)
    if eq:
        lim = max(dd[x].abs().max(), dd[y].abs().max()) * 1.15
        diag(ax, lim)
    ax.scatter(dd[x], dd[y], s=sizes(dd), c=[POS_COL[int(p)] for p in dd["position"]] if color is None else color,
               alpha=0.85, edgecolor=FG, lw=0.5)
    annotate(ax, dd, x, y, key=dd[y].abs() * 10 + dd[x].abs(), max_labels=25)
    if y == "ate_win":
        ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_title(title)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f"поз. {p}") for p, c in POS_COL.items()]
    ax.legend(handles=handles, frameon=False, fontsize=8, ncol=5, loc="upper center")
    save(fig, out, name)


def p_distribution(d, out):
    a = d["ate_win"].to_numpy()
    n = d["naive_diff"].dropna().to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for arr, lab, col in ((n, "наивный", BAD), (a, "ATE (DML)", BLUE)):
        if len(arr) < 8:
            continue
        W, p = stats.shapiro(arr)
        ps = f"{p:.3f}" if p >= 0.001 else "<0.001"
        axes[0].hist(arr, bins=25, density=True, alpha=0.55, color=col, edgecolor=BG,
                     label=f"{lab}: σ={arr.std(ddof=1):.3f}, skew={stats.skew(arr):+.2f}, SW p={ps}")
        (osm, osr), (sl, ic, r) = stats.probplot(arr, dist="norm")
        axes[1].scatter(osm, osr, s=22, color=col, alpha=0.75, edgecolor=FG, lw=0.4, label=f"{lab} (R²={r * r:.3f})")
        axes[1].plot(osm, sl * osm + ic, color=col, lw=1.5)
    axes[0].axvline(0, color=FG, ls="--", lw=1)
    axes[0].xaxis.set_major_formatter(PCT)
    axes[0].set_title("Распределение эффектов")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].yaxis.set_major_formatter(PCT)
    axes[1].set_xlabel("Теоретические квантили N(0,1)")
    axes[1].set_title("QQ-plot")
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, out, "09_distribution.png")


def p_candles(d, out, top):
    cols = [("naive_win", "ate_win", "Все матчи")] + [(f"naive_{s}", f"ate_{s}", t) for s, t in STAGES]
    cols = [c for c in cols if c[0] in d and c[1] in d]
    if not cols:
        return
    fig, axes = plt.subplots(1, len(cols), figsize=(5.6 * len(cols), max(7, top * 0.3)))
    axes = np.atleast_1d(axes)
    for ax, (nc, ac, title) in zip(axes, cols):
        t = d.dropna(subset=[nc, ac])
        t = t.reindex(t[ac].abs().sort_values(ascending=False).index[:top]).sort_values(ac).reset_index(drop=True)
        for i, r in t.iterrows():
            c = GOOD if r[ac] > 0 else BAD
            ax.plot([r[nc], r[ac]], [i, i], color=c, lw=2.5, alpha=0.55, zorder=1)
            ax.scatter(r[nc], i, marker="D", color="white", edgecolor=MUTED, s=34, zorder=2)
            ax.scatter(r[ac], i, color=c, edgecolor=FG, s=54, zorder=3)
        ax.axvline(0, color=FG, lw=1.2)
        ax.set_yticks(range(len(t)))
        ax.set_yticklabels(t["label"], fontsize=8)
        ax.xaxis.set_major_formatter(PCT)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    fig.suptitle("◇ наивный винрейт → ● ATE: как поправка сдвинула оценку", y=1.0, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, out, "10_candles_stages.png")


def p_pos_boxes(d, out):
    st = [(s, t) for s, t in STAGES if f"ate_{s}" in d and f"naive_{s}" in d]
    if not st:
        return
    fig, axes = plt.subplots(1, len(st), figsize=(5.5 * len(st), 5.5), sharey=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(0)
    for ax, (s, t) in zip(axes, st):
        diff = d[f"naive_{s}"] - d[f"ate_{s}"]
        data = [diff[d["position"] == p].dropna().to_numpy() for p in range(1, 6)]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.55, medianprops=dict(color=FG, lw=1.6))
        for patch, p in zip(bp["boxes"], range(1, 6)):
            patch.set(facecolor=POS_COL[p], alpha=0.5, edgecolor=FG)
        for k, arr in enumerate(data, 1):
            ax.scatter(k + rng.uniform(-0.15, 0.15, len(arr)), arr, s=9, color=FG, alpha=0.4, zorder=3)
        ax.axhline(0, color=FG, ls="--")
        ax.set_xticklabels([f"поз. {p}" for p in range(1, 6)])
        ax.yaxis.set_major_formatter(PCT)
        ax.set_title(t)
    axes[0].set_ylabel("наивный − ATE  (>0: DML «понизил» героя)")
    save(fig, out, "11_position_boxes.png")


def p_flower(d, out):
    st = [(s, t) for s, t in STAGES if f"ate_{s}" in d and f"naive_{s}" in d]
    if not st:
        return
    fig, axes = plt.subplots(1, len(st), figsize=(6.3 * len(st), 6.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (s, t) in zip(axes, st):
        dd = d.dropna(subset=[f"naive_{s}", f"ate_{s}"])
        lim = max(dd[f"naive_{s}"].abs().max(), dd[f"ate_{s}"].abs().max()) * 1.1
        for p in range(1, 6):
            x, y = (dd.loc[dd["position"] == p, c].to_numpy() for c in (f"naive_{s}", f"ate_{s}"))
            if len(x) < 3:
                continue
            ax.scatter(x, y, s=14, color=POS_COL[p], alpha=0.35)
            w, v = np.linalg.eigh(np.cov(x, y))
            ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
            ax.add_patch(Ellipse((x.mean(), y.mean()), *(4 * np.sqrt(np.maximum(w[::-1], 0))), angle=ang,
                                 fill=True, facecolor=POS_COL[p], alpha=0.15, edgecolor=POS_COL[p], lw=2))
            ax.scatter(x.mean(), y.mean(), s=130, marker="X", color=POS_COL[p], edgecolor=FG, zorder=5,
                       label=f"поз. {p}")
        zero_lines(ax)
        diag(ax, lim)
        ax.xaxis.set_major_formatter(PCT)
        ax.yaxis.set_major_formatter(PCT)
        ax.set_xlabel("наивный")
        ax.set_title(t)
    axes[0].set_ylabel("ATE")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Карта ролей: облака позиций (эллипс ≈ 95%, X - центр)", y=1.0, fontsize=13, fontweight="bold")
    save(fig, out, "12_position_map.png")


def p_pos_bars(d, out):
    g = d.groupby("position").agg(ate=("ate_win", "mean"), sd=("ate_win", "std"), n=("ate_win", "size"),
                                  naive=("naive_diff", "mean"), spread=("ate_win", lambda s: s.abs().mean()))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(g))
    axes[0].bar(x, g["spread"], color=[POS_COL[p] for p in g.index], alpha=0.85)
    for i, (p, r) in enumerate(g.iterrows()):
        axes[0].text(i, r["spread"], f"n={int(r['n'])}", ha="center", va="bottom", fontsize=8, color=MUTED)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"поз. {p}" for p in g.index])
    axes[0].yaxis.set_major_formatter(PCT)
    axes[0].set_title("Средняя сила эффекта |ATE| по позициям")
    for p in g.index:
        v = d.loc[d["position"] == p, "ate_win"].sort_values().to_numpy()
        axes[1].plot(np.linspace(0, 1, len(v)), v, color=POS_COL[p], lw=2, label=f"поз. {p}")
    axes[1].axhline(0, color=FG, lw=0.8)
    axes[1].yaxis.set_major_formatter(PCT)
    axes[1].set_xlabel("квантиль героев внутри позиции")
    axes[1].set_title("Разброс ATE внутри позиции")
    axes[1].legend(frameon=False, fontsize=8, ncol=5)
    save(fig, out, "13_position_bars.png")


# ---------------- 3D ----------------
PAGE = """<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Dota ATE 3D</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>body{margin:0;background:#0e1117;color:#e6e6e6;font-family:system-ui,sans-serif}
h2{margin:14px 20px 0;font-weight:500}p{margin:4px 20px;color:#9aa;font-size:13px}.g{height:88vh;min-height:560px}</style></head><body>
<h2>Карта эффектов: X победа, Y длительность, Z устойчивость; цвет - IMP, форма - позиция</h2>
<p>Крутите мышью; клик по легенде скрывает позицию; наведение - числа.</p><div id="a" class="g"></div>
<h2>Что сделали поправки: плоскость X=Y - «ничего не изменилось»</h2><p>Цвет: стороны согласны (синий) или спорят (красный).</p><div id="b" class="g"></div>
<script>
const D=__DATA__;const SYM={1:'circle',2:'diamond',3:'square',4:'cross',5:'x'};
const dark={paper_bgcolor:'#0e1117',font:{color:'#e6e6e6'},margin:{l:0,r:0,t:10,b:0},legend:{bgcolor:'rgba(0,0,0,0)'}};
const ax=t=>({title:t,backgroundcolor:'#151a23',gridcolor:'#2a3140',zerolinecolor:'#556',showbackground:true});
const smax=Math.max(...D.map(d=>d.n));const size=n=>6+18*Math.sqrt(n/smax);
const f=(v,k,u)=>v==null?'-':(v*k).toFixed(2)+u;
const hov=d=>`<b>${d.label}</b><br>ATE: ${f(d.win,100,' п.п.')} [${f(d.lo,100,'')}; ${f(d.hi,100,'')}]<br>наивная: ${f(d.naive,100,' п.п.')}<br>длит.: ${f(d.dur,1,' мин')}<br>IMP: ${f(d.imp,1,'')}<br>E-value: ${d.e.toFixed(2)}<br>игр: ${d.n}<br>R/D: ${f(d.r,100,'')} / ${f(d.dd,100,'')}`;
const t1=[];for(const p of [1,2,3,4,5]){const s=D.filter(d=>d.pos===p&&d.dur!=null);if(!s.length)continue;
t1.push({type:'scatter3d',mode:'markers',name:'pos'+p,x:s.map(d=>d.win),y:s.map(d=>d.dur),z:s.map(d=>d.e),text:s.map(hov),hoverinfo:'text',
marker:{size:s.map(d=>size(d.n)),symbol:SYM[p],color:s.map(d=>d.imp==null?0:d.imp),colorscale:'Turbo',cmin:-__IMPR__,cmax:__IMPR__,showscale:p===1,colorbar:{title:'IMP',len:.5,x:.95},line:{color:'#fff',width:.5},opacity:.95}});}
const st={type:'scatter3d',mode:'lines',hoverinfo:'skip',showlegend:false,line:{color:'rgba(150,160,180,.35)',width:2},x:[],y:[],z:[]};
for(const d of D.filter(d=>d.dur!=null)){st.x.push(d.win,d.win,null);st.y.push(d.dur,d.dur,null);st.z.push(1,d.e,null);}t1.push(st);
Plotly.newPlot('a',t1,{...dark,scene:{xaxis:{...ax('ATE победа'),tickformat:'.1%'},yaxis:ax('ATE длительность, мин'),zaxis:ax('E-value'),camera:{eye:{x:1.6,y:1.6,z:.9}}}},{responsive:true});
const s2=D.filter(d=>d.naive!=null&&d.dur!=null);const lim=Math.max(...s2.map(d=>Math.max(Math.abs(d.naive),Math.abs(d.win))))*1.1;
const gap=s2.map(d=>d.gap==null?0:d.gap);const gm=Math.max(.02,...gap);
Plotly.newPlot('b',[{type:'surface',x:[[-lim,lim],[-lim,lim]],y:[[-lim,-lim],[lim,lim]],z:[[0,0],[0,0]],opacity:.18,showscale:false,colorscale:[[0,'#8899aa'],[1,'#8899aa']],hoverinfo:'skip'},
{type:'scatter3d',mode:'markers',x:s2.map(d=>d.naive),y:s2.map(d=>d.win),z:s2.map(d=>d.dur),text:s2.map(hov),hoverinfo:'text',
marker:{size:s2.map(d=>size(d.n)),color:gap,colorscale:[[0,'#3a86ff'],[.5,'#ffd166'],[1,'#ef476f']],cmin:0,cmax:gm,showscale:true,colorbar:{title:'|R-D|',len:.5,x:.95},line:{color:'#fff',width:.5},opacity:.95}}],
{...dark,scene:{xaxis:{...ax('наивная разница'),tickformat:'.0%'},yaxis:{...ax('ATE (после поправок)'),tickformat:'.0%'},zaxis:ax('ATE длительность, мин'),camera:{eye:{x:1.5,y:-1.7,z:.8}}}},{responsive:true});
</script></body></html>"""


def p_3d(d, frames, out):
    gap = {}
    if "radiant" in frames and "dire" in frames:
        m = frames["radiant"].merge(frames["dire"], on=["hero_id", "position"], suffixes=("_r", "_d"))
        gap = {(r.hero_id, r.position): (r.ate_win_r, r.ate_win_d) for r in m.itertuples()}
    num = lambda v: None if pd.isna(v) else float(v)
    rows = []
    for r in d.itertuples():
        rd = gap.get((r.hero_id, r.position), (np.nan, np.nan))
        rows.append(dict(label=r.label, pos=int(r.position), win=float(r.ate_win), lo=float(r.ci_lo_win),
                         hi=float(r.ci_hi_win), naive=num(r.naive_diff), dur=num(getattr(r, "ate_duration", np.nan)),
                         imp=num(getattr(r, "ate_imp_self", np.nan)), e=float(r.e_value_ci), n=int(r.n_treated),
                         r=num(rd[0]), dd=num(rd[1]), gap=None if np.isnan(rd[0]) else float(abs(rd[0] - rd[1]))))
    imps = [abs(x["imp"]) for x in rows if x["imp"] is not None] or [1]
    html = PAGE.replace("__DATA__", json.dumps(rows, ensure_ascii=False)).replace(
        "__IMPR__", f"{max(1.0, float(np.percentile(imps, 95))):.2f}")
    (out / "3d_dota.html").write_text(html, encoding="utf-8")
    print("   3d_dota.html")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "result_draft")
    ap.add_argument("--wide", type=Path, default=DATA_DIR / "matches_wide.csv")
    ap.add_argument("--top", type=int, default=40, help="строк на forest-графике")
    ap.add_argument("--candles-top", type=int, default=30, help="героев на «гантелях»")
    ap.add_argument("--min-treated", type=int, default=2000)
    ap.add_argument("--no-3d", action="store_true")
    a = ap.parse_args()

    d, frames = load(a.dir, a.wide, a.min_treated)
    print(f"Строк (герой × позиция): {len(d)}")
    out = a.dir / "plots"
    out.mkdir(exist_ok=True)
    p_dashboard(d, frames, out)
    p_forest(d, out, a.top)
    p_naive(d, out)
    p_map(d, out)
    p_sides(frames, out, a.min_treated)
    p_scatter(d, out, "05_win_vs_duration.png", "ate_duration", "ate_win", "Эффект на длительность, мин",
              "Эффект на победу", "Победа и длительность")
    p_scatter(d, out, "06_imp_self_vs_win.png", "ate_imp_self", "ate_win", "ATE IMP героя", "ATE победа",
              "IMP героя vs победа")
    p_scatter(d, out, "07_imp_ally_vs_win.png", "ate_imp_ally_mean", "ate_win", "ATE IMP союзников", "ATE победа",
              "IMP союзников vs победа")
    p_scatter(d, out, "08_imp_self_vs_ally.png", "ate_imp_self", "ate_imp_ally_mean", "ATE IMP героя",
              "ATE IMP союзников", "Сам тащит или усиливает команду", eq=True)
    p_distribution(d, out)
    p_candles(d, out, a.candles_top)
    p_pos_boxes(d, out)
    p_flower(d, out)
    p_pos_bars(d, out)
    if not a.no_3d:
        p_3d(d, frames, out)
    print(f"\nГотово: {out}")


if __name__ == "__main__":
    main()