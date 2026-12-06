# viz_role_pos.py - роли героев с учётом позиции.
#
# 1. Регрессия ATE ~ роли + FE позиции (WLS, кластеры SE по героям):
#    роль оценивается при выравнивании по составу позиций.
# 2. Теплокарта роль x позиция на МУЛЬТИЛЕЙБЛАХ (герой попадает в каждую
#    свою роль) - согласована с барчартом 02_ate_by_role.
#    Ячейки с малым числом героев не прячутся, а рисуются серым с n=<число>.
# 3. Доп. карта по первой роли из JSON (primary) - для сравнения; при
#    неравномерном порядке тегов она недосчитывает роли, печатается
#    распределение первых ролей, чтобы это было видно.
#
#   python viz_role_pos.py
#   python viz_role_pos.py --results result_draft/rank_mid/results_dml_pooled.csv
#
# Вывод: консольные таблицы + графики в result_draft/plots_meta_pos/

import argparse
import glob as globlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import HEROES_META, RESULTS_DIR
DEFAULT_RESULTS = RESULTS_DIR / "rank_*" / "results_dml_pooled.csv"
DEFAULT_META = HEROES_META
DEFAULT_OUT = RESULTS_DIR / "plots_meta_pos"

BG, FG, GRID = "#fbfaf7", "#26262b", "#e4e1d8"
GOOD, BAD = "#2a9d8f", "#d1495b"
RANK_ORDER = ["low", "mid", "high"]
MIN_CELL = 5          # минимум героев в ячейке теплокарты; меньше - серым с n=
MIN_HEROES_REG = 8    # минимум героев с ролью для включения в регрессию


def load_results(pattern):
    files = sorted(globlib.glob(str(pattern)))
    if not files:
        raise SystemExit(
            f"Не найдены файлы результатов по шаблону: {pattern}\n"
            f"Запусти из папки DML или передай --results путь к CSV"
        )
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        rank_dir = Path(f).parent.name          # rank_low / rank_mid / rank_high
        if "rank_group" not in df.columns:
            df["rank_group"] = rank_dir.replace("rank_", "")
        dfs.append(df)
    out = pd.concat(dfs, ignore_index=True)
    print(f"Загружено файлов: {len(files)}, строк: {len(out)}")
    return out


def load_meta(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def add_roles(df, meta):
    df["roles"] = df["hero_id"].astype(str).map(
        lambda x: meta.get(x, {}).get("roles", []))
    all_roles = sorted({r for roles in df["roles"] for r in roles})
    for r in all_roles:
        df[f"role_{r}"] = df["roles"].apply(lambda rs: int(r in rs))
    return df, all_roles


def wls_cluster(df, role_cols, y="ate_win", w="n_treated", cluster="hero_id"):
    """ATE ~ константа + роли + FE позиции. Кластерные SE (CR1) по героям."""
    pos_d = pd.get_dummies(df["position"].astype(int), prefix="pos",
                           drop_first=True).astype(float)
    X = np.column_stack([np.ones(len(df)),
                         df[role_cols].to_numpy(float),
                         pos_d.to_numpy(float)])
    yv = df[y].to_numpy(float)
    wv = df[w].to_numpy(float) / max(df[w].to_numpy(float).mean(), 1)
    XtW = X.T * wv
    XtWX_inv = np.linalg.pinv(XtW @ X)
    beta = XtWX_inv @ (XtW @ yv)
    e = yv - X @ beta
    cl = df[cluster].to_numpy()
    uniq = pd.unique(cl)
    G = len(uniq)
    n, k = X.shape
    meat = np.zeros((k, k))
    for g in uniq:
        m = cl == g
        s = (X[m] * wv[m, None]).T @ e[m]
        meat += np.outer(s, s)
    V = (XtWX_inv @ meat @ XtWX_inv
         * (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1)))
    se = np.sqrt(np.diag(V))
    names = ["const"] + role_cols + list(pos_d.columns)
    out = pd.DataFrame({"term": names, "beta": beta, "se": se})
    out["z"] = out["beta"] / out["se"].replace(0, np.nan)
    return out, names


def role_means(df, role_cols):
    rows = []
    for c in role_cols:
        sub = df[df[c] == 1]
        if len(sub) < 3:
            continue
        rows.append({"role": c.replace("role_", ""), "n_rows": len(sub),
                     "raw_mean": sub["ate_win"].mean()})
    return pd.DataFrame(rows)


def run_rank(df_rank, all_roles, min_heroes=MIN_HEROES_REG):
    role_cols = [f"role_{r}" for r in all_roles
                 if (df_rank[f"role_{r}"] == 1).sum() >= min_heroes]
    if not role_cols:
        return None, None
    reg, names = wls_cluster(df_rank, role_cols)
    adj = (reg[reg["term"].isin(role_cols)]
           .assign(role=lambda d: d["term"].str.replace("role_", ""))
           .set_index("role"))
    raw = role_means(df_rank, role_cols).set_index("role")
    tab = raw.join(adj[["beta", "se", "z"]].rename(columns={"beta": "adj_mean"}))
    tab["diff"] = tab["adj_mean"] - tab["raw_mean"]
    return tab.sort_values("adj_mean"), reg


def plot_adjusted(tabs, out):
    ranks = [r for r in RANK_ORDER if r in tabs and tabs[r] is not None]
    if not ranks:
        return
    fig, axes = plt.subplots(1, len(ranks),
                             figsize=(6.2 * len(ranks), 5.2), sharey=False)
    if len(ranks) == 1:
        axes = [axes]
    for ax, rank in zip(axes, ranks):
        tab = tabs[rank]
        ypos = np.arange(len(tab))
        h = 0.38
        ax.barh(ypos + h / 2, tab["raw_mean"], height=h, color="#9db4c0",
                alpha=0.9, label="сырое среднее")
        ax.barh(ypos - h / 2, tab["adj_mean"], height=h,
                color=[GOOD if v > 0 else BAD for v in tab["adj_mean"]],
                label="с поправкой на позицию")
        for i, (m, s) in enumerate(zip(tab["adj_mean"], tab["se"])):
            ax.plot([m - 1.96 * s, m + 1.96 * s], [i - h / 2, i - h / 2],
                    color=FG, lw=1.4)
        ax.set_yticks(ypos, tab.index)
        ax.axvline(0, color=FG, lw=1)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:+.1%}"))
        ax.set_title(f"ранг: {rank}", fontsize=11)
        ax.set_xlabel("Средний ATE win")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.patch.set_facecolor(BG)
    fig.suptitle("Средний ATE win по ролям: сырое vs с поправкой на позицию", y=1.0)
    plt.tight_layout()
    fig.savefig(out / "03_role_adjusted_by_rank.png", dpi=150, facecolor=BG)
    plt.close(fig)


# ---------------------------------------------------------------- теплокарты
def _long_table(df, roles_col="roles"):
    """Разворачиваем мультилейблы в длинный формат: одна строка = (герой, роль)."""
    rows = []
    for _, r in df.iterrows():
        rs = r[roles_col]
        if not isinstance(rs, list):
            continue
        for role in rs:
            rows.append({"rank_group": r["rank_group"], "role": role,
                         "position": int(r["position"]), "ate": r["ate_win"],
                         "hero_id": r["hero_id"]})
    return pd.DataFrame(rows)


def _draw_heatmap(axes, ranks, long_df, all_roles, out, fname, min_cell,
                  suptitle, print_first_roles=False):
    if not ranks:
        return
    fig, axes = plt.subplots(1, len(ranks),
                             figsize=(5.0 * len(ranks),
                                      0.42 * len(all_roles) + 2.8))
    if len(ranks) == 1:
        axes = [axes]
    vmax = max(0.005, long_df["ate"].abs().quantile(0.9))
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#f0ede4")
    for ax, rank in zip(axes, ranks):
        sub = long_df[long_df["rank_group"] == rank]
        mean_mat = sub.groupby(["role", "position"])["ate"].mean().unstack()
        cnt_mat = sub.groupby(["role", "position"])["hero_id"].nunique().unstack()
        mean_mat = mean_mat.reindex(index=all_roles, columns=range(1, 6))
        cnt_mat = cnt_mat.reindex(index=all_roles, columns=range(1, 6))
        vals = mean_mat.to_numpy(float)
        cnts = cnt_mat.to_numpy(float)
        # ячейки без данных или с малым n - маскируем (серый фон)
        masked = np.ma.masked_where(np.isnan(vals) | (cnts < min_cell), vals)
        im = ax.imshow(masked, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(5), [f"pos{i}" for i in range(1, 6)])
        ax.set_yticks(range(len(all_roles)), all_roles)
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v, c = vals[i, j], cnts[i, j]
                if np.isnan(v):
                    continue
                if c < min_cell:
                    ax.text(j, i, f"n={int(c)}", ha="center", va="center",
                            fontsize=6.5, color="#8a8778")
                else:
                    ax.text(j, i, f"{v * 100:+.1f}\nn={int(c)}", ha="center",
                            va="center", fontsize=6.5, color=FG)
        ax.set_title(f"ранг: {rank}", fontsize=11)
    if print_first_roles:
        dist = (long_df.groupby("role")["hero_id"].nunique()
                .sort_values(ascending=False))
        suptitle += f"   |   героев по первой роли: {dist.to_dict()}"
    fig.patch.set_facecolor(BG)
    fig.suptitle(suptitle, y=1.0)
    fig.colorbar(im, ax=axes, shrink=0.7, format=lambda x, _: f"{x:+.1%}")
    plt.tight_layout()
    fig.savefig(out / fname, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def plot_heatmaps(df, all_roles, out, min_cell=MIN_CELL):
    ranks = [r for r in RANK_ORDER if r in df["rank_group"].unique()]
    # 1) мультилейблы: герой в каждой своей роли
    long = _long_table(df, "roles")
    if not long.empty:
        _draw_heatmap(axes=None, ranks=ranks, long_df=long, all_roles=all_roles,
                      out=out, fname="04_role_position_heatmap.png",
                      min_cell=min_cell,
                      suptitle="Средний ATE win: роль x позиция (мультилейбл)")
    # 2) первая роль из JSON - для сравнения
    df2 = df.copy()
    df2["role_first"] = df2["roles"].apply(
        lambda rs: rs[0] if isinstance(rs, list) and rs else None)
    long_first = _long_table(df2.rename(columns={"role_first": "roles"})
                             .dropna(subset=["roles"]).assign(
                                 roles=lambda d: d["roles"].apply(lambda x: [x])),
                             "roles")
    if not long_first.empty:
        _draw_heatmap(axes=None, ranks=ranks, long_df=long_first,
                      all_roles=all_roles, out=out,
                      fname="05_role_position_heatmap_primary.png",
                      min_cell=min_cell,
                      suptitle="Средний ATE win: роль x позиция (первая роль)",
                      print_first_roles=True)


def print_small_cells(long_df, min_cell=MIN_CELL, top=8):
    """Ячейки, скрытые фильтром: кто там и какой знак эффекта."""
    small = (long_df.groupby(["rank_group", "role", "position"])
             .agg(n=("hero_id", "nunique"), mean_ate=("ate", "mean"))
             .query("n > 0 and n < @min_cell")
             .sort_values("n"))
    if small.empty:
        print("Ячеек с n < min_cell нет.")
        return
    print(f"\nЯчейки с малым числом героев (n < {min_cell}), топ-{top} по скудости:")
    for (rank, role, pos), row in small.head(top).iterrows():
        print(f"  {rank:<5} {role:<10} pos{pos}: n={int(row['n'])}, "
              f"mean ATE = {row['mean_ate']:+.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--meta", type=Path, default=DEFAULT_META)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--min-cell", type=int, default=MIN_CELL)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = load_results(args.results)
    df = df[df["n_treated"] >= 2000].dropna(subset=["ate_win"])
    meta = load_meta(args.meta)
    df, all_roles = add_roles(df, meta)
    print(f"Строк (герой x позиция): {len(df)}, героев: {df['hero_id'].nunique()}, "
          f"ранги: {sorted(df['rank_group'].unique())}")

    # распределение первых ролей - диагностика прошлого бага
    first = df["roles"].apply(lambda rs: rs[0] if isinstance(rs, list) and rs else None)
    dist = first.value_counts()
    print("\nРаспределение первой роли (roles[0]):")
    for r, c in dist.items():
        print(f"  {r:<10} {c}")

    tabs = {}
    for rank in sorted(df["rank_group"].unique()):
        tab, reg = run_rank(df[df["rank_group"] == rank], all_roles)
        tabs[rank] = tab
        if tab is None:
            print(f"\n[{rank}] мало героев в ролях, пропуск")
            continue
        print(f"\n{'=' * 72}\n  РАНГ: {rank}  "
              f"(ATE ~ роли + FE позиции, WLS, кластеры по героям)\n{'=' * 72}")
        show = tab[["n_rows", "raw_mean", "adj_mean", "se", "z", "diff"]].copy()
        for c in ["raw_mean", "adj_mean", "se", "diff"]:
            show[c] = show[c].map(lambda v: f"{v:+.4f}" if pd.notna(v) else "-")
        show["z"] = show["z"].map(lambda v: f"{v:+.2f}" if pd.notna(v) else "-")
        print(show.to_string())
        big = tab[tab["diff"].abs() > 0.002]
        if len(big):
            print("\n  Роль сдвинулась сильнее всего после поправки "
                  "(сырое среднее вводило в заблуждение):")
            for r, row in big.sort_values("diff", key=abs,
                                          ascending=False).iterrows():
                print(f"    {r:<12} сырое {row['raw_mean']:+.4f} -> "
                      f"поправка {row['adj_mean']:+.4f}")

    plot_adjusted(tabs, args.out)
    plot_heatmaps(df, all_roles, args.out, min_cell=args.min_cell)
    long = _long_table(df, "roles")
    if not long.empty:
        print_small_cells(long, min_cell=args.min_cell)
    print(f"\nГрафики: {args.out}")


if __name__ == "__main__":
    main()

