# analyze_hero_meta.py - сопоставление результатов DML с метаданными героев.
#   python analyze_hero_meta.py
# Результат: таблица корреляций в консоли + графики в result_draft/plots_meta/

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import HEROES_META, RESULTS_DIR
DEFAULT_RESULTS = RESULTS_DIR / "rank_mid" / "results_dml_pooled.csv"
DEFAULT_META = HEROES_META
DEFAULT_OUT = RESULTS_DIR / "plots_meta"

BG, FG, GRID = "#fbfaf7", "#26262b", "#e4e1d8"
GOOD, BAD, BLUE = "#2a9d8f", "#d1495b", "#3d5a80"


def load_meta(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def merge_meta(df, meta):
    # meta = {"14": {"name": ..., "roles": [...], "complexity": 2}, ...}
    df = df.copy()
    df["complexity"] = df["hero_id"].astype(str).map(
        lambda x: meta.get(x, {}).get("complexity")
    )
    df["roles"] = df["hero_id"].astype(str).map(
        lambda x: meta.get(x, {}).get("roles", [])
    )
    df["n_roles"] = df["roles"].apply(len)
    # One-hot по ролям
    all_roles = sorted({r for roles in df["roles"] for r in roles})
    for r in all_roles:
        df[f"role_{r}"] = df["roles"].apply(lambda rs: int(r in rs))
    return df


def main():
    df = pd.read_csv(DEFAULT_RESULTS)
    df = df[df["n_treated"] >= 2000].dropna(subset=["ate_win"]).copy()
    meta = load_meta(DEFAULT_META)
    df = merge_meta(df, meta)

    print(f"Строк: {len(df)}")
    print(f"Героев с метаданными: {df['complexity'].notna().sum()}")

    # ============================================================
    # 1. Корреляции ATE win с метаданными
    # ============================================================
    print("\n" + "=" * 60)
    print("КОРРЕЛЯЦИИ ATE WIN С МЕТАДАННЫМИ")
    print("=" * 60)

    targets = ["complexity", "n_roles"] + [c for c in df.columns if c.startswith("role_")]
    for t in targets:
        if t not in df:
            continue
        x = df[t].to_numpy(float)
        y = df["ate_win"].to_numpy(float)
        mask = ~np.isnan(x) & ~np.isnan(y)
        if mask.sum() < 5:
            continue
        r, p = stats.pearsonr(x[mask], y[mask])
        # Для бинарных ролей — разница средних
        if t.startswith("role_"):
            a = df.loc[df[t] == 1, "ate_win"].mean()
            b = df.loc[df[t] == 0, "ate_win"].mean()
            print(f"  {t:<20} r={r:+.3f}, p={p:.3f} | mean(1)={a:+.3f}, mean(0)={b:+.3f}")
        else:
            print(f"  {t:<20} r={r:+.3f}, p={p:.3f}")

    # ============================================================
    # 2. Средний ATE по сложности
    # ============================================================
    print("\n" + "=" * 60)
    print("СРЕДНИЙ ATE ПО СЛОЖНОСТИ")
    print("=" * 60)
    by_complexity = df.dropna(subset=["complexity"]).groupby("complexity")["ate_win"].agg(
        ["mean", "std", "count"])
    print(by_complexity.to_string())

    # ============================================================
    # 3. Средний ATE по ролям
    # ============================================================
    print("\n" + "=" * 60)
    print("СРЕДНИЙ ATE ПО РОЛЯМ (если герой имеет роль)")
    print("=" * 60)
    role_cols = [c for c in df.columns if c.startswith("role_")]
    rows = []
    for c in role_cols:
        sub = df[df[c] == 1]
        if len(sub) < 3:
            continue
        rows.append({
            "role": c.replace("role_", ""),
            "n": len(sub),
            "mean_ate": sub["ate_win"].mean(),
            "std_ate": sub["ate_win"].std(),
        })
    role_df = pd.DataFrame(rows).sort_values("mean_ate", ascending=False)
    print(role_df.to_string(index=False))

    # ============================================================
    # 4. Графики
    # ============================================================
    out = DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)

    # 4.1 ATE vs complexity
    fig, ax = plt.subplots(figsize=(8, 5))
    d = df.dropna(subset=["complexity"])
    for c in sorted(d["complexity"].unique()):
        sub = d[d["complexity"] == c]
        ax.scatter(np.full(len(sub), c) + np.random.uniform(-0.1, 0.1, len(sub)),
                   sub["ate_win"], alpha=0.6, edgecolor=FG, s=40, label=f"complexity={c}")
    ax.axhline(0, color=FG, lw=0.8)
    ax.set_xticks(sorted(d["complexity"].unique()))
    ax.set_xlabel("Сложность (1 = простой, 3 = сложный)")
    ax.set_ylabel("ATE win")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:+.1%}"))
    ax.set_title("ATE win в зависимости от сложности героя")
    ax.legend(frameon=False)
    plt.tight_layout()
    fig.savefig(out / "01_ate_vs_complexity.png", dpi=150)
    plt.close(fig)

    # 4.2 Средний ATE по ролям
    if not role_df.empty:
        fig, ax = plt.subplots(figsize=(9, max(4, 0.4 * len(role_df))))
        colors = [GOOD if v > 0 else BAD for v in role_df["mean_ate"]]
        ax.barh(role_df["role"], role_df["mean_ate"], color=colors, alpha=0.8)
        ax.axvline(0, color=FG, lw=1)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:+.1%}"))
        ax.set_xlabel("Средний ATE win")
        ax.set_title("Средний ATE win по ролям героев")
        plt.tight_layout()
        fig.savefig(out / "02_ate_by_role.png", dpi=150)
        plt.close(fig)

    print(f"\nГрафики сохранены в: {out}")


if __name__ == "__main__":
    main()