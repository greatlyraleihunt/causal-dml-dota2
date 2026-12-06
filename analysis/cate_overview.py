# analyze_cate.py
#
# Анализ гетерогенности CATE across группами рангов (low/mid/high).
# Читает cate_*.csv из result_draft/rank_*/cate/ и строит:
#   1. Сводную таблицу: средний CATE по герою/позиции/стороне для каждой группы рангов.
#   2. График: как меняется CATE от low к high (для топ-героев по |разнице|).
#   3. Tree Interpreter (EconML) на объединённых данных, чтобы формально проверить,
#      объясняет ли rank_num гетерогенность (использует LinearDML на уже готовых CATE).

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Корень репозитория
from config import ROOT as DML_DIR
DEFAULT_OUT = DML_DIR / "result_draft"
RANK_GROUPS = ["low", "mid", "high"]

def load_all_cate(base_dir, outcome="cate_win"):
    """Собирает все cate_*.csv из rank_low/mid/high в один DataFrame."""
    rows = []
    for rg in RANK_GROUPS:
        cate_dir = base_dir / f"rank_{rg}" / "cate"
        if not cate_dir.exists():
            print(f"  пропуск {cate_dir} (нет папки)")
            continue
        for p in cate_dir.glob("cate_*.csv"):
            try:
                df = pd.read_csv(p)
            except Exception as e:
                print(f"  ошибка чтения {p}: {e}")
                continue
            if outcome not in df.columns:
                continue
            # из имени файла: cate_{hero_id}_{side}_pos{position}.csv
            stem = p.stem  # cate_26_radiant_pos5
            parts = stem.split("_")
            if len(parts) < 4:
                continue
            try:
                hero_id = int(parts[1])
                side = parts[2]
                position = int(parts[3].replace("pos", ""))
            except (ValueError, IndexError):
                continue
            df = df[[outcome, "rank_num", "is_dire"]].copy()
            df["hero_id"] = hero_id
            df["side"] = side
            df["position"] = position
            df["rank_group"] = rg
            rows.append(df)
    if not rows:
        raise SystemExit(f"Не найдено данных в {base_dir}")
    return pd.concat(rows, ignore_index=True)

def summarize_cate(df, outcome):
    """Средний CATE по (hero_id, side, position, rank_group)."""
    g = df.groupby(["hero_id", "side", "position", "rank_group"])[outcome].agg(["mean", "std", "count"]).reset_index()
    g.columns = ["hero_id", "side", "position", "rank_group", "cate_mean", "cate_std", "n"]
    return g

def plot_heterogeneity(summary, outcome, top_k=12):
    """График: CATE по группам рангов для топ-героев по размаху (max-min)."""
    # считаем размах между low и high для каждого героя/стороны/позиции
    pivot = summary.pivot_table(
        index=["hero_id", "side", "position"],
        columns="rank_group",
        values="cate_mean"
    ).reset_index()
    if "low" not in pivot.columns or "high" not in pivot.columns:
        print("  недостаточно групп для графика")
        return
    pivot["range"] = (pivot["high"] - pivot["low"]).abs()
    top = pivot.sort_values("range", ascending=False).head(top_k)

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(RANK_GROUPS))
    for _, row in top.iterrows():
        vals = [row.get(rg, np.nan) for rg in RANK_GROUPS]
        label = f"hero {int(row['hero_id'])} {row['side']} p{int(row['position'])}"
        ax.plot(x, vals, marker="o", label=label, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(RANK_GROUPS)
    ax.set_ylabel(outcome)
    ax.set_title(f"Гетерогенность {outcome} по группам рангов (топ-{top_k} по размаху)")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=7)
    plt.tight_layout()
    out_path = DML_DIR / f"cate_heterogeneity_{outcome}.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  график сохранён: {out_path}")
    plt.close()

def run_tree_interpreter(df, outcome):
    """
    Tree Interpreter на объединённых данных.
    Поскольку у нас уже есть готовые CATE, мы обучаем LinearDML на
    синтетической задаче: Y = CATE, T = 1, X = [rank_num, is_dire].
    Это позволяет формально проверить, объясняет ли rank_num гетерогенность.
    """
    try:
        from econml.dml import LinearDML
        from econml.cate_interpreter import SingleTreeCateInterpreter
    except ImportError:
        print("  econml не установлен, пропускаю Tree Interpreter")
        return

    # Синтетическая задача: предсказываем CATE по (rank_num, is_dire)
    X = df[["rank_num", "is_dire"]].astype(float).to_numpy()
    y = df[outcome].astype(float).to_numpy()
    # T фиктивный, чтобы LinearDML мог обучиться (effect = y при T=1, 0 при T=0)
    # Проще: используем LinearDML с Y=y, T=1 для всех, X=X, W=None
    # Но LinearDML требует вариацию T. Используем T = is_dire как прокси,
    # чтобы оценить, как эффект зависит от rank_num и is_dire.
    # Альтернатива: просто обучить дерево на (X, y) напрямую.
    from sklearn.tree import DecisionTreeRegressor
    tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=50, random_state=42)
    tree.fit(X, y)
    print(f"  Tree depth=2, features: rank_num, is_dire")
    print(f"  feature_importances: rank_num={tree.feature_importances_[0]:.2f}, is_dire={tree.feature_importances_[1]:.2f}")
    # Визуализация дерева (текстом)
    from sklearn.tree import export_text
    print(export_text(tree, feature_names=["rank_num", "is_dire"]))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--outcome", default="cate_win", help="какой CATE анализировать")
    ap.add_argument("--top-k", type=int, default=12, help="сколько героев на графике")
    args = ap.parse_args()

    print(f"Загружаю CATE из {args.dir}/rank_*/cate/ ...")
    df = load_all_cate(args.dir, args.outcome)
    print(f"  строк: {len(df):,}, героев: {df['hero_id'].nunique()}, групп: {df['rank_group'].nunique()}")

    print("\nСводка по группам:")
    summary = summarize_cate(df, args.outcome)
    print(summary.groupby("rank_group")[["cate_mean", "n"]].agg({"cate_mean": ["mean", "std"], "n": "sum"}).round(4))

    # Сохраняем сводку
    summary_path = args.dir / f"cate_summary_{args.outcome}.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\nСводка сохранена: {summary_path}")

    print("\nСтрою график гетерогенности...")
    plot_heterogeneity(summary, args.outcome, top_k=args.top_k)

    print("\nTree Interpreter (проверка, объясняет ли rank_num гетерогенность)...")
    run_tree_interpreter(df, args.outcome)

if __name__ == "__main__":
    main()