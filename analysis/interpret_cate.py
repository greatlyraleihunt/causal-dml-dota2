# interpret_cate.py
#
# Переобучает LinearDML для конкретного героя и строит:
#   1. SingleTreeCateInterpreter (дерево гетерогенности)
#   2. SingleTreePolicyInterpreter (правило "брать/не брать")
#   3. SHAP summary plot (если фич > 2)

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_dml as rd  # noqa: E402

warnings.filterwarnings("ignore")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hero-id", type=int, required=True)
    ap.add_argument("--position", type=int, required=True)
    ap.add_argument("--side", type=str, default="radiant", choices=["radiant", "dire", "pooled"])
    ap.add_argument("--rank-group", type=str, default="high", choices=["low", "mid", "high"])
    ap.add_argument("--outcome", type=str, default="win", choices=["win", "duration"])
    args = ap.parse_args()

    rd.WMODE = "draft"
    rd.KEEP_X_BANNED = False
    rd.USE_PRANKS = True
    # Используем быстрый режим, чтобы не ждать 500 итераций
    rd.ITERS, rd.DEPTH, rd.CV = 100, 5, 2

    print("Загружаю данные...")
    df = rd.load_wide(rd.DEFAULT_WIDE, Path("draft_extras.csv"))
    lo, hi = rd.RANK_GROUPS[args.rank_group]
    df = df[(df["rank_num"] >= lo) & (df["rank_num"] <= hi)].copy()
    sdata, common, all_heroes = rd.make_sdata(df)

    hero_id = args.hero_id
    pos = args.position
    target_col = int(np.searchsorted(all_heroes, hero_id))

    # Строим таблицу
    if args.side == "pooled":
        tbl = rd.build_pooled_table(sdata, hero_id, pos, all_heroes, target_col, common)
    else:
        tbl = rd.build_side_table(sdata, args.side, hero_id, pos, all_heroes, target_col, common)

    T = tbl["T"]
    n, n1 = len(T), int(T.sum())
    if n < 500 or n1 < 100:
        raise SystemExit(f"Мало данных: n={n}, treated={n1}")

    rank = tbl["rank"].astype(np.float32)
    if args.side == "pooled":
        X = np.column_stack([rank, tbl["is_dire"].astype(np.float32)])
        feature_names = ["rank_num", "is_dire"]
    else:
        X = rank.reshape(-1, 1)
        feature_names = ["rank_num"]

    W = tbl["W"]
    treated = T == 1

    # Выбираем исход
    if args.outcome == "win":
        y = tbl["win"].astype(int)
        kind = "bin"
    else:
        y = (tbl["duration"] / 60.0).astype(np.float32)
        kind = "reg"

    print(f"Герой {hero_id}, pos{pos}, {args.side}, {args.rank_group}: n={n:,}, treated={n1:,}")

    # Обучаем модель
    print("Обучаю LinearDML (быстрый режим)...")
    est = rd._estimator(kind)
    est.fit(y, T, X=X, W=W)

    # 1. Tree Interpreter
    from econml.cate_interpreter import SingleTreeCateInterpreter
    print("\nСтрою SingleTreeCateInterpreter...")
    intrp_cate = SingleTreeCateInterpreter(
        include_model_uncertainty=True,
        max_depth=2,
        min_samples_leaf=50
    )
    intrp_cate.interpret(est, X)
    fig_cate, ax_cate = plt.subplots(figsize=(10, 5))
    intrp_cate.plot(ax=ax_cate, feature_names=feature_names, fontsize=10)
    plt.title(f"CATE Tree: Hero {hero_id} pos{pos} ({args.rank_group})")
    out_cate = rd.DML_DIR / f"tree_cate_{hero_id}_{args.side}_pos{pos}_{args.rank_group}.png"
    plt.savefig(out_cate, dpi=150, bbox_inches="tight")
    print(f"  сохранено: {out_cate}")
    plt.close()

    # 2. Policy Interpreter
    from econml.cate_interpreter import SingleTreePolicyInterpreter
    print("\nСтрою SingleTreePolicyInterpreter...")
    intrp_policy = SingleTreePolicyInterpreter(
        max_depth=2,
        min_samples_leaf=50,
        min_impurity_decrease=0.001
    )
    # cost=0: "брать" если эффект > 0
    intrp_policy.interpret(est, X, sample_treatment_costs=0.0)
    fig_pol, ax_pol = plt.subplots(figsize=(10, 5))
    intrp_policy.plot(ax=ax_pol, feature_names=feature_names, fontsize=10)
    plt.title(f"Policy Tree: Hero {hero_id} pos{pos} ({args.rank_group})")
    out_pol = rd.DML_DIR / f"tree_policy_{hero_id}_{args.side}_pos{pos}_{args.rank_group}.png"
    plt.savefig(out_pol, dpi=150, bbox_inches="tight")
    print(f"  сохранено: {out_pol}")
    plt.close()

            # 3. SHAP (только если фич > 1)
    if X.shape[1] > 1:
        print("\nСчитаю SHAP values (может занять минуту)...")
        try:
            import shap
            
            # Берем подвыборку (200 точек достаточно для графика)
            idx_sample = np.random.default_rng(42).choice(n, size=min(200, n), replace=False)
            X_sample = X[idx_sample]

            # Используем KernelExplainer напрямую на функции est.effect
            f = lambda x: est.effect(X=x).flatten()
            
            # Фон для объяснения (100 точек)
            idx_bg = np.random.default_rng(43).choice(n, size=min(100, n), replace=False)
            explainer = shap.KernelExplainer(f, X[idx_bg])
            
            shap_values = explainer.shap_values(X_sample)

            # --- ИСПРАВЛЕНИЕ: достаем массив из Explanation ---
            if hasattr(shap_values, "values"):
                vals = shap_values.values
            else:
                vals = np.asarray(shap_values)
                
            # Если vals всё ещё список (для мультикласса), берем первый элемент
            if isinstance(vals, list):
                vals = vals[0]

            fig_shap = plt.figure(figsize=(10, 6))
            shap.summary_plot(vals, X_sample, feature_names=feature_names, show=False)
            
            out_shap = rd.DML_DIR / f"shap_{hero_id}_{args.side}_pos{pos}_{args.rank_group}.png"
            plt.savefig(out_shap, dpi=150, bbox_inches="tight")
            print(f"  сохранено: {out_shap}")
            plt.close()
            
        except Exception as e:
            print(f"  SHAP не сработал: {e}")

if __name__ == "__main__":
    main()