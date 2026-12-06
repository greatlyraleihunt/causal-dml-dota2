# analyze_cate_features.py
#
# Ищет, какие фичи из W объясняют гетерогенность CATE (кроме rank_num).
# Делает это для конкретного героя (--hero-id) и позиции (--position).
# 
# 1. Загружает matches_wide + draft_extras, строит таблицу через run_dml.build_table.
# 2. Подтягивает предсказанный CATE из result_draft/.../cate_*.csv.
# 3. Обучает дерево на W (топ-фичи) и считает корреляции.

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text

warnings.filterwarnings("ignore")

from dml import run_dml as rd  # noqa: E402
from config import EXTRAS_PATH

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hero-id", type=int, required=True, help="ID героя (например, 62)")
    ap.add_argument("--position", type=int, required=True, help="Позиция (1-5)")
    ap.add_argument("--side", type=str, default="pooled", choices=["radiant", "dire", "pooled"])
    ap.add_argument("--rank-group", type=str, default="high", choices=["low", "mid", "high"])
    ap.add_argument("--wide", type=Path, default=rd.DEFAULT_WIDE)
    ap.add_argument("--extras", type=Path, default=EXTRAS_PATH)
    args = ap.parse_args()

    # Включаем draft-режим (как при обучении)
    rd.WMODE = "draft"
    rd.KEEP_X_BANNED = False
    rd.USE_PRANKS = True

    print(f"Загружаю данные...")
    df = rd.load_wide(args.wide, args.extras)
    
    # Фильтр по рангам
    lo, hi = rd.RANK_GROUPS[args.rank_group]
    df = df[(df["rank_num"] >= lo) & (df["rank_num"] <= hi)].copy()
    
    sdata, common, all_heroes = rd.make_sdata(df)
    hero_id = args.hero_id
    pos = args.position
    target_col = int(np.searchsorted(all_heroes, hero_id))

    # Строим таблицу как при обучении
    if args.side == "pooled":
        tbl = rd.build_pooled_table(sdata, hero_id, pos, all_heroes, target_col, common)
    else:
        tbl = rd.build_side_table(sdata, args.side, hero_id, pos, all_heroes, target_col, common)

    T = tbl["T"]
    W = tbl["W"]
    treated = T == 1
    
    # Читаем CATE
    cate_path = Path(rd.DEFAULT_OUT) / f"rank_{args.rank_group}" / "cate" / f"cate_{hero_id}_{args.side}_pos{pos}.csv"
    if not cate_path.exists():
        raise SystemExit(f"Нет файла CATE: {cate_path}")
    
    cate_df = pd.read_csv(cate_path)
    if len(cate_df) != treated.sum():
        raise SystemExit(f"Размер CATE ({len(cate_df)}) не совпадает с treated ({treated.sum()}). "
                         f"Возможно, данные изменились после обучения.")
    
    y_cate = cate_df["cate_win"].values
    W_treated = W[treated]
    
    print(f"Герой {hero_id}, pos{pos}, {args.side}, {args.rank_group}:")
    print(f"  treated строк: {len(y_cate):,}, фич в W: {W_treated.shape[1]}")
    print(f"  Средний CATE: {y_cate.mean():+.4f}")

    # 1. Обучаем дерево на W (ограничиваем глубину, чтобы не переобучиться)
    print("\nОбучаю дерево на W (depth=3)...")
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=500, random_state=42)
    tree.fit(W_treated, y_cate)
    
    print("Топ-5 фич по важности:")
    importances = tree.feature_importances_
    top_idx = np.argsort(importances)[::-1][:5]
    for i in top_idx:
        print(f"  Фича {i}: {importances[i]:.3f}")
        
    print("\nДерево:")
    print(export_text(tree, feature_names=[f"W_{i}" for i in range(W.shape[1])], max_depth=3))

    # 2. Считаем корреляции с "понятными" фичами
    # W = [A (nh-1), E (nh-1), B_sys (nh-1), B_dbl (nh-1), t_i, n_a, n_e, n_do, n_de, tp(5), prank(5?)]
    n_heroes = len(all_heroes) - 1
    offset = n_heroes * 4
    named_idx = {
        "pick_turn": offset + 0,
        "n_visible_ally": offset + 1,
        "n_visible_enemy": offset + 2,
        "n_dbl_own": offset + 3,
        "n_dbl_enemy": offset + 4,
    }
    # Проверяем has_pr через ex, а не sd
    ex = sdata[args.side].ex if args.side != "pooled" else sdata["radiant"].ex
    if rd.USE_PRANKS and ex is not None and getattr(ex, "has_pr", False):
        named_idx["rank_self"] = offset + 10
        named_idx["rank_ally_mean"] = offset + 11
        named_idx["rank_enemy_mean"] = offset + 12
        named_idx["rank_diff"] = offset + 13
    
    print("\nКорреляция CATE с понятными фичами:")
    for name, idx in named_idx.items():
        if idx < W_treated.shape[1]:
            corr = np.corrcoef(W_treated[:, idx], y_cate)[0, 1]
            print(f"  {name:20s}: {corr:+.3f}")

if __name__ == "__main__":
    main()