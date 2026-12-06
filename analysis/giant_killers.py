# find_giant_killers.py
#
# Проходит по всем CATE и ищет героев, чей эффект сильнее всего зависит
# от разницы в ранге (свой ранг - ранг врага).
#
# ВНИМАНИЕ: для восстановления rank_diff мы снова строим таблицу через run_dml,
# но делаем это один раз для всех CATE (или по одному герою, чтобы не сожрать память).
# Чтобы ускорить, мы ограничиваемся одной группой рангов (например, high).

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dml import run_dml as rd  # noqa: E402
from config import EXTRAS_PATH

warnings.filterwarnings("ignore")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank-group", type=str, default="high", choices=["low", "mid", "high"])
    ap.add_argument("--side", type=str, default="radiant", choices=["radiant", "dire", "pooled"])
    ap.add_argument("--top-k", type=int, default=5, help="сколько героев рисовать на итоговом графике")
    ap.add_argument("--wide", type=Path, default=rd.DEFAULT_WIDE)
    ap.add_argument("--extras", type=Path, default=EXTRAS_PATH)
    args = ap.parse_args()

    rd.WMODE = "draft"
    rd.KEEP_X_BANNED = False
    rd.USE_PRANKS = True

    print("Загружаю данные...")
    df = rd.load_wide(args.wide, args.extras)
    lo, hi = rd.RANK_GROUPS[args.rank_group]
    df = df[(df["rank_num"] >= lo) & (df["rank_num"] <= hi)].copy()
    sdata, common, all_heroes = rd.make_sdata(df)

    # Находим все файлы CATE для нужной группы и стороны
    cate_dir = Path(rd.DEFAULT_OUT) / f"rank_{args.rank_group}" / "cate"
    pattern = f"cate_*_{args.side}_pos*.csv"
    cate_files = list(cate_dir.glob(pattern))
    print(f"Найдено CATE-файлов: {len(cate_files)}")

    results = []
    plot_data = []  # для хранения (rank_diff, cate) по каждому герою

    for i, cate_path in enumerate(cate_files):
        # Парсим имя: cate_{hero_id}_{side}_pos{pos}.csv
        stem = cate_path.stem  # cate_26_radiant_pos5
        parts = stem.split("_")
        if len(parts) < 4:
            continue
        try:
            hero_id = int(parts[1])
            side = parts[2]
            pos = int(parts[3].replace("pos", ""))
        except (ValueError, IndexError):
            continue

        if side != args.side:
            continue

        # Строим таблицу для этого героя (только treated)
        try:
            target_col = int(np.searchsorted(all_heroes, hero_id))
            if args.side == "pooled":
                tbl = rd.build_pooled_table(sdata, hero_id, pos, all_heroes, target_col, common)
            else:
                tbl = rd.build_side_table(sdata, side, hero_id, pos, all_heroes, target_col, common)
            
            T = tbl["T"]
            treated = T == 1
            W_treated = tbl["W"][treated]
            
            # Восстанавливаем rank_diff
            n_heroes = len(all_heroes) - 1
            offset = n_heroes * 4
            rank_self = W_treated[:, offset + 10]
            rank_enemy_mean = W_treated[:, offset + 12]
            rank_diff = rank_self - rank_enemy_mean
            
            # Читаем CATE
            cate_df = pd.read_csv(cate_path)
            if len(cate_df) != treated.sum():
                # Пропускаем, если размеры не совпали (например, после фильтрации)
                continue
            
            y_cate = cate_df["cate_win"].values
            
            # Считаем корреляцию и наклон (линейная регрессия cate ~ rank_diff)
            corr = np.corrcoef(rank_diff, y_cate)[0, 1]
            # Чтобы не ловить выбросы, обрезаем rank_diff до [-4, +4] (в хвостах мало данных)
            mask = (rank_diff >= -4) & (rank_diff <= 4)
            if mask.sum() > 100:  # достаточно данных для оценки наклона
                slope = np.polyfit(rank_diff[mask], y_cate[mask], 1)[0]
            else:
                slope = np.nan

            results.append({
                "hero_id": hero_id,
                "side": side,
                "position": pos,
                "n_treated": len(y_cate),
                "mean_cate": y_cate.mean(),
                "corr_rank_diff": corr,
                "slope_rank_diff": slope,
            })
            
            # Сохраняем данные для графика (только для топ-героев потом)
            plot_data.append({
                "hero_id": hero_id, "side": side, "pos": pos,
                "rank_diff": rank_diff, "cate": y_cate
            })

            if (i + 1) % 20 == 0:
                print(f"  обработано {i+1} / {len(cate_files)}")

        except Exception as e:
            print(f"  ошибка для {cate_path.name}: {e}")
            continue

    df_res = pd.DataFrame(results)
    out_csv = rd.DML_DIR / f"giant_killers_summary_{args.rank_group}_{args.side}.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\nСводка сохранена: {out_csv} (строк: {len(df_res)})")

    # Ищем героев с самым сильным наклоном (положительным = герой для слабых,
    # отрицательным = герой требует преимущества)
    df_res = df_res.dropna(subset=["slope_rank_diff"])
    df_res = df_res[df_res["n_treated"] >= 500]  # фильтр по минимальному числу данных
    
    if len(df_res) == 0:
        print("Нет данных для построения графика (мало наблюдений).")
        return

    print("\nТоп-5 'Героев для слабых' (положительный наклон: играют лучше против сильных врагов):")
    top_giant = df_res.sort_values("slope_rank_diff", ascending=False).head(5)
    print(top_giant[["hero_id", "position", "mean_cate", "slope_rank_diff", "corr_rank_diff"]].to_string(index=False))

    print("\nТоп-5 'Героев для сильных' (отрицательный наклон: играют хуже против сильных врагов):")
    top_weak = df_res.sort_values("slope_rank_diff", ascending=True).head(5)
    print(top_weak[["hero_id", "position", "mean_cate", "slope_rank_diff", "corr_rank_diff"]].to_string(index=False))

    # --- Строим график для топ-K героев с самым сильным наклоном ---
    top_k = args.top_k
    top_heroes = pd.concat([top_giant.head(top_k//2), top_weak.head(top_k//2)])
    top_keys = set((row["hero_id"], row["position"]) for _, row in top_heroes.iterrows())

    fig, ax = plt.subplots(figsize=(12, 7))
    
    for data in plot_data:
        key = (data["hero_id"], data["pos"])
        if key not in top_keys:
            continue
        
        # Для графика бинним данные (чтобы не рисовать миллион точек)
        df_plot = pd.DataFrame({"rank_diff": data["rank_diff"], "cate": data["cate"]})
        df_plot["diff_bin"] = df_plot["rank_diff"].round().clip(-5, 5)
        agg = df_plot.groupby("diff_bin")["cate"].mean().reset_index()
        
        label = f"hero {data['hero_id']} p{data['pos']}"
        ax.plot(agg["diff_bin"], agg["cate"], marker="o", label=label, alpha=0.8)

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Разница рангов (свой - врага). <0 = враг сильнее")
    ax.set_ylabel("Средний CATE (эффект на win)")
    ax.set_title(f"Гигантские убийцы vs Герои для сильных (группа {args.rank_group})")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    
    out_png = rd.DML_DIR / f"giant_killers_plot_{args.rank_group}_{args.side}.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"\nГрафик сохранен: {out_png}")

if __name__ == "__main__":
    main()