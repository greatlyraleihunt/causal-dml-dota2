import pandas as pd
import numpy as np
import statsmodels.api as sm
from pathlib import Path

from config import WIDE_PATH as WIDE_CSV
MIN_ROWS = 500


def chow_f_stat(y, x, break_minutes):
    mask_before = x < break_minutes
    mask_after = x >= break_minutes
    if mask_before.sum() < MIN_ROWS or mask_after.sum() < MIN_ROWS:
        return 0.0
    try:
        X_full = sm.add_constant(x)
        rss_full = sm.OLS(y, X_full).fit().ssr
        X_b = sm.add_constant(x[mask_before])
        rss_b = sm.OLS(y[mask_before], X_b).fit().ssr
        X_a = sm.add_constant(x[mask_after])
        rss_a = sm.OLS(y[mask_after], X_a).fit().ssr
        rss_split = rss_b + rss_a
        k = 2
        n = len(y)
        numerator = (rss_full - rss_split) / k
        denominator = rss_split / (n - 2 * k)
        if denominator == 0:
            return 0.0
        return numerator / denominator
    except Exception:
        return 0.0


def find_breakpoints_for_rank(y, x, rank_name):
    """Ищет до 3 точек сдвига для одного ранга."""
    print(f"\n{'='*50}")
    print(f"РАНГ {rank_name} (n = {len(y):,})")
    print(f"{'='*50}")

    if len(y) < MIN_ROWS * 2:
        print("  Слишком мало данных, пропускаю.")
        return []

    # 1. Глобальная точка
    candidates = np.arange(15, 91, 1)
    best_bp, best_f = 0, 0
    for bp in candidates:
        f = chow_f_stat(y, x, bp)
        if f > best_f:
            best_f, best_bp = f, bp
    if best_bp == 0:
        print("  Глобальный слом не найден.")
        return []

    bp1 = best_bp
    print(f"  Глобальная точка: {bp1} мин (F = {best_f:.1f})")

    # 2. До глобальной
    mask = x < bp1
    if mask.sum() > MIN_ROWS * 2:
        y_b, x_b = y[mask], x[mask]
        candidates_b = np.arange(15, bp1 - 5, 1)
        best_bp2, best_f2 = 0, 0
        for bp in candidates_b:
            f = chow_f_stat(y_b, x_b, bp)
            if f > best_f2:
                best_f2, best_bp2 = f, bp
        if best_bp2 > 0:
            print(f"  Точка до {bp1}: {best_bp2} мин (F = {best_f2:.1f})")

    # 3. Внутри диапазона (если есть вторая точка)
    if 'best_bp2' in locals() and best_bp2 > 0:
        mask_mid = (x >= best_bp2) & (x < bp1)
        if mask_mid.sum() > MIN_ROWS * 2:
            y_mid, x_mid = y[mask_mid], x[mask_mid]
            candidates_mid = np.arange(best_bp2 + 5, bp1 - 5, 1)
            best_bp_mid, best_f_mid = 0, 0
            for bp in candidates_mid:
                f = chow_f_stat(y_mid, x_mid, bp)
                if f > best_f_mid:
                    best_f_mid, best_bp_mid = f, bp
            if best_bp_mid > 0:
                print(f"  Точка внутри {best_bp2}-{bp1}: {best_bp_mid} мин (F = {best_f_mid:.1f})")

    # 4. После глобальной
    mask_a = x >= bp1
    if mask_a.sum() > MIN_ROWS * 2:
        y_a, x_a = y[mask_a], x[mask_a]
        candidates_a = np.arange(bp1 + 5, 91, 1)
        best_bp3, best_f3 = 0, 0
        for bp in candidates_a:
            f = chow_f_stat(y_a, x_a, bp)
            if f > best_f3:
                best_f3, best_bp3 = f, bp
        if best_bp3 > 0:
            print(f"  Точка после {bp1}: {best_bp3} мин (F = {best_f3:.1f})")

    return [bp1]


def main():
    print(f"Загружаю {WIDE_CSV}...")
    df = pd.read_csv(WIDE_CSV)
    df = df[(df["duration"] > 0) & (df["radiant_win"].notna())].copy()
    print(f"Строк: {len(df):,}")

    # Проверяем, есть ли колонка rank_num
    if "rank_num" not in df.columns:
        print("ОШИБКА: нет колонки rank_num в датасете.")
        return

    ranks = sorted(df["rank_num"].dropna().unique())
    print(f"Найденные ранги: {ranks}")

    for rank in ranks:
        df_rank = df[df["rank_num"] == rank].copy()
        if len(df_rank) < MIN_ROWS * 2:
            print(f"\nРанг {int(rank)}: слишком мало данных ({len(df_rank):,}), пропускаю.")
            continue

        y = df_rank["radiant_win"].astype(float).to_numpy()
        x = (df_rank["duration"] / 60.0).to_numpy()

        print(f"\nРанг {int(rank)}: {len(df_rank):,} матчей, "
              f"медиана {np.median(x):.1f} мин, "
              f"диапазон {x.min():.1f}–{x.max():.1f} мин")

        find_breakpoints_for_rank(y, x, str(int(rank)))


if __name__ == "__main__":
    main()
