import pandas as pd
import numpy as np
from pathlib import Path

from config import ROOT as DML_DIR, WIDE_PATH as WIDE_CSV, SHORT_MAX, MID_MAX

RESULT_DIR = DML_DIR / "result_draft"

def load_dml(side):
    path = RESULT_DIR / f"results_dml_{side}.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    # Оставляем только нужные колонки для сводки
    cols = ["hero_id", "hero_name", "position", "n_treated", 
            "ate_win", "ate_duration", "ate_short", "ate_mid", "ate_long",
            "ate_imp_self"]
    cols = [c for c in cols if c in df.columns]
    df = df[cols]
    df["side"] = side
    return df

def compute_winrate_stats(wide_df, hero_id, position):
    """Считает наивный винрейт и долю побед по стадиям для героя на позиции."""
    wins = 0
    total = 0
    wins_short = 0
    wins_mid = 0
    wins_long = 0
    total_short = 0
    total_mid = 0
    total_long = 0

    for side in ("radiant", "dire"):
        for i in range(1, 6):
            mask = (wide_df[f"{side}_hero_{i}"] == hero_id) & (wide_df[f"{side}_pos_{i}"] == position)
            if not mask.any():
                continue
            
            # Результат матча с точки зрения этой стороны
            if side == "radiant":
                side_win = wide_df.loc[mask, "radiant_win"]
            else:
                side_win = 1 - wide_df.loc[mask, "radiant_win"]
            
            duration = wide_df.loc[mask, "duration"]
            
            wins += side_win.sum()
            total += mask.sum()
            
            # Стадии
            is_short = duration < SHORT_MAX
            is_mid = (duration >= SHORT_MAX) & (duration < MID_MAX)
            is_long = duration >= MID_MAX
            
            wins_short += side_win[is_short].sum()
            wins_mid += side_win[is_mid].sum()
            wins_long += side_win[is_long].sum()
            
            total_short += is_short.sum()
            total_mid += is_mid.sum()
            total_long += is_long.sum()

    if total == 0:
        return None

    return {
        "winrate": wins / total if total else np.nan,
        "winrate_short": wins_short / total_short if total_short else np.nan,
        "winrate_mid": wins_mid / total_mid if total_mid else np.nan,
        "winrate_long": wins_long / total_long if total_long else np.nan,
        "pct_short": total_short / total if total else np.nan,
        "pct_mid": total_mid / total if total else np.nan,
        "pct_long": total_long / total if total else np.nan,
        "total_games": total,
    }

def main():
    print("Загружаю данные...")
    if not WIDE_CSV.exists():
        raise SystemExit(f"Не найден файл: {WIDE_CSV}")
    wide = pd.read_csv(WIDE_CSV)

    # Загружаем DML (pooled, radiant, dire)
    df_pooled = load_dml("pooled")
    df_rad = load_dml("radiant")
    df_dir = load_dml("dire")

    if df_pooled.empty:
        raise SystemExit("Нет результатов pooled. Сначала запусти run_dml.py")

    # Берем базовые ATE из pooled
    base = df_pooled[["hero_id", "hero_name", "position", "n_treated", "ate_win", "ate_duration", "ate_short", "ate_mid", "ate_long"]].copy()

    # Добавляем ATE по сторонам
    if not df_rad.empty:
        base = base.merge(df_rad[["hero_id", "position", "ate_win"]].rename(columns={"ate_win": "ate_win_radiant"}), on=["hero_id", "position"], how="left")
    if not df_dir.empty:
        base = base.merge(df_dir[["hero_id", "position", "ate_win"]].rename(columns={"ate_win": "ate_win_dire"}), on=["hero_id", "position"], how="left")

    # Считаем наивный винрейт и стадии
    print("Считаю наивный винрейт и стадии (может занять пару минут)...")
    rows = []
    for _, row in base.iterrows():
        stats = compute_winrate_stats(wide, row["hero_id"], row["position"])
        if stats:
            row_dict = row.to_dict()
            row_dict.update(stats)
            rows.append(row_dict)

    summary = pd.DataFrame(rows)

    # --- СЧИТАЕМ РАЗНИЦУ МЕЖДУ НАИВНЫМ ВИНРЕЙТОМ И ATE ---
    # Наивный эффект = винрейт - 50%. ATE = причинный эффект.
    # Разница показывает, насколько DML изменил оценку.
    if "winrate" in summary.columns and "ate_win" in summary.columns:
        summary["diff_win"] = summary["winrate"] - 0.5 - summary["ate_win"]
    
    if "winrate_short" in summary.columns and "ate_short" in summary.columns:
        summary["diff_short"] = summary["winrate_short"] - 0.5 - summary["ate_short"]
    
    if "winrate_mid" in summary.columns and "ate_mid" in summary.columns:
        summary["diff_mid"] = summary["winrate_mid"] - 0.5 - summary["ate_mid"]
    
    if "winrate_long" in summary.columns and "ate_long" in summary.columns:
        summary["diff_long"] = summary["winrate_long"] - 0.5 - summary["ate_long"]

    # Приводим к нужному порядку колонок
    cols_order = [
        "hero_name", "position", "side", 
        "n_treated", "total_games",
        "winrate", "ate_win", 
        "pct_short", "winrate_short", "ate_short",
        "pct_mid", "winrate_mid", "ate_mid",
        "pct_long", "winrate_long", "ate_long",
        "ate_duration",
        "ate_win_radiant", "ate_win_dire",
        # Новые колонки с разницей
        "diff_win", "diff_short", "diff_mid", "diff_long"
    ]
    # Добавляем только те колонки, которые реально есть
    cols_order = [c for c in cols_order if c in summary.columns]
    summary = summary[cols_order]

    # Округляем проценты для читаемости
    percent_cols = [c for c in summary.columns if c.startswith(("winrate", "pct_", "ate_", "diff_"))]
    for c in percent_cols:
        if c in summary.columns:
            summary[c] = summary[c].round(4)

    # Сортируем по силе эффекта (сверху самые сильные)
    summary = summary.sort_values("ate_win", ascending=False)

    # Сохраняем
    out_path = RESULT_DIR / "summary_table.csv"
    summary.to_csv(out_path, index=False)
    print(f"\n✅ Сохранено: {out_path}")
    print(f"Всего строк: {len(summary)}")

    # Печатаем топ-10 для проверки
    print("\nТоп-10 героев по ATE на победу:")
    print(summary.head(10).to_string(index=False))

if __name__ == "__main__":
    main()