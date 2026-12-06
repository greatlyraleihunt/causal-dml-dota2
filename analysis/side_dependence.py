# check_side_dependence.py
#
# Сравнивает эффект героя на Radiant и Dire.
# Работает с новым run_dml.py (папка result_slot).
#
# Использует:
#   - результаты раздельных прогонов (results_dml_radiant.csv, results_dml_dire.csv)
#   - результаты pooled-прогонов (results_dml_pooled.csv) с side_coef_* и side_p_*
#
# Главное отличие от старой версии:
#   - «зависимость от стороны» теперь проверяется через side_coef_win и side_p_win
#     (коэффициент при is_dire в pooled-модели), а не через сортировку по |diff|.
#   - side_p_win < 0.05 — статистически значимая разница между сторонами.
#
# Запуск:
#   python check_side_dependence.py

import pandas as pd
from pathlib import Path

from config import RESULTS_SLOT_DIR as RESULT_DIR

# ============================================================
# 1. Загружаем раздельные прогоны (radiant / dire)
# ============================================================
r_path = RESULT_DIR / "results_dml_radiant.csv"
d_path = RESULT_DIR / "results_dml_dire.csv"

if not r_path.exists() or not d_path.exists():
    raise SystemExit(
        f"Нет файлов {r_path} или {d_path}.\n"
        f"Сначала запусти: python run_dml.py <hero> --mode side"
    )

r = pd.read_csv(r_path)
d = pd.read_csv(d_path)
print(f"Radiant rows: {len(r)}")
print(f"Dire rows:    {len(d)}")

if "ate_win" not in r.columns or "ate_win" not in d.columns:
    raise SystemExit("В результатах нет колонки ate_win. Проверь run_dml.py.")

m = r.merge(d, on=["hero_id", "position"], suffixes=("_r", "_d"))
print(f"Merged rows:  {len(m)}")

if len(m) == 0:
    raise SystemExit("Нет общих пар (hero_id, position) между Radiant и Dire")

# ============================================================
# 2. Считаем разницу (для справки)
# ============================================================
m["diff_win"] = m["ate_win_r"] - m["ate_win_d"]
m["diff_duration"] = m["ate_duration_r"] - m["ate_duration_d"]
m["diff_is_long"] = m["ate_is_long_r"] - m["ate_is_long_d"]
m["diff_imp_self"] = m["ate_imp_self_r"] - m["ate_imp_self_d"]

# ============================================================
# 3. Подтягиваем pooled (там честный тест: side_coef + p-value)
# ============================================================
p_path = RESULT_DIR / "results_dml_pooled.csv"
has_pooled = p_path.exists()

if has_pooled:
    p = pd.read_csv(p_path)
    print(f"Pooled rows:  {len(p)}")

    # нужные колонки из pooled
    keep = ["hero_id", "position"]
    side_cols = [c for c in p.columns if c.startswith("side_coef_") or c.startswith("side_p_")]
    keep += side_cols

    p_small = p[keep].copy()
    m = m.merge(p_small, on=["hero_id", "position"], how="left")
else:
    print("Pooled результатов нет (--mode pooled не запускался).")
    print("Зависимость от стороны будет показана только через |diff|, без p-value.")

# ============================================================
# 4. Определяем «зависимость» — если есть pooled, по p-value
# ============================================================
if has_pooled and "side_p_win" in m.columns:
    m["is_dependent"] = m["side_p_win"] < 0.05
    m["abs_diff_win"] = m["diff_win"].abs()

    # сортируем: сначала значимые (по возрастанию p), потом остальные по |diff|
    m_sorted = m.sort_values(
        by=["is_dependent", "side_p_win", "abs_diff_win"],
        ascending=[False, True, False],
    ).reset_index(drop=True)
else:
    m["is_dependent"] = False
    m["abs_diff_win"] = m["diff_win"].abs()
    m_sorted = m.sort_values("abs_diff_win", ascending=False).reset_index(drop=True)

# ============================================================
# 5. Вывод: зависимые от стороны
# ============================================================
n = len(m_sorted)
n_show = min(5, n) if n >= 1 else 0

base_cols = ["hero_name_r", "position", "ate_win_r", "ate_win_d", "diff_win"]
if has_pooled and "side_coef_win" in m.columns:
    base_cols += ["side_coef_win", "side_p_win"]

print("\n" + "=" * 78)
print(f"  ТОП-{n_show} ГЕРОЕВ, ЗАВИСИМЫХ ОТ СТОРОНЫ")
if has_pooled:
    print("  (сначала side_p_win < 0.05 — статистически значимые)")
print("=" * 78)
print(m_sorted[base_cols].head(n_show).to_string(index=False))

# ============================================================
# 6. Вывод: независимые от стороны
# ============================================================
if n >= 2:
    if has_pooled and "side_p_win" in m.columns:
        indep = m_sorted[~m_sorted["is_dependent"]].sort_values("abs_diff_win")
        indep = indep.head(n_show)
        print("\n" + "=" * 78)
        print(f"  ТОП-{len(indep)} ГЕРОЕВ, НЕЗАВИСИМЫХ ОТ СТОРОНЫ")
        print("  (side_p_win >= 0.05, отсортированы по |diff_win|)")
        print("=" * 78)
        print(indep[base_cols].to_string(index=False))
    else:
        bottom = m_sorted.tail(n_show)
        print("\n" + "=" * 78)
        print(f"  ТОП-{n_show} ГЕРОЕВ, НЕЗАВИСИМЫХ ОТ СТОРОНЫ (|diff_win| минимальный)")
        print("=" * 78)
        print(bottom[base_cols].to_string(index=False))

# ============================================================
# 7. Сводка
# ============================================================
print("\n" + "=" * 78)
print("  СВОДКА")
print("=" * 78)
print(f"Всего пар (герой, позиция): {n}")
print(f"Средний |diff_win|:  {m['abs_diff_win'].mean():.4f}")
print(f"Максимальный |diff_win|: {m['abs_diff_win'].max():.4f}")
print(f"Минимальный |diff_win|:  {m['abs_diff_win'].min():.4f}")

if has_pooled and "side_p_win" in m.columns:
    n_dep = int(m["is_dependent"].sum())
    print(f"\nЗначимо зависят от стороны (side_p_win < 0.05): {n_dep} из {n}")
    if n_dep > 0:
        print("  Это те пары, где разница между Radiant и Dire не случайна.")

# ============================================================
# 8. Сводка по позициям
# ============================================================
if n >= 4:
    print("\n" + "=" * 78)
    print("  СРЕДНИЙ |diff_win| ПО ПОЗИЦИЯМ")
    print("=" * 78)
    by_pos = (
        m.groupby("position")["abs_diff_win"]
        .agg(["count", "mean", "max"])
        .reset_index()
    )
    if has_pooled and "side_p_win" in m.columns:
        by_pos["n_significant"] = (
            m[m["is_dependent"]].groupby("position").size().reindex(by_pos["position"]).fillna(0).astype(int).values
        )
    print(by_pos.to_string(index=False))

# ============================================================
# 9. Сохраняем
# ============================================================
out = RESULT_DIR / "side_dependence.csv"
m_sorted.to_csv(out, index=False)
print(f"\nСохранено: {out}")