# bh_adjust.py
#
# BH-поправка (Benjamini-Hochberg, FDR q=0.05) для результатов DML.
# Формат входа - ШИРОКИЙ: одна строка = один слот (герой x позиция),
# исходы - колонки ate_<name>, se_<name>, ...
#
# Семейства (по умолчанию): каждый исход - отдельное семейство.
#   Все слоты внутри колонки q_win образуют одно семейство, q_short - другое, и т.д.
#   --family all: все исходы одним семейством (жёстче, для сравнения).
# Тесты стороны (side_p_<name>, только pooled) - отдельные семейства по исходам.
#
# p-value: p = 2*(1 - Ф(|ATE/SE|)) - та же нормальная аппроксимация, что и у CI в econml.
#
# Дедупликация: результаты пишутся через save_append, и если один слот считался
# в разных конфигурациях, в файле могут лежать несколько версий строки. По умолчанию
# берётся ПОСЛЕДНЯЯ версия (ключ: hero_id + side + position). Отключается --no-dedup.
#
# Диагностика: по каждой метрике печатается min |z| = |ATE/SE| и число слотов с
# |z| < 1.96. Свойство BH: q >= p, поэтому «100% выжило» означает «все p < alpha».
# Если при этом есть слоты с |z| < 1.96 - что-то не так с p, скрипт предупредит.
#
# Запуск (из папки DML):
#   python bh_adjust.py                          # все result_draft и result_slot
#   python bh_adjust.py --dir result_draft/rank_high
#   python bh_adjust.py --alpha 0.10
#   python bh_adjust.py --out-path               # писать прямо в исходные файлы
#   python bh_adjust.py --no-dedup               # не дедуплицировать
#
# Результат: колонки p_<name>, q_<name>, sig_<name> (+ side_q_/side_sig_ для pooled).

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

OUTCOMES = ["win", "short", "mid", "long", "is_long", "duration",
            "imp_ally_mean", "imp_self"]

KEY_CANDIDATES = ["hero_id", "hero", "hero_name", "side", "position", "pos", "mode"]
KEY_COLS = ["hero_id", "side", "position"]   # приоритетный ключ дедупликации


def p_from_z(z):
    """Двустороннее p для нормальной статистики z."""
    return math.erfc(abs(z) / math.sqrt(2.0))


def bh_qvalues(p):
    """BH-скорректированные p (q-values). NaN на входе -> NaN на выходе.
    ВАЖНО: запись в q идёт через целочисленные индексы idx[order], а не через
    булеву маску - q[ok][order] = ... модифицировал бы копию, а не массив."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    idx = np.flatnonzero(np.isfinite(p))
    if len(idx) == 0:
        return q
    p_ok = p[idx]
    order = np.argsort(p_ok)
    ranks = np.arange(1, len(p_ok) + 1)
    q_ok = p_ok[order] * len(p_ok) / ranks
    q_ok = np.minimum.accumulate(q_ok[::-1])[::-1]  # монотонность с конца
    q_ok = np.minimum(q_ok, 1.0)
    q[idx[order]] = q_ok
    return q


def dedup(df):
    """Оставляет последнюю версию каждого слота. Возвращает (df, число удалённых)."""
    keys = [c for c in KEY_COLS if c in df.columns]
    if not keys:
        return df, 0
    before = len(df)
    df = df.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)
    return df, before - len(df)


def compute_p(df, outcome):
    """(p, маска валидных) для исхода: p = 2*(1 - Ф(|ATE/SE|)); None, если нет колонок."""
    ate_col, se_col = f"ate_{outcome}", f"se_{outcome}"
    if ate_col not in df.columns or se_col not in df.columns:
        return None
    ate = df[ate_col].astype(float).to_numpy()
    se = df[se_col].astype(float).to_numpy()
    ok = np.isfinite(ate) & np.isfinite(se) & (se > 0)
    p = np.full(len(df), np.nan)
    for i in np.flatnonzero(ok):
        p[i] = p_from_z(ate[i] / se[i])
    return p, ok


def process_file(path, alpha, family_all, rewrite, do_dedup):
    df = pd.read_csv(path)
    print(f"\n{'=' * 72}\n{path}  ({len(df)} строк)\n{'=' * 72}")
    if len(df) == 0:
        print("  пустой файл, пропускаю")
        return

    if do_dedup:
        df, n_dup = dedup(df)
        if n_dup:
            print(f"  дедупликация: удалено {n_dup} дублирующихся строк "
                  f"(ключ {KEY_COLS}, осталась последняя версия)")

    stacked = []   # (outcome, idx, p) для режима all
    families = {}  # outcome -> (n_tests, n_sig)
    z_stats = {}   # outcome -> (min |z|, n |z|<1.96)
    for outcome in OUTCOMES:
        res = compute_p(df, outcome)
        if res is None:
            continue
        p, ok = res
        df[f"p_{outcome}"] = p
        idx = np.flatnonzero(np.isfinite(p))
        stacked.append((outcome, idx, p[idx]))
        if ok.any():
            z = (df.loc[ok, f"ate_{outcome}"] / df.loc[ok, f"se_{outcome}"]).abs()
            z_stats[outcome] = (float(z.min()), int((z < 1.96).sum()))

    if not stacked:
        print("  ни одной узнанной метрики (ate_*/se_*) - проверь имя файла")
        return

    if family_all:
        all_p = np.concatenate([p for _, idx, p in stacked if len(idx)])
        all_q = bh_qvalues(all_p)
        pos = 0
        for outcome, idx, _ in stacked:
            q = np.full(len(df), np.nan)
            q[idx] = all_q[pos:pos + len(idx)]
            pos += len(idx)
            df[f"q_{outcome}"] = q
            df[f"sig_{outcome}"] = (q < alpha) & np.isfinite(q)
            families[outcome] = len(idx), int(df[f"sig_{outcome}"].sum())
    else:
        for outcome, idx, p in stacked:
            q = bh_qvalues(p)
            df[f"q_{outcome}"] = q
            df[f"sig_{outcome}"] = (q < alpha) & np.isfinite(q)
            families[outcome] = len(idx), int(df[f"sig_{outcome}"].sum())

    # --- сводка выживших ---
    print(f"\n  Выжившие после BH (q < {alpha}):")
    print(f"  {'метрика':<20}{'тестов':>8}{'выжило':>8}{'доля':>8}")
    for outcome, (n_tests, n_sig) in families.items():
        share = f"{n_sig / n_tests:.0%}" if n_tests else "-"
        print(f"  {outcome:<20}{n_tests:>8}{n_sig:>8}{share:>8}")

    # --- диагностика |z| ---
    print(f"\n  Диагностика |ATE/SE| (проверка честности значимости):")
    print(f"  {'метрика':<20}{'min |z|':>8}{'|z|<1.96':>10}")
    for outcome, (mn, n_lo) in z_stats.items():
        print(f"  {outcome:<20}{mn:>8.2f}{n_lo:>10}")
    anomalous = [o for o, (mn, n_lo) in z_stats.items()
                 if n_lo > 0 and families[o][0] and families[o][1] == families[o][0]]
    if anomalous:
        print(f"\n  ВНИМАНИЕ: {', '.join(anomalous)} - 100% выживших, но есть слоты с |z| < 1.96.")
        print("  По свойству BH q >= p, такое сочетание аномально - проверь состав файла.")
    full_survive = [o for o, (n_t, n_s) in families.items() if n_t and n_s == n_t
                    and o not in anomalous]
    if full_survive:
        print(f"\n  Замечание: {', '.join(full_survive)} - выжили все слоты. При больших")
        print(f"  выборках и сильных эффектах это легитимно (все p < {alpha}).")

    # --- тесты стороны (только pooled): p уже посчитан econml ---
    side_report = []
    for outcome in OUTCOMES:
        sp_col = f"side_p_{outcome}"
        if sp_col not in df.columns:
            continue
        sp = df[sp_col].astype(float).to_numpy()
        q = bh_qvalues(sp)
        df[f"side_q_{outcome}"] = q
        df[f"side_sig_{outcome}"] = (q < alpha) & np.isfinite(q)
        side_report.append((f"side({outcome})", int(np.isfinite(sp).sum()),
                            int(df[f"side_sig_{outcome}"].sum())))
    if side_report:
        print(f"\n  Тесты стороны (dire-radiant), выжившие после BH:")
        for name, n_tests, n_sig in side_report:
            share = f"{n_sig / n_tests:.0%}" if n_tests else "-"
            print(f"  {name:<20}{n_tests:>8}{n_sig:>8}{share:>8}")

    # --- таблица выживших слотов по win/стадиям ---
    sig_cols = [f"sig_{o}" for o in ("win", "short", "mid", "long") if f"sig_{o}" in df.columns]
    if sig_cols:
        mask = df[sig_cols].any(axis=1)
        if mask.any():
            cols_show = [c for c in KEY_CANDIDATES if c in df.columns]
            for o in ("win", "short", "mid", "long"):
                if f"sig_{o}" in df.columns:
                    cols_show += [f"ate_{o}", f"q_{o}"]
            cols_show = [c for c in cols_show if c in df.columns]
            print(f"\n  Слотов с хотя бы одной выжившей метрикой (win/стадии): {int(mask.sum())}")
            with pd.option_context("display.max_rows", None, "display.width", 250,
                                   "display.max_columns", None):
                print(df.loc[mask, cols_show].to_string(index=False))

    if rewrite:
        df.to_csv(path, index=False)
        print(f"\n  сохранено: {path}")
    else:
        out = path.with_name(path.stem + "_bh.csv")
        df.to_csv(out, index=False)
        print(f"\n  сохранено (копия): {out}")


def main():
    ap = argparse.ArgumentParser(description="BH-поправка для результатов DML")
    ap.add_argument("--dir", type=Path, default=None,
                    help="папка с результатами (по умолчанию result_draft и result_slot)")
    ap.add_argument("--alpha", type=float, default=0.05, help="уровень FDR")
    ap.add_argument("--family", choices=["outcome", "all"], default="outcome",
                    help="outcome - семейство на каждый исход; all - все тесты одним семейством")
    ap.add_argument("--out-path", action="store_true",
                    help="записать q-колонки прямо в исходный файл (иначе *_bh.csv)")
    ap.add_argument("--no-dedup", action="store_true",
                    help="не удалять дублирующиеся слоты")
    args = ap.parse_args()

    base = Path(__file__).resolve().parent.parent  # корень репозитория
    dirs = [args.dir] if args.dir else [base / "result_draft", base / "result_slot"]
    files = sorted({f for d in dirs if d.exists() for f in d.rglob("results_dml_*.csv")})
    if not files:
        raise SystemExit("Файлы results_dml_*.csv не найдены")
    print(f"Файлов: {len(files)}, alpha (FDR) = {args.alpha}, семейства: "
          f"{'все вместе' if args.family == 'all' else 'отдельно по исходам'}")
    for f in files:
        process_file(f, args.alpha, args.family == "all",
                     rewrite=not args.out_path, do_dedup=not args.no_dedup)


if __name__ == "__main__":
    main()

