# check_stability.py
#
# Проверка устойчивости DML-оценки к классу nuisance-моделей.
#
# Идея. DML ортогонален: ATE не должен сильно зависеть от того, ЧЕМ вычищаются
# Y и T. Скрипт прогоняет один и тот же слот (герой x позиция) несколько раз,
# подменяя nuisance-модели, и печатает таблицу ATE / SE / CI по вариантам.
#
#   catboost - базовый вариант (как в run_dml.py), точка отсчёта
#   logit    - LogisticRegression/Ridge - классика частичного высекания
#   rf       - RandomForest (Y и T)
#   histgb   - HistGradientBoosting (Y и T) - быстрый бустинг без CatBoost
#
# Запуск (из папки DML):
#   python check_stability.py 26 --positions 4 5
#   python check_stability.py 26 14 --positions 4 5 --mode pooled
#   python check_stability.py 26 --variants catboost logit
#   python check_stability.py 26 --fast
#
# Как читать результат:
#   - ATE по вариантам в пределах CI друг друга -> вывод устойчив к классу
#     nuisance-моделей, в статью можно писать «оценка устойчива».
#   - Разброс больше половины ширины CI -> копать: либо плохое перекрытие
#     (смотри se_inflation в выводе run_dml), либо модель Y/T недообучена.
#     Выбирать «вариант, который меньше скачет» НЕЛЬЗЯ - это подгонка.
#
# Механика. run_dml импортируется как модуль; на время прогона подменяются его
# имена CatBoostClassifier / CatBoostRegressor (и атрибуты модуля catboost на
# случай внутренних импортов), затем вызывается run_dml.main() с аргументами.
# Существующие файлы результатов на время прогона убираются в бэкап и
# возвращаются на место, свежие копируются в DML/stability_variants/.

import argparse
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

from dml import run_dml

DML_DIR = run_dml.DML_DIR
OUT_DIR = DML_DIR / "stability_variants"
RESULT_DIRS = (DML_DIR / "result_draft", DML_DIR / "result_slot")

# ключи, которые CatBoost-модели получают из run_dml, а sklearn-модели не понимают
CATBOOST_KEYS = ("depth", "iterations", "learning_rate", "verbose", "random_seed",
                 "loss_function", "eval_metric", "thread_count", "allow_writing_files",
                 "l2_leaf_reg", "border_count", "bootstrap_type", "od_type", "od_wait",
                 "custom_metric", "boosting_type")

from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _strip(kw):
    for k in CATBOOST_KEYS:
        kw.pop(k, None)
    return kw


class SkClf:
    """Обёртка над sklearn-классификатором с интерфейсом CatBoost."""
    def __init__(self, factory, **kw):
        _strip(kw)
        self._m = factory()
    def fit(self, X, y, **kw):
        self._m.fit(X, y, **kw)
        return self
    def predict(self, X):
        return self._m.predict(X)
    def predict_proba(self, X):
        return self._m.predict_proba(X)
    @property
    def classes_(self):
        return self._m.classes_


class SkReg:
    """Обёртка над sklearn-регрессором с интерфейсом CatBoost."""
    def __init__(self, factory, **kw):
        _strip(kw)
        self._m = factory()
    def fit(self, X, y, **kw):
        self._m.fit(X, y, **kw)
        return self
    def predict(self, X):
        return self._m.predict(X)


def make_factories(variant):
    """Возвращает (фабрику классификатора, фабрику регрессора). None = не патчить."""
    n_jobs = getattr(run_dml, "N_JOBS", -1)
    if variant == "catboost":
        return None, None
    if variant == "logit":
        # намеренно «слабые» модели: линейные. Это стресс-тест, а не кандидат на замену.
        clf = lambda **kw: SkClf(lambda: Pipeline(
            [("sc", StandardScaler()), ("m", LogisticRegression(max_iter=2000))]))
        reg = lambda **kw: SkReg(lambda: Pipeline(
            [("sc", StandardScaler()), ("m", Ridge(alpha=1.0))]))
    elif variant == "rf":
        clf = lambda **kw: SkClf(lambda: RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, n_jobs=n_jobs, random_state=0))
        reg = lambda **kw: SkReg(lambda: RandomForestRegressor(
            n_estimators=300, min_samples_leaf=20, n_jobs=n_jobs, random_state=0))
    elif variant == "histgb":
        clf = lambda **kw: SkClf(lambda: HistGradientBoostingClassifier(
            max_iter=300, random_state=0))
        reg = lambda **kw: SkReg(lambda: HistGradientBoostingRegressor(
            max_iter=300, random_state=0))
    else:
        raise ValueError(f"Неизвестный вариант: {variant}")
    return clf, reg


def apply_patch(clf_f, reg_f):
    saved = {"dml": {}, "cb": None}
    for name, f in (("CatBoostClassifier", clf_f), ("CatBoostRegressor", reg_f)):
        if f is not None and hasattr(run_dml, name):
            saved["dml"][name] = getattr(run_dml, name)
            setattr(run_dml, name, f)
    cb = sys.modules.get("catboost")
    if cb is not None:
        saved["cb"] = {n: getattr(cb, n, None)
                       for n in ("CatBoostClassifier", "CatBoostRegressor") if hasattr(cb, n)}
        for name, f in (("CatBoostClassifier", clf_f), ("CatBoostRegressor", reg_f)):
            if f is not None and hasattr(cb, name):
                setattr(cb, name, f)
    return saved


def undo_patch(saved):
    for name, obj in saved["dml"].items():
        setattr(run_dml, name, obj)
    if saved["cb"] is not None:
        cb = sys.modules.get("catboost")
        for name, obj in saved["cb"].items():
            if obj is not None and cb is not None:
                setattr(cb, name, obj)


def run_variant(variant, run_args):
    OUT_DIR.mkdir(exist_ok=True)
    clf_f, reg_f = make_factories(variant)
    saved = apply_patch(clf_f, reg_f)

    # прячем существующие результаты, чтобы варианты не смешались через save_append
    moved = []
    for d in RESULT_DIRS:
        if d.exists():
            for f in d.glob("*.csv"):
                bak = f.with_suffix(f.suffix + ".bak_stability")
                f.rename(bak)
                moved.append((bak, f))

    t0 = time.time()
    try:
        sys.argv = ["run_dml.py"] + list(run_args)
        if hasattr(run_dml, "main"):
            run_dml.main()
        else:
            print("  ВНИМАНИЕ: в run_dml нет main() - вызови прогоны вручную и "
                  "скопируй результаты в stability_variants/ с префиксом варианта.")
            return {}
    finally:
        undo_patch(saved)

    # забираем свежие файлы и чистим, чтобы следующий вариант начинал с нуля
    out_files = {}
    for d in RESULT_DIRS:
        if not d.exists():
            continue
        for f in d.glob("*.csv"):
            dst = OUT_DIR / f"{variant}__{f.name}"
            shutil.copy2(f, dst)
            out_files[f.name] = dst
            f.unlink()
    for bak, orig in moved:          # возвращаем чужие результаты на место
        bak.rename(orig)

    print(f"  [{variant}] готово за {time.time() - t0:.0f} c")
    return out_files


def compare(all_out):
    KEY_NAMES = {"hero_id", "hero", "hero_name", "position", "pos",
                 "outcome", "target", "mode", "side", "wmode"}
    METRICS = ("ate", "se", "ci_lo", "ci_hi", "pvalue", "se_inflation_win")

    per_file = {}
    for variant, files in all_out.items():
        for fname, path in files.items():
            df = pd.read_csv(path)
            df["variant"] = variant
            per_file.setdefault(fname, []).append(df)

    for fname, dfs in sorted(per_file.items()):
        if len(dfs) < 2:
            print(f"\n{fname}: меньше двух вариантов - сравнение бессмысленно")
            continue
        big = pd.concat(dfs, ignore_index=True)
        keys = [c for c in big.columns if c in KEY_NAMES]
        metrics = [c for c in big.columns if c in METRICS]
        if not metrics:
            print(f"\n{fname}: не нашёл колонок с метриками, колонки: {list(big.columns)}")
            continue

        print(f"\n=== {fname}: ATE по вариантам ===")
        if keys:
            piv = big.pivot_table(index=keys, columns="variant", values="ate", aggfunc="first")
            print(piv.to_string())

        # вердикт по каждой строке
        rows = []
        for k, sub in big.groupby(keys) if keys else big.groupby(lambda x: 0):
            if len(sub) < 2:
                continue
            ate = sub["ate"].astype(float)
            spread = ate.max() - ate.min()
            w = np.nan
            if {"ci_lo", "ci_hi"} <= set(sub.columns):
                w = (sub["ci_hi"].astype(float) - sub["ci_lo"].astype(float)).mean()
            zero_all = False
            if {"ci_lo", "ci_hi"} <= set(sub.columns):
                zero_all = ((sub["ci_lo"] <= 0) & (sub["ci_hi"] >= 0)).all()
            if zero_all:
                verdict = "незначим во всех вариантах"
            elif np.isfinite(w) and spread <= 0.5 * w:
                verdict = "СТАБИЛЕН"
            else:
                verdict = "ПРОВЕРИТЬ"
            row = dict(zip(keys, k if keys else ["all"]))
            row.update({"spread": round(spread, 5),
                        "mean_ci_width": round(w, 5) if np.isfinite(w) else np.nan,
                        "verdict": verdict})
            rows.append(row)
        verdict_df = pd.DataFrame(rows)
        print("\n" + verdict_df.to_string(index=False))
        out_csv = OUT_DIR / f"summary__{fname}"
        verdict_df.to_csv(out_csv, index=False)
        print(f"\n  Сводка: {out_csv}")


def main():
    ap = argparse.ArgumentParser(description="Устойчивость ATE к классу nuisance-моделей")
    ap.add_argument("heroes", nargs="+", type=int, help="ID героев (как в run_dml.py)")
    ap.add_argument("--positions", nargs="+", type=int, default=None)
    ap.add_argument("--mode", default=None, choices=["side", "pooled"])
    ap.add_argument("--w", default=None, choices=["draft", "full"])
    ap.add_argument("--variants", nargs="+", default=["catboost", "logit"],
                    choices=["catboost", "logit", "rf", "histgb"])
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()

    run_args = [str(h) for h in args.heroes]
    if args.positions:
        run_args += ["--positions"] + [str(p) for p in args.positions]
    if args.mode:
        run_args += ["--mode", args.mode]
    if args.w:
        run_args += ["--w", args.w]
    if args.fast:
        run_args.append("--fast")

    all_out = {}
    for variant in args.variants:
        print(f"\n=== Вариант nuisance-моделей: {variant} ===")
        all_out[variant] = run_variant(variant, run_args)

    print("\n" + "=" * 60)
    print("СРАВНЕНИЕ ВАРИАНТОВ")
    print("=" * 60)
    compare(all_out)


if __name__ == "__main__":
    main()
