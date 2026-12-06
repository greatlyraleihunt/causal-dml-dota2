# placebo_test.py
#
# Placebo-тест для run_dml.py (дизайн «слот»).
#
# Что проверяется. Мы подменяем настоящее T на фальшивое, у которого по построению нет
# эффекта, и смотрим, что делает оценщик. Тогда ATE/SE (z-оценка) должна вести себя как N(0,1):
#   - среднее z около 0     -> нет систематического смещения
#   - sd z около 1          -> SE честные (sd < 0.8 - SE завышены, sd > 1.25 - занижены)
#   - доля |z| > 1.96 ~ 5%  -> ложные «значимые» эффекты встречаются с ожидаемой частотой
#
# Две схемы фальшивого T (--scheme):
#   random  - полное перемешивание T. Рвёт связь T с W: проверяет только калибровку SE.
#   strata  - перемешивание внутри страт по оценке пропенсити e(W, X): связь T с W
#             сохраняется, эффекта на Y нет. Проверяет, не создаёт ли смещение сам дизайн
#             (дисбаланс составов, структурные зависимости T от W).
#   both    - обе схемы (по умолчанию).
#
# Вердикт относится к ОЦЕНЩИКУ, а не к эффекту героя. Настоящий ATE выводится отдельно
# (z_real, p_perm) просто для сравнения. Если у героя эффекта нет, это не «подозрительно».
#
# Запуск:
#   python placebo_test.py 26 --positions 5
#   python placebo_test.py 26 14 --mode both --n-placebo 100
#   python placebo_test.py 26 --fast --n-placebo 20      # быстрый прогон

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

from dml import run_dml as rd  # noqa: E402
from config import EXTRAS_PATH

SIDES = rd.SIDES
N_STRATA = 20
MIN_ROWS, MIN_TREATED = 500, 100
MIN_SUBSET, MIN_SUBSET_T = 500, 50


# ---------- оценка ----------
def fit_ate(X, W, T, Y, kind):
    est = rd._estimator(kind)          # через модуль, чтобы работал --fast
    est.fit(Y, T, X=X, W=W)
    eff = np.ravel(est.effect(X=X))
    ate = float(eff.mean())
    try:
        inf = est.ate_inference(X=X)
        se = float(np.ravel(inf.stderr_mean)[0])
    except Exception:
        se = float(eff.std() / np.sqrt(len(eff)))
    return ate, se


# ---------- фальшивое T ----------
def propensity_strata(X, W, T, n_strata=N_STRATA, seed=0):
    """Кросс-фитнутая оценка e(W,X) и разбиение на страты по квантилям."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import KFold, cross_val_predict
    Z = np.hstack([W, X]).astype(np.float32)
    clf = HistGradientBoostingClassifier(max_iter=100, random_state=seed)
    e = cross_val_predict(clf, Z, T, cv=KFold(3, shuffle=True, random_state=seed),
                          method="predict_proba")[:, 1]
    edges = np.unique(np.quantile(e, np.linspace(0, 1, n_strata + 1)[1:-1]))
    return np.searchsorted(edges, e), e


def permute_within(T, strata, rng):
    out = T.copy()
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        out[idx] = T[rng.permutation(idx)]
    return out


# ---------- калибровка ----------
def calibration(z):
    z = np.asarray(z, float)
    n = len(z)
    mean_z, sd_z = float(z.mean()), float(z.std(ddof=1))
    se_mean = sd_z / np.sqrt(n)
    frac = float((np.abs(z) > 1.96).mean())
    problems = []
    if abs(mean_z) > 3 * se_mean and abs(mean_z) > 0.3:
        problems.append(f"смещение: mean z = {mean_z:+.2f}")
    if sd_z < 0.8:
        problems.append(f"SE завышены (sd z = {sd_z:.2f})")
    if sd_z > 1.25:
        problems.append(f"SE занижены (sd z = {sd_z:.2f})")
    if n >= 40 and frac > 0.10:
        problems.append(f"ложных значимых {frac:.0%} (ожидается 5%)")
    return mean_z, sd_z, frac, ("OK" if not problems else "; ".join(problems))


def run_for_table(tbl, hero_id, hero_name, label, position, pooled, args, rng):
    T = tbl["T"]
    n, n1 = len(T), int(T.sum())
    print(f"\n{'=' * 64}\n  PLACEBO | {label.upper()} | {hero_name} | pos{position}\n{'=' * 64}")
    if n < MIN_ROWS or n1 < MIN_TREATED:
        print(f"  мало данных (строк {n}, treated {n1}), пропускаю")
        return [], []

    rank = tbl["rank"].astype(np.float32)
    X = (np.column_stack([rank, tbl["is_dire"].astype(np.float32)]) if pooled
         else rank.reshape(-1, 1))
    W = tbl["W"]
    duration, win, imp_self = tbl["duration"], tbl["win"], tbl["imp_self"]
    specs = {
        "duration": ("reg", (duration / 60.0).astype(np.float32), None),
        "win": ("bin", win.astype(int), None),
        "imp_self": ("reg", imp_self.astype(np.float32), ~np.isnan(imp_self)),
    }

    summary, detail = [], []
    schemes = ["random", "strata"] if args.scheme == "both" else [args.scheme]

    for name in args.kinds:
        kind, y, mask = specs[name]
        m = np.ones(n, bool) if mask is None else mask
        if mask is not None and (m.sum() < MIN_SUBSET or T[m].sum() < MIN_SUBSET_T
                                 or (T[m] == 0).sum() < MIN_SUBSET_T):
            print(f"\n  {name}: мало наблюдений, пропускаю")
            continue
        Xm, Wm, Tm, ym = X[m], W[m], T[m], y[m]

        t0 = time.time()
        ate_r, se_r = fit_ate(Xm, Wm, Tm, ym, kind)
        z_real = ate_r / se_r
        print(f"\n  [{name}] real: ATE = {ate_r:+.4f}, SE = {se_r:.4f}, z = {z_real:+.2f} "
              f"({time.time() - t0:.0f}с)")

        strata = None
        if "strata" in schemes:
            strata, e = propensity_strata(Xm, Wm, Tm)
            print(f"  [{name}] страты по пропенсити: {len(np.unique(strata))}, "
                  f"min/max e = {e.min():.3f}/{e.max():.3f}")

        for scheme in schemes:
            ates, zs = [], []
            for i in range(args.n_placebo):
                Tp = (rng.permutation(Tm) if scheme == "random"
                      else permute_within(Tm, strata, rng))
                a, s = fit_ate(Xm, Wm, Tp, ym, kind)
                ates.append(a); zs.append(a / s)
                detail.append({"hero_id": hero_id, "side": label, "position": position,
                               "y": name, "scheme": scheme, "i": i, "ate": a, "se": s,
                               "z": a / s})
            ates, zs = np.array(ates), np.array(zs)
            mean_z, sd_z, frac, verdict = calibration(zs)
            # перестановочное p-value настоящего эффекта (с поправкой +1)
            p_perm = (1 + int((np.abs(ates) >= abs(ate_r)).sum())) / (args.n_placebo + 1)
            print(f"  [{name}/{scheme}] placebo: mean ATE = {ates.mean():+.4f}, "
                  f"sd ATE = {ates.std(ddof=1):.4f} (SE реальной = {se_r:.4f})")
            print(f"      z: mean = {mean_z:+.2f}, sd = {sd_z:.2f}, |z|>1.96: {frac:.0%} "
                  f"| p_perm(real) = {p_perm:.3f} (мин. {1 / (args.n_placebo + 1):.3f})")
            print(f"      калибровка: {verdict}")
            summary.append({
                "hero_id": hero_id, "hero_name": hero_name, "side": label,
                "position": position, "y": name, "scheme": scheme,
                "n": int(m.sum()), "n_treated": int(Tm.sum()), "n_placebo": args.n_placebo,
                "real_ate": ate_r, "real_se": se_r, "z_real": z_real,
                "placebo_mean_ate": float(ates.mean()),
                "placebo_sd_ate": float(ates.std(ddof=1)),
                "z_mean": mean_z, "z_sd": sd_z, "frac_sig": frac,
                "p_perm_real": p_perm, "calibration": verdict,
            })
    return summary, detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("heroes", nargs="*", type=int)
    ap.add_argument("--positions", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--sides", nargs="*", default=list(SIDES), choices=list(SIDES))
    ap.add_argument("--mode", choices=["side", "pooled", "both"], default="side")
    ap.add_argument("--scheme", choices=["random", "strata", "both"], default="both")
    ap.add_argument("--default-hero", type=int, default=31)
    ap.add_argument("--wide", type=Path, default=rd.DEFAULT_WIDE)
    ap.add_argument("--heroes-json", type=Path, default=rd.DEFAULT_HEROES)
    ap.add_argument("--w", choices=["draft", "full"], default="draft",
                    help="тот же режим W, что и в run_dml.py")
    ap.add_argument("--extras", type=Path, default=EXTRAS_PATH)
    ap.add_argument("--keep-x-banned", action="store_true")
    ap.add_argument("--no-player-ranks", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n-placebo", type=int, default=100,
                    help="число перестановок; при <40 доля ложных значимых не оценивается")
    ap.add_argument("--kinds", nargs="*", default=["win", "duration", "imp_self"],
                    choices=["duration", "win", "imp_self"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fast", action="store_true", help="меньше деревьев (быстрее)")
    ap.add_argument("--rank", choices=["all", "low", "mid", "high"], default="all",
                    help="срез по рангу матча (rank_num); all - все данные")

    args = ap.parse_args()

    rd.WMODE = args.w
    rd.KEEP_X_BANNED = args.keep_x_banned
    rd.USE_PRANKS = not args.no_player_ranks
    if args.out is None:
        base = rd.DEFAULT_OUT if args.w == "draft" else rd.DEFAULT_OUT_FULL
        args.out = base / ("placebo" if args.rank == "all" else f"placebo_{args.rank}")
    if args.fast:
        rd.ITERS, rd.DEPTH, rd.CV = 60, 4, 2

    hero_ids = args.heroes or [args.default_hero]
    heroes = rd.load_heroes(args.heroes_json)
    for h in hero_ids:
        if h not in heroes:
            raise SystemExit(f"Герой {h} не найден в heroes.json")

    df = rd.load_wide(args.wide, args.extras)
    if args.rank != "all":
        lo, hi = rd.RANK_GROUPS[args.rank]
        r = pd.to_numeric(df["rank_num"], errors="coerce")
        df = df[(r >= lo) & (r <= hi)]
        print(f"Срез ранга {args.rank} (rank_num {lo}..{hi}): строк {len(df)}")
        if df.empty:
            raise SystemExit("После фильтра по рангу не осталось строк")
    sdata, common, all_heroes = rd.make_sdata(df)


    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    all_sum, all_det = [], []
    t0 = time.time()

    for h in hero_ids:
        if h not in all_heroes:
            print(f"Герой {h} ({heroes[h]}) не встречается, пропускаю")
            continue
        tc = int(np.searchsorted(all_heroes, h))
        for pos in args.positions:
            jobs = []
            if args.mode in ("side", "both"):
                jobs += [(s, False) for s in args.sides]
            if args.mode in ("pooled", "both"):
                jobs += [("pooled", True)]
            for label, pooled in jobs:
                tbl = (rd.build_pooled_table(sdata, h, pos, all_heroes, tc, common) if pooled
                       else rd.build_side_table(sdata, label, h, pos, all_heroes, tc, common))
                s, d = run_for_table(tbl, h, heroes[h], label, pos, pooled, args, rng)
                all_sum += s; all_det += d

                # сохраняем по ходу, чтобы не потерять при падении
                if all_sum:
                    pd.DataFrame(all_sum).to_csv(args.out / "placebo_summary.csv", index=False)
                    pd.DataFrame(all_det).to_csv(args.out / "placebo_detail.csv", index=False)

    if all_sum:
        res = pd.DataFrame(all_sum)
        print("\n" + "=" * 64 + "\n  СВОДКА КАЛИБРОВКИ ОЦЕНЩИКА\n" + "=" * 64)
        print(f"Тестов: {len(res)}")
        print(res.groupby("scheme")[["z_mean", "z_sd", "frac_sig"]].mean().round(3).to_string())
        bad = res[res["calibration"] != "OK"]
        print(f"\nС проблемами калибровки: {len(bad)} из {len(res)}")
        if len(bad):
            print(bad[["hero_name", "side", "position", "y", "scheme", "z_mean", "z_sd",
                       "calibration"]].to_string(index=False))
        else:
            print("Калибровка в норме везде.")
        print(f"\nФайлы: {args.out}")
    print(f"\nГотово за {(time.time() - t0) / 60:.1f} мин")


if __name__ == "__main__":
    main()