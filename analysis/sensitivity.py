# sensitivity.py
#
# Анализ чувствительности к ненаблюдаемым конфаундерам по готовым results_dml_*.csv.
# Читает только ваши результаты (ate_*, se_*, n_total), модели заново не считает.
#
# Две меры:
#  1. RV (robustness value, Cinelli & Hazlett 2020) - для любых исходов.
#     Доля остаточной дисперсии И воздействия (T), И исхода (Y), которую должен объяснять
#     пропущенный конфаундер, чтобы:
#       rv_zero  - свести оценку к нулю
#       rv_sig   - сделать её статистически незначимой (CI включил бы 0)
#     Считается по t = ate/se и n_total как приближение (partial R^2 по t-статистике),
#     т.е. это оценка порядка величины, а не точная формула для DML.
#  2. E-value (VanderWeele & Ding 2017) - только для win. Нужен базовый винрейт контроля.
#     По умолчанию --p0 0.5. Если указан --p0-csv (см. compute_p0.py), p0 берётся
#     из контроля по ключу (hero_id, side, position); при отсутствии ключа - fallback на --p0.
#     Риск-разность переводится в RR: RR = (p0 + ATE) / p0.
#     E-value: во сколько раз (в шкале RR) конфаундер должен быть связан и с героем, и с
#     победой, чтобы объяснить эффект; e_value_ci - то же для границы CI, ближайшей к нулю.
#
# Как читать: чем больше rv/E-value, тем устойчивее эффект. Ориентир: rv_sig < 1% - хрупкий
# (хватит слабого пропущенного фактора), 1-5% - умеренный, > 5% - устойчивый.
# Бенчмарк: сравните с долей, которую в вашей модели объясняет самый сильный
# учтённый фактор (например ранг), а не с абстрактными порогами.
#
# Запуск:
#   python sensitivity.py
#   python sensitivity.py --dir C:/.../DML/result_slot --p0 0.5   # для режима full
#   python sensitivity.py --p0-csv p0_control.csv                 # динамический p0

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUTCOMES = ["win", "duration", "is_long", "short", "mid", "long", "imp_ally_mean", "imp_self"]
from config import RESULTS_DIR as DEFAULT_DIR


def rv(t, dof, q=1.0, alpha=None):
    """Robustness value по Cinelli-Hazlett. alpha=None -> до нуля, иначе до границы CI."""
    f = q * abs(t) / np.sqrt(dof)
    if alpha is not None:
        f -= stats.t.ppf(1 - alpha / 2, dof - 1) / np.sqrt(dof - 1)
        if f <= 0:
            return 0.0
    return float(0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2))


def e_value(rr):
    rr = max(rr, 1.0 / rr)
    return float(rr + np.sqrt(rr * (rr - 1)))


def e_values_win(ate, lo, hi, p0):
    p1 = p0 + ate
    if not (0 < p1 < 1):
        return np.nan, np.nan
    rr = p1 / p0
    ev = e_value(rr)
    # граница CI ближе к нулю; если CI включает 0 - E-value для CI равен 1
    if lo <= 0 <= hi:
        return ev, 1.0
    near = lo if ate > 0 else hi
    rr_ci = (p0 + near) / p0
    return ev, e_value(rr_ci)


def load_p0_csv(path):
    """Возвращает dict[(hero_id, side, position)] -> p0_control."""
    if path is None or not Path(path).exists():
        return {}
    df = pd.read_csv(path)
    need = {"hero_id", "side", "position", "p0_control"}
    if not need.issubset(df.columns):
        raise SystemExit(f"{path}: нужны колонки {sorted(need)}")
    out = {}
    for _, r in df.iterrows():
        try:
            key = (int(r["hero_id"]), str(r["side"]), int(r["position"]))
        except (ValueError, TypeError):
            continue
        v = r["p0_control"]
        if pd.notna(v) and 0 < float(v) < 1:
            out[key] = float(v)
    return out


def analyze(df, p0_default, p0_map=None):
    p0_map = p0_map or {}
    rows = []
    for _, r in df.iterrows():
        key = (int(r["hero_id"]), str(r["side"]), int(r["position"]))
        p0_row = p0_map.get(key, p0_default)
        for y in OUTCOMES:
            ate, se = r.get(f"ate_{y}"), r.get(f"se_{y}")
            if pd.isna(ate) or pd.isna(se) or se <= 0:
                continue
            n = float(r["n_total"])
            t = ate / se
            row = {
                "hero_id": r["hero_id"], "hero_name": r["hero_name"], "side": r["side"],
                "position": r["position"], "y": y, "n_total": int(n),
                "n_treated": int(r["n_treated"]), "ate": ate, "se": se, "t": t,
                "rv_zero": rv(t, n), "rv_sig": rv(t, n, alpha=0.05),
                "e_value": np.nan, "e_value_ci": np.nan, "p0_used": np.nan,
            }
            if y == "win":
                lo = r.get("ci_lo_win", ate - 1.96 * se)
                hi = r.get("ci_hi_win", ate + 1.96 * se)
                row["e_value"], row["e_value_ci"] = e_values_win(ate, lo, hi, p0_row)
                row["p0_used"] = p0_row
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--p0", type=float, default=0.5,
                    help="fallback базовый винрейт контроля для E-value")
    ap.add_argument("--p0-csv", type=Path, default=None,
                    help="CSV от compute_p0.py: p0 по (hero_id, side, position)")
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()

    p0_map = load_p0_csv(args.p0_csv)
    if p0_map:
        print(f"p0 из {args.p0_csv}: {len(p0_map)} ключей (fallback --p0 {args.p0})")

    parts = []
    for name in ("radiant", "dire", "pooled"):
        p = args.dir / f"results_dml_{name}.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
            print(f"прочитан {p} ({len(parts[-1])} строк)")
    if not parts:
        raise SystemExit(f"Нет results_dml_*.csv в {args.dir}")
    res = analyze(pd.concat(parts, ignore_index=True), args.p0, p0_map)
    if res.empty:
        raise SystemExit("Нечего анализировать (нет колонок ate_*/se_*)")

    res["fragile"] = res["rv_sig"] < 0.01
    out = args.dir / "sensitivity_results.csv"
    res.to_csv(out, index=False)
    print(f"\nСохранено: {out} ({len(res)} строк)")

    sig = res[res["t"].abs() > 1.96]
    print(f"\nВсего оценок: {len(res)}, значимых (|t|>1.96): {len(sig)}")
    print("Среди значимых: хрупких (rv_sig<1%): "
          f"{int(sig['fragile'].sum())}, устойчивых (rv_sig>5%): {int((sig['rv_sig'] > 0.05).sum())}")

    show = sig[sig["y"] == "win"].sort_values("rv_sig", ascending=False).head(args.top)
    cols = ["hero_name", "side", "position", "ate", "se", "t", "rv_zero", "rv_sig",
            "e_value", "e_value_ci", "p0_used"]
    print(f"\nWin, значимые, по устойчивости (топ {args.top}):")
    print(show[cols].round(4).to_string(index=False))

    other = sig[sig["y"] != "win"].sort_values("rv_sig", ascending=False).head(args.top)
    if len(other):
        print(f"\nДругие исходы, значимые (топ {args.top}):")
        print(other[["hero_name", "side", "position", "y", "ate", "t", "rv_zero", "rv_sig"]]
              .round(4).to_string(index=False))


if __name__ == "__main__":
    main()