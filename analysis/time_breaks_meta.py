# time_breaks.py - поиск изменений меты (перелом винрейта героя на позиции во времени).
#
# Что исправлено по сравнению с test_z.py:
#  1) сканируем не сырую победу, а ОСТАТОК: win - ожидаемая победа по рангу матча и рангам игроков
#     (убирает дрейф состава игроков/рангов по времени суток);
#  2) окно по умолчанию 2000 игр (500 игр видят только скачки 8+ п.п. - это почти всегда шум);
#  3) блочные перестановки (--block 50): учитывают серии одного игрока, а не считают игры независимыми;
#  4) 500 перестановок вместо 100, поправка на множественные проверки (BH/FDR) -> колонка q_value;
#  5) оценка размера эффекта на ОТЛОЖЕННЫХ данных (перелом ищем по чётным играм, меряем по нечётным) -
#     без завышения от выбора самого контрастного момента;
#  6) тест на «кучность» переломов по времени (общая причина вместо реальных изменений героев);
#  7) matches_wide.csv читается один раз.
#
# Запуск:  python time_breaks.py
#          python time_breaks.py --window 1500 --perm 1000 --min-games 5000
# Читать так: мету реально меняет герой, если q_value < 0.05 И effect_holdout/z_holdout согласуются
# по знаку, И KS-тест не говорит, что переломы кучкуются в одном месте.

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from config import ROOT


def build_long(wide_path, extras_path, use_covars):
    w = pd.read_csv(wide_path)
    w = w[(w["duration"] > 0) & w["radiant_win"].notna()].reset_index(drop=True)
    ex = None
    if use_covars and extras_path.exists():
        ex = pd.read_csv(extras_path).drop_duplicates("match_id").set_index("match_id").reindex(w["match_id"])
    rk = w["rank_num"].to_numpy(float)
    parts = []
    for si, side in enumerate(("radiant", "dire")):
        win = (w["radiant_win"] if si == 0 else 1 - w["radiant_win"]).to_numpy(float)
        other = "dire" if si == 0 else "radiant"
        pr_en = None
        if ex is not None:
            pe = ex[[f"{other}_prank_{i}" for i in range(1, 6)]].to_numpy(float)
            pe[pe <= 0] = np.nan
            pr_en = np.nanmean(pe, axis=1)
            pr_en = np.where(np.isnan(pr_en), rk, pr_en)
        for i in range(1, 6):
            if ex is not None:
                ps = ex[f"{side}_prank_{i}"].to_numpy(float)
                ps = np.where((ps > 0), ps, rk)
                diff = ps - pr_en
            else:
                ps, diff = rk, np.zeros_like(rk)
            parts.append(pd.DataFrame({"match_id": w["match_id"], "hero_id": w[f"{side}_hero_{i}"],
                                       "position": w[f"{side}_pos_{i}"], "win": win, "rank": rk,
                                       "pr_self": ps, "pr_diff": diff}))
    d = pd.concat(parts, ignore_index=True)
    return d[(d["position"].between(1, 5)) & (d["hero_id"] > 0)]


def residuals(g, use_covars):
    """win - ожидаемая победа по рангам (логит), либо win - среднее."""
    y = g["win"].to_numpy(float)
    if not use_covars or y.min() == y.max():
        return y - y.mean()
    from sklearn.linear_model import LogisticRegression
    X = g[["rank", "pr_self", "pr_diff"]].to_numpy(float)
    X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    try:
        p = LogisticRegression(C=1.0, max_iter=200).fit(X, y).predict_proba(X)[:, 1]
    except Exception:
        p = np.full_like(y, y.mean())
    return y - p


def scan(x, w):
    """max |mean(после) - mean(до)| по всем точкам; -> (stat, индекс)."""
    n = len(x)
    if n < 2 * w + 1:
        return 0.0, None
    cs = np.concatenate([[0.0], np.cumsum(x)])
    bp = np.arange(w, n - w + 1)
    diff = (cs[bp + w] - cs[bp]) / w - (cs[bp] - cs[bp - w]) / w
    k = int(np.argmax(np.abs(diff)))
    return float(abs(diff[k])), int(bp[k])


def block_perm(x, block, rng):
    nb = len(x) // block
    return x[:nb * block].reshape(nb, block)[rng.permutation(nb)].ravel()


def process(args):
    hero, pos, ids, res, window, n_perm, block = args
    nb = len(res) // block
    res, ids = res[:nb * block], ids[:nb * block]
    sd = res.std()
    if sd == 0:
        return None
    stat, bp = scan(res, window)
    if bp is None:
        return None
    rng = np.random.default_rng(hero * 10 + pos)
    null = np.array([scan(block_perm(res, block, rng), window)[0] for _ in range(n_perm)])
    p = (1 + np.sum(null >= stat)) / (n_perm + 1)
    # отложенная проверка: перелом ищем по чётным играм, эффект меряем по нечётным
    ev, od = res[0::2], res[1::2]
    wh = max(window // 2, 50)
    s_e, b_e = scan(ev, wh)
    eff = z = np.nan
    if b_e is not None:
        a = od[b_e:b_e + wh]
        b = od[max(0, b_e - wh):b_e]
        if len(a) > 20 and len(b) > 20:
            eff = a.mean() - b.mean()
            z = eff / np.sqrt(od.var() * (1 / len(a) + 1 / len(b)))
    return dict(hero_id=hero, position=pos, n_games=len(res), break_match_id=int(ids[bp]),
                break_frac=bp / len(res), effect=(res[bp:bp + window].mean() - res[bp - window:bp].mean()),
                t_stat=stat / (sd * np.sqrt(2 / window)), p_value=p,
                effect_holdout=eff, z_holdout=z,
                same_break_holdout=bool(b_e is not None and abs(b_e * 2 - bp) < window))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wide", type=Path, default=ROOT / "matches_wide.csv")
    ap.add_argument("--extras", type=Path, default=ROOT / "draft_extras.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "result_draft" / "time_breaks.csv")
    ap.add_argument("--window", type=int, default=2000, help="игр до/после точки перелома")
    ap.add_argument("--perm", type=int, default=500)
    ap.add_argument("--block", type=int, default=50, help="размер блока перестановки")
    ap.add_argument("--min-games", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-covars", action="store_true", help="не поправлять на ранги, брать сырую победу")
    a = ap.parse_args()

    use_cov = not a.no_covars
    d = build_long(a.wide, a.extras, use_cov)
    jobs = []
    for (h, p), g in d.groupby(["hero_id", "position"]):
        if len(g) < max(a.min_games, 2 * a.window + 100):
            continue
        g = g.sort_values("match_id")
        jobs.append((int(h), int(p), g["match_id"].to_numpy(), residuals(g, use_cov), a.window, a.perm, a.block))
    print(f"Рядов (герой × позиция) для теста: {len(jobs)}; поправка на ранги: {use_cov}")
    if not jobs:
        raise SystemExit("Нет рядов - уменьшите --min-games или --window.")

    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = [r for r in ex.map(process, jobs, chunksize=4) if r]
    df = pd.DataFrame(rows)

    # BH/FDR
    o = np.argsort(df["p_value"].to_numpy())
    p = df["p_value"].to_numpy()[o]
    q = np.minimum.accumulate((p * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    df.loc[df.index[o], "q_value"] = np.minimum(q, 1)
    df = df.sort_values("p_value")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)

    n = len(df)
    print(f"\nТестов: {n}. Ожидаемо ложных при p<0.05: ~{0.05 * n:.0f}; найдено: {(df['p_value'] < 0.05).sum()}")
    print(f"После поправки FDR (q<0.05): {(df['q_value'] < 0.05).sum()}")
    gmin, gmax = d["match_id"].min(), d["match_id"].max()
    t = ((df["break_match_id"] - gmin) / (gmax - gmin)).to_numpy()
    lo = float(np.median(a.window / df["n_games"]))          # перелом возможен только в [lo, 1-lo]
    ks = stats.kstest(t, "uniform", args=(lo, 1 - 2 * lo))
    print(f"Кучность переломов по времени (KS против равномерного): p = {ks.pvalue:.3f}"
          + ("  <- переломы кучкуются: ищите общую причину (состав игроков, сбор данных)" if ks.pvalue < 0.05 else ""))
    sig = df[df["q_value"] < 0.1]
    if len(sig):
        cols = ["hero_id", "position", "n_games", "break_match_id", "effect", "effect_holdout", "z_holdout",
                "p_value", "q_value"]
        print("\nКандидаты (q<0.1); эффект в долях, holdout - независимая оценка:")
        print(sig[cols].head(15).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    else:
        print("\nНи один перелом не пережил поправку на множественные проверки.")
    print(f"\nСохранено: {a.out}")


if __name__ == "__main__":
    main()