# compute_p0.py
#
# Считает винрейт КОНТРОЛЬНОЙ группы (p0) для каждой (hero_id, side, position)
# по тем же правилам, что run_dml.py: те же фильтры valid / bad / unavail.
# Модели не обучает, только агрегирует win по контролю. Быстро.
#
# p0 = P(Y=1 | T=0) в той же подвыборке, где считается ATE.
# Нужен для E-value в test_sensitivity.py (--p0-csv).
#
# Запуск:
#   python compute_p0.py
#   python compute_p0.py --w full --out p0_full.csv
#   python compute_p0.py --rank-group high

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
import run_dml as rd  # noqa: E402

SIDES = rd.SIDES


def collect_p0(sdata, common, all_heroes, hero_ids, positions, wmode, rank_group):
    rows = []
    for h in hero_ids:
        if h not in all_heroes:
            continue
        for pos in positions:
            for side in SIDES:
                sd = sdata[side]
                keep, T = rd.select_rows(sd, h, pos)
                keep = keep & sd.valid
                ctrl = keep & ~T
                n_ctrl = int(ctrl.sum())
                if n_ctrl == 0:
                    continue
                win_ctrl = float(sd.win[ctrl].mean())
                rows.append({
                    "hero_id": h,
                    "side": side,
                    "position": pos,
                    "w_mode": wmode,
                    "rank_group": rank_group,
                    "n_control": n_ctrl,
                    "p0_control": win_ctrl,
                })
            # pooled: контроль — объединение radiant-контроля и dire-контроля
            kr, Tr = rd.select_rows(sdata["radiant"], h, pos)
            kd, Td = rd.select_rows(sdata["dire"], h, pos)
            kr = kr & sdata["radiant"].valid
            kd = kd & sdata["dire"].valid
            cr, cd = kr & ~Tr, kd & ~Td
            n_r, n_d = int(cr.sum()), int(cd.sum())
            n = n_r + n_d
            if n > 0:
                win = (float(sdata["radiant"].win[cr].sum())
                       + float(sdata["dire"].win[cd].sum())) / n
                rows.append({
                    "hero_id": h, "side": "pooled", "position": pos,
                    "w_mode": wmode, "rank_group": rank_group,
                    "n_control": n, "p0_control": win,
                })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wide", type=Path, default=rd.DEFAULT_WIDE)
    ap.add_argument("--heroes-json", type=Path, default=rd.DEFAULT_HEROES)
    ap.add_argument("--extras", type=Path, default=Path("draft_extras.csv"))
    ap.add_argument("--w", choices=["draft", "full"], default="draft")
    ap.add_argument("--keep-x-banned", action="store_true")
    ap.add_argument("--no-player-ranks", action="store_true")
    ap.add_argument("--rank-group", choices=["all", "low", "mid", "high"], default="all")
    ap.add_argument("--positions", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--heroes", nargs="*", type=int, default=None,
                    help="по умолчанию — все герои из heroes.json")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rd.WMODE = args.w
    rd.KEEP_X_BANNED = args.keep_x_banned
    rd.USE_PRANKS = not args.no_player_ranks

    if args.out is None:
        base = rd.DEFAULT_OUT if args.w == "draft" else rd.DEFAULT_OUT_FULL
        suffix = "" if args.rank_group == "all" else f"_rank_{args.rank_group}"
        args.out = base / f"p0_control{suffix}.csv"

    heroes = rd.load_heroes(args.heroes_json)
    hero_ids = args.heroes if args.heroes else sorted(heroes.keys())

    df = rd.load_wide(args.wide, args.extras)
    if args.rank_group != "all":
        lo, hi = rd.RANK_GROUPS[args.rank_group]
        df = df[(df["rank_num"] >= lo) & (df["rank_num"] <= hi)].copy()
        print(f"Фильтр по рангам: {args.rank_group} ({lo}-{hi}), {len(df):,} матчей")

    sdata, common, all_heroes = rd.make_sdata(df)
    print(f"Героев в данных: {len(all_heroes)}")

    rows = collect_p0(sdata, common, all_heroes, hero_ids, args.positions,
                      args.w, args.rank_group)
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Сохранено: {args.out} ({len(out)} строк)")
    if len(out):
        print(f"p0_control: min={out['p0_control'].min():.4f}, "
              f"mean={out['p0_control'].mean():.4f}, max={out['p0_control'].max():.4f}")


if __name__ == "__main__":
    main()