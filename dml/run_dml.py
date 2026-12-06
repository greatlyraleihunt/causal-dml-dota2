# run_dml.py
#
# DML для эффекта героя на позиции. Дизайн «слот» (команда x позиция).
#
# ЧТО ИЗМЕНИЛОСЬ ПО СРАВНЕНИЮ С ПРОШЛОЙ ВЕРСИЕЙ
#
#   1. Утечка воздействия в W (главная правка).
#      Раньше контроль = «героя нет в матче», W = все союзники с позициями.
#      У контроля в W было 5 союзников (заняты все позиции), у treated - 4
#      (позицию целевого героя из W убирали). Значит T почти однозначно читалась
#      из W: «есть ли союзник на позиции P». Модель T это выучивала (особенно на pos5,
#      где позицию занимает узкий набор героев), и SE раздувались в 2-3 раза.
#      Теперь в КАЖДОЙ строке из W убирается союзник на позиции P (у treated это
#      целевой герой, у контроля - тот, кого он заменяет). В W всегда ровно 4 союзника,
#      структура одинаковая. Скрипт проверяет это инвариантом и падает, если не так.
#      Оценка теперь читается так: «герой X на позиции P против другого героя на P».
#
#   2. Y_imp_ally_mean считался неверно: колонка целевого игрока определялась один раз
#      по первой подходящей строке и вырезалась у всех матчей одинаково. Теперь игрок на
#      позиции P исключается отдельно в каждой строке (и у treated, и у контроля).
#
#   3. Добавлен Y_imp_self: IMP игрока на позиции P (X у treated, заменённый герой у контроля).
#
#   4. Режим --mode pooled: обе стороны в одной модели, is_dire в X. Коэффициент при is_dire
#      = (эффект на dire) - (эффект на radiant) со стандартной ошибкой и p-value. Это и есть
#      честный тест «зависит ли герой от стороны» вместо сортировки по |diff|.
#      Из матчей без героя берётся одна случайная команда (чтобы строки были независимы).
#
#   5. Диагностика: se_inflation_win = SE / SE наивной разности средних. ~1.0 - норма,
#      >1.5 - плохое перекрытие, оценке доверять нельзя.
#
#   6. Строки с невалидными позициями (не перестановка 1..5) или rank_num = NaN
#      отбрасываются, раньше они молча попадали в контроль как «позиция 0».
#
#   7. CATE сохраняется только для treated-строк: CATE здесь линейна по rank (и is_dire),
#      поэтому файл на 160 тысяч строк не нёс дополнительной информации.
#
#   8. Результаты пишутся в новую папку result_slot (старые leaky-результаты не смешиваются).
#
#   9. РЕЖИМ --w draft (по умолчанию): в W попадает только то, что игрок на позиции P знал
#      при своём пике. Роли (позиции) своей команды известны заранее, поэтому видимые союзники
#      кодируются позицией, а ход пика каждого союзника по ролям (turn_by_pos) идёт отдельными
#      колонками. Враги: только видимые герои без позиций (их роли неизвестны). Видимость - по
#      правилам из matches_wide.csv (свои - все прошлые пики, враги - только прошлые стадии).
#      Плюс номер хода (pick_index) и число видимых героев. Герои, выбранные
#      ПОСЛЕ (контрпики и ответные пики), в W не попадают: это следствия воздействия.
#      Для treated и контроля берётся один и тот же слот (игрок на позиции P), так что
#      структура W одинакова. Режим --w full - прежний дизайн (финальный состав в W).
#      Результаты: draft -> result_draft, full -> result_slot.
#      Оговорка: позиция берётся из Stratz по факту игры и может отличаться от роли из очереди.
#
#  10. БАНЫ, РАНГИ ИГРОКОВ, ДАБЛПИКИ (--w draft; данные из draft_extras.csv, см. prepare_extras.py)
#      - Системные баны (видны всем с начала драфта) -> блок BAN_SYS (бинарный, по героям).
#      - Даблпик = динамический бан. Герой попадает в BAN_DBL только если дубль случился ДО пика
#        игрока в слоте P (игрок уже видел его в бане). Плюс счётчики дублей своей/чужой команды
#        (насколько игрок вынужден был перепланировать выбор).
#      - Видимость пересчитывается по плотному ходу пика 0..9 (без дублей), а не по сырому
#        pick_index: так даблпик не сдвигает стадии, и матчи с даблпиком больше не выбрасываются.
#      - Доступность героя: матчи, где X в бане (системном или из-за даблпика), исключаются
#        (там X нельзя было взять, T=0 тривиально). Отключается --keep-x-banned.
#      - Ранги игроков (season rank): ранг игрока в слоте P, средние по союзникам/врагам,
#        разница со средним по матчу, число известных рангов. Это прямой прокси скилла
#        (конфаундер «кто берёт героя»). Неизвестный ранг = -1. Отключается --no-player-ranks.
#      - X (модификатор эффекта) по-прежнему rank_num матча.
#
# Запуск (из папки DML):
#   python run_dml.py 26
#   python run_dml.py 26 14 --positions 4 5
#   python run_dml.py 26 --mode side        # только раздельные прогоны radiant / dire
#   python run_dml.py 26 --mode pooled      # только общая модель с is_dire
#   python run_dml.py 26 --fast             # быстрый тест (меньше деревьев)

# run_dml.py
#
# DML для эффекта героя на позиции. Дизайн «слот» (команда x позиция).
#
# ... (все комментарии как у тебя, я их не трогаю) ...

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

# -------- настройки --------
ROOT = Path(__file__).resolve().parent.parent
DML_DIR = ROOT

DATA_DIR = ROOT / "data"
DEFAULT_WIDE = DATA_DIR / "matches_wide.csv"
DEFAULT_HEROES = DATA_DIR / "heroes.json"
DEFAULT_OUT = DML_DIR / "result_draft"

CV = 3
N_JOBS = 6
ITERS = 500
DEPTH = 6
LR = 0.05

SHORT_MAX = 30 * 60
MID_MAX = 45 * 60

MIN_ROWS = 500          # минимум строк в прогоне
MIN_TREATED = 2000   # минимум treated в прогоне
MIN_SUBSET = 500        # минимум строк для моделей на подвыборке (IMP)
MIN_SUBSET_T = 50       # минимум treated и контроля в подвыборке
INFLATION_WARN = 1.5

POS_RANGE = np.arange(1, 6)
WMODE = "draft"          # "draft" - только видимое при пике, "full" - финальный состав
DEFAULT_OUT_FULL = DML_DIR / "result_slot"
KEEP_X_BANNED = False     # True: не исключать матчи, где X в бане
USE_PRANKS = True         # ранги игроков в W (draft)

SIDES = ("radiant", "dire")

# Группы рангов (2-3: low, 4-5: mid, 6-7: high)
RANK_GROUPS = {
    "low": (2, 3),
    "mid": (4, 5),
    "high": (6, 7),
}


# ============================================================
# ВСПОМОГАТЕЛЬНОЕ
# ============================================================
def load_heroes(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    heroes = {}
    for k, v in data.items():
        try:
            hid = int(k)
        except (ValueError, TypeError):
            continue
        heroes[hid] = v.get("name", f"hero_{hid}")
    return heroes


def save_append(path, df_new, key_cols):
    if os.path.exists(path):
        df_old = pd.read_csv(path)
        mask = pd.Series(False, index=df_old.index)
        for _, row in df_new.iterrows():
            m = pd.Series(True, index=df_old.index)
            for c in key_cols:
                m &= (df_old[c] == row[c])
            mask |= m
        df_old = df_old[~mask]
        df_combined = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_combined = df_new
    df_combined.to_csv(path, index=False)
    print(f"  {path}: {len(df_combined)} строк")


def _int_cols(df, cols):
    return df[cols].fillna(0).to_numpy(dtype=np.int64)


def _perm_ok(pos):
    return (np.sort(pos, axis=1) == POS_RANGE).all(axis=1)


class Extras:
    """Баны, даблпики, ранги игроков и плотный ход пика, выровненные по строкам matches_wide."""

    def __init__(self, df, all_heroes):
        n, nh = len(df), len(all_heroes)
        col = {int(h): i for i, h in enumerate(all_heroes)}
        self.heroes = all_heroes
        self.bans_ok = df["bans_ok"].fillna(0).astype(int).to_numpy() == 1

        self.ban_sys = np.zeros((n, nh), dtype=np.int8)
        for i, st in enumerate(df["sys_bans"].fillna("").to_numpy()):
            for tok in st.split():
                j = col.get(int(tok))
                if j is not None:
                    self.ban_sys[i, j] = 1

        rows = [[tuple(int(v) for v in t.split(":")) for t in st.split()]
                for st in df["dbl"].fillna("").to_numpy()]
        K = max(1, max((len(r) for r in rows), default=0))
        self.dbl_hero = np.zeros((n, K), dtype=np.int64)
        self.dbl_team = np.full((n, K), -1, dtype=np.int64)
        self.dbl_raw = np.full((n, K), 10 ** 6, dtype=np.int64)
        for i, r in enumerate(rows):
            for k, (h, t, rw) in enumerate(r):
                self.dbl_hero[i, k], self.dbl_team[i, k], self.dbl_raw[i, k] = h, t, rw

        raw = np.stack([df[f"{s}_pick_index_{i}"].fillna(-1).to_numpy(dtype=np.int64)
                        for s in SIDES for i in range(1, 6)], axis=1)
        self.picks_ok = (raw >= 0).all(axis=1) & (np.diff(np.sort(raw, axis=1), axis=1) > 0).all(axis=1)
        order = np.argsort(raw, axis=1)
        self.turn = np.empty_like(order)
        np.put_along_axis(self.turn, order, np.broadcast_to(np.arange(10), order.shape).copy(), axis=1)
        self.dbl_k = (raw[:, None, :] < self.dbl_raw[:, :, None]).sum(axis=2)

        self.prank = {}
        pr_cols_ok = True
        for s in SIDES:
            cols = [f"{s}_prank_{i}" for i in range(1, 6)]
            if all(c in df.columns for c in cols):
                a = np.stack([pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float) for c in cols], axis=1)
                self.prank[s] = np.where(a > 0, a, np.nan)
            else:
                self.prank[s] = np.full((n, 5), np.nan)
                pr_cols_ok = False
        self.has_pr = USE_PRANKS and pr_cols_ok
        if USE_PRANKS and not pr_cols_ok:
            print("  ВНИМАНИЕ: в extras нет *_prank_* - ранги игроков не используются")

    def unavail(self, hero_id):
        j = np.searchsorted(self.heroes, hero_id)
        sysb = (self.ban_sys[:, j] == 1) if j < len(self.heroes) and self.heroes[j] == hero_id \
            else np.zeros(len(self.ban_sys), dtype=bool)
        return sysb | (self.dbl_hero == hero_id).any(axis=1)


# ============================================================
# ДАННЫЕ ОДНОЙ СТОРОНЫ
# ============================================================
class SideData:
    def __init__(self, df, side, ex=None):
        enemy = "dire" if side == "radiant" else "radiant"
        idx = range(1, 6)
        self.side = side
        self.ally_h = _int_cols(df, [f"{side}_hero_{i}" for i in idx])
        self.ally_p = _int_cols(df, [f"{side}_pos_{i}" for i in idx])
        self.ally_i = np.stack(
            [pd.to_numeric(df[f"{side}_imp_{i}"], errors="coerce").to_numpy(dtype=float)
             for i in idx], axis=1)
        self.enemy_h = _int_cols(df, [f"{enemy}_hero_{i}" for i in idx])
        self.enemy_p = _int_cols(df, [f"{enemy}_pos_{i}" for i in idx])

        rank = pd.to_numeric(df["rank_num"], errors="coerce").to_numpy(dtype=float)
        self.valid = (
            _perm_ok(self.ally_p) & _perm_ok(self.enemy_p)
            & (self.ally_h > 0).all(axis=1) & (self.enemy_h > 0).all(axis=1)
            & ~np.isnan(rank)
        )
        self.ex = ex
        if WMODE == "draft":
            if ex is None:
                raise RuntimeError("draft: нужен Extras (draft_extras.csv, см. prepare_extras.py)")
            ia, ie = (slice(0, 5), slice(5, 10)) if side == "radiant" else (slice(5, 10), slice(0, 5))
            self.ally_t, self.enemy_t = ex.turn[:, ia], ex.turn[:, ie]
            self.team_id = 0 if side == "radiant" else 1
            self.ally_pr, self.enemy_pr = ex.prank[side], ex.prank[enemy]
            self.valid = self.valid & ex.picks_ok & ex.bans_ok
        rw = df["radiant_win"].astype(int).to_numpy()
        self.win = rw if side == "radiant" else 1 - rw


def select_rows(sd, hero_id, position):
    slot_p = sd.ally_p == position
    x_ally = sd.ally_h == hero_id
    T = (x_ally & slot_p).any(axis=1)
    bad = (sd.enemy_h == hero_id).any(axis=1) | (x_ally & ~slot_p).any(axis=1)
    if WMODE == "draft" and not KEEP_X_BANNED and sd.ex is not None:
        bad = bad | sd.ex.unavail(hero_id)
    return sd.valid & ~bad, T


def build_table(sd, idx, hero_id, position, all_heroes, target_col, common, mask_slot=True,
                wmode=None):
    n = len(idx)
    nh = len(all_heroes)
    ah, ap, ai = sd.ally_h[idx], sd.ally_p[idx], sd.ally_i[idx]
    eh, ep = sd.enemy_h[idx], sd.enemy_p[idx]
    slot_p = ap == position

    wmode = wmode or WMODE
    A = np.zeros((n, nh), dtype=np.int8)
    E = np.zeros((n, nh), dtype=np.int8)
    rows = np.arange(n)
    extra = None
    pick_out = np.zeros(n, dtype=np.int64)
    if wmode == "draft":
        ex = sd.ex
        s_star = slot_p.argmax(axis=1)
        at, et = sd.ally_t[idx], sd.enemy_t[idx]
        t_i = at[rows, s_star]
        stage = lambda t: 1 + (t > 3) + (t > 7)
        vis_a = at < t_i[:, None]
        vis_e = stage(et) < stage(t_i)[:, None]
        for j in range(5):
            m = vis_a[:, j]
            A[rows[m], np.searchsorted(all_heroes, ah[m, j])] = ap[m, j]
            m = vis_e[:, j]
            E[rows[m], np.searchsorted(all_heroes, eh[m, j])] = 1
        B_sys = ex.ban_sys[idx].copy()
        B_dbl = np.zeros((n, nh), dtype=np.int8)
        n_do, n_de = np.zeros(n), np.zeros(n)
        for k in range(ex.dbl_hero.shape[1]):
            h = ex.dbl_hero[idx, k]
            c = np.searchsorted(all_heroes, h)
            seen = (h > 0) & (ex.dbl_k[idx, k] <= t_i) & (c < nh)
            seen &= all_heroes[np.minimum(c, nh - 1)] == h
            B_dbl[rows[seen], c[seen]] = 1
            tm = ex.dbl_team[idx, k]
            n_do += seen & (tm == sd.team_id)
            n_de += seen & (tm >= 0) & (tm != sd.team_id)
        A, E, B_sys, B_dbl = (np.delete(x, target_col, axis=1) for x in (A, E, B_sys, B_dbl))
        n_a, n_e = vis_a.sum(axis=1), vis_e.sum(axis=1)
        if ((A > 0).sum(axis=1) != n_a).any():
            raise RuntimeError("Видимые союзники в W не совпадают с числом видимых: проверьте данные")
        tp = np.zeros((n, 5))
        for j in range(5):
            tp[rows, ap[:, j] - 1] = at[:, j]
        parts = [B_sys, B_dbl, np.column_stack([t_i, n_a, n_e, n_do, n_de, tp])]
        if ex.has_pr:
            apr, epr = sd.ally_pr[idx], sd.enemy_pr[idx]
            self_r = np.nanmax(np.where(slot_p, apr, np.nan), axis=1)
            all_m = np.nanmean(np.hstack([apr, epr]), axis=1)
            feats = np.column_stack([
                self_r,
                np.nanmean(np.where(slot_p, np.nan, apr), axis=1),
                np.nanmean(epr, axis=1),
                self_r - all_m,
                (~np.isnan(apr)).sum(axis=1) + (~np.isnan(epr)).sum(axis=1),
            ])
            parts.append(np.nan_to_num(feats, nan=-1.0))
        extra = np.hstack(parts).astype(np.float32)
        pick_out = t_i
    else:
        for s in range(5):
            k = ~slot_p[:, s] if mask_slot else np.ones(n, dtype=bool)
            A[rows[k], np.searchsorted(all_heroes, ah[k, s])] = ap[k, s]
            E[rows, np.searchsorted(all_heroes, eh[:, s])] = ep[:, s]
        A = np.delete(A, target_col, axis=1)
        E = np.delete(E, target_col, axis=1)

        if mask_slot:
            cnt = (A > 0).sum(axis=1)
            if cnt.min() != 4 or cnt.max() != 4:
                raise RuntimeError(
                    f"В W должно быть ровно 4 союзника в каждой строке, а есть {np.unique(cnt)}. "
                    f"Структура W различается между treated и контролем - утечка T в W.")

    T = ((ah == hero_id) & slot_p).any(axis=1).astype(int)
    imp_self = np.nanmax(np.where(slot_p, ai, np.nan), axis=1)
    imp_ally = np.nanmean(np.where(slot_p, np.nan, ai), axis=1)

    return {
        "match_id": common["match_id"][idx],
        "rank": common["rank"][idx],
        "duration": common["duration"][idx],
        "win": sd.win[idx],
        "T": T,
        "is_dire": np.full(n, int(sd.side == "dire")),
        "pick": pick_out,
        "W": (np.hstack([A, E]) if extra is None else np.hstack([A, E, extra])).astype(np.float32),
        "imp_ally": imp_ally,
        "imp_self": imp_self,
    }


def concat_tables(tables, seed=42):
    out = {}
    for k in tables[0]:
        out[k] = np.vstack([t[k] for t in tables]) if k == "W" else np.concatenate([t[k] for t in tables])
    perm = np.random.default_rng(seed).permutation(len(out["T"]))
    return {k: v[perm] for k, v in out.items()}


def build_side_table(sdata, side, hero_id, position, all_heroes, target_col, common):
    sd = sdata[side]
    keep, _ = select_rows(sd, hero_id, position)
    unav = int(sd.ex.unavail(hero_id)[sd.valid].sum()) if (sd.ex is not None and WMODE == "draft") else 0
    print(f"  {side}: валидных команд {int(sd.valid.sum()):,}, в слоте {int(keep.sum()):,}"
          + (f" (герой в бане: {unav:,} матчей, не используются)" if unav and not KEEP_X_BANNED else ""))
    return build_table(sd, np.flatnonzero(keep), hero_id, position, all_heroes, target_col, common)


def build_pooled_table(sdata, hero_id, position, all_heroes, target_col, common, seed=42):
    keep_r, T_r = select_rows(sdata["radiant"], hero_id, position)
    keep_d, T_d = select_rows(sdata["dire"], hero_id, position)

    both = np.flatnonzero(keep_r & ~T_r & keep_d & ~T_d)
    to_dire = np.random.default_rng(seed).random(len(both)) < 0.5
    keep_r = keep_r.copy()
    keep_d = keep_d.copy()
    keep_r[both[to_dire]] = False
    keep_d[both[~to_dire]] = False

    print(f"  pooled: radiant {int(keep_r.sum()):,} + dire {int(keep_d.sum()):,} строк")
    tr = build_table(sdata["radiant"], np.flatnonzero(keep_r), hero_id, position,
                     all_heroes, target_col, common)
    td = build_table(sdata["dire"], np.flatnonzero(keep_d), hero_id, position,
                     all_heroes, target_col, common)
    return concat_tables([tr, td], seed)


# ============================================================
# DML
# ============================================================
def _estimator(kind):
    from catboost import CatBoostClassifier, CatBoostRegressor
    from econml.dml import LinearDML

    kw = dict(iterations=ITERS, depth=DEPTH, learning_rate=LR,
              verbose=0, random_seed=42, thread_count=N_JOBS)
    model_y = CatBoostRegressor(**kw) if kind == "reg" else CatBoostClassifier(**kw)
    return LinearDML(
        model_y=model_y,
        model_t=CatBoostClassifier(**kw),
        discrete_treatment=True,
        discrete_outcome=(kind == "bin"),
        cv=CV,
        random_state=42,
    )


def fit_dml(X, W, T, Y, kind, label, X_treated, side_col=None):
    n1 = int(T.sum())
    print(f"\n  Модель: {label} (n={len(T):,}, treated={n1:,})")
    t0 = time.time()
    est = _estimator(kind)
    est.fit(Y, T, X=X, W=W)

    eff = np.ravel(est.effect(X=X))
    ate = float(eff.mean())
    try:
        inf = est.ate_inference(X=X)
        lo, hi = inf.conf_int_mean()
        lo = float(np.ravel(lo)[0])
        hi = float(np.ravel(hi)[0])
        se = float(np.ravel(inf.stderr_mean)[0])
    except Exception as e:
        print(f"    ate_inference упал: {e} (SE ниже приблизительный)")
        se = float(eff.std() / np.sqrt(len(eff)))
        lo, hi = ate - 1.96 * se, ate + 1.96 * se

    out = {"ate": ate, "se": se, "ci_lo": lo, "ci_hi": hi,
           "cate_treated": np.ravel(est.effect(X=X_treated))}

    msg = f"    ATE = {ate:+.4f}, SE = {se:.4f}, CI = [{lo:+.4f}, {hi:+.4f}]"
    if side_col is not None:
        try:
            ci = est.coef__inference()
            pe = np.ravel(ci.point_estimate)[side_col]
            sc = np.ravel(ci.stderr)[side_col]
            pv = np.ravel(ci.pvalue())[side_col]
            out["side_coef"], out["side_se"], out["side_p"] = float(pe), float(sc), float(pv)
            msg += f" | dire-radiant = {pe:+.4f} (SE {sc:.4f}, p={pv:.3f})"
        except Exception as e:
            print(f"    coef__inference упал: {e}")
    print(msg + f", {time.time() - t0:.0f}с")
    return out


def run_slot(tbl, hero_id, hero_name, label, position, out_dir, pooled):
    T = tbl["T"]
    n, n1 = len(T), int(T.sum())
    print(f"\n{'=' * 64}\n  {label.upper()} | {hero_name} | pos{position}\n{'=' * 64}")
    if n < MIN_ROWS or n1 < MIN_TREATED:
        print(f"  мало данных (строк {n}, treated {n1}), пропускаю")
        return

    rank = tbl["rank"].astype(np.float32)
    if pooled:
        X = np.column_stack([rank, tbl["is_dire"].astype(np.float32)])
        side_col = 1
    else:
        X = rank.reshape(-1, 1)
        side_col = None
    W = tbl["W"]
    treated = T == 1

    duration, win = tbl["duration"], tbl["win"]
    imp_ally, imp_self = tbl["imp_ally"], tbl["imp_self"]
    has_ally, has_self = ~np.isnan(imp_ally), ~np.isnan(imp_self)

    specs = [
        ("duration", "reg", (duration / 60.0).astype(np.float32), None),
        ("is_long", "bin", (duration >= MID_MAX).astype(int), None),
        ("win", "bin", win.astype(int), None),
        ("short", "bin", ((win == 1) & (duration < SHORT_MAX)).astype(int), None),
        ("mid", "bin", ((win == 1) & (duration >= SHORT_MAX) & (duration < MID_MAX)).astype(int), None),
        ("long", "bin", ((win == 1) & (duration >= MID_MAX)).astype(int), None),
        ("imp_ally_mean", "reg", imp_ally.astype(np.float32), has_ally),
        ("imp_self", "reg", imp_self.astype(np.float32), has_self),
    ]

    if WMODE == "draft":
        pk = tbl["pick"]
        print(f"  ход пика (0..9): treated {pk[treated].mean():.2f} | контроль {pk[~treated].mean():.2f}")
    imp_t = float(np.nanmean(imp_self[treated])) if has_self[treated].any() else np.nan
    imp_o = float(np.nanmean(imp_self[~treated])) if has_self[~treated].any() else np.nan
    print(f"  строк: {n:,}, treated {n1:,} ({T.mean():.2%}), win mean {win.mean():.2%}")
    print(f"  IMP (описательно): герой {imp_t:.2f} | заменённый на P {imp_o:.2f} | разница {imp_t - imp_o:+.2f}")

    row = {
        "hero_id": hero_id, "hero_name": hero_name, "side": label, "position": position,
        "n_total": n, "n_treated": n1, "n_control": n - n1,
        "imp_target_mean": imp_t, "imp_target_n": int(has_self[treated].sum()),
        "imp_other_mean": imp_o, "imp_diff_vs_other": imp_t - imp_o,
    }
    cate = {"match_id": tbl["match_id"][treated], "rank_num": tbl["rank"][treated],
            "is_dire": tbl["is_dire"][treated]}

    for name, kind, y, mask in specs:
        cols = [f"ate_{name}", f"se_{name}", f"ci_lo_{name}", f"ci_hi_{name}"]
        if mask is None:
            m = np.ones(n, dtype=bool)
        else:
            m = mask
            if m.sum() < MIN_SUBSET or T[m].sum() < MIN_SUBSET_T or (T[m] == 0).sum() < MIN_SUBSET_T:
                print(f"\n  Модель: {name} - мало наблюдений с IMP, пропускаю")
                for c in cols:
                    row[c] = np.nan
                cate[f"cate_{name}"] = np.full(n1, np.nan, dtype=np.float32)
                continue
        res = fit_dml(X[m], W[m], T[m], y[m], kind, name, X[treated], side_col)
        row[cols[0]], row[cols[1]], row[cols[2]], row[cols[3]] = res["ate"], res["se"], res["ci_lo"], res["ci_hi"]
        cate[f"cate_{name}"] = res["cate_treated"]
        if side_col is not None:
            row[f"side_coef_{name}"] = res.get("side_coef", np.nan)
            row[f"side_se_{name}"] = res.get("side_se", np.nan)
            row[f"side_p_{name}"] = res.get("side_p", np.nan)

    row["sum_check"] = row["ate_short"] + row["ate_mid"] + row["ate_long"] - row["ate_win"]

    pbar = float(win.mean())
    naive = np.sqrt(pbar * (1 - pbar) * (1.0 / n1 + 1.0 / (n - n1)))
    row["se_inflation_win"] = row["se_win"] / naive
    flag = "  <-- ПЛОХОЕ ПЕРЕКРЫТИЕ, оценке не доверять" if row["se_inflation_win"] > INFLATION_WARN else ""
    print(f"\n  se_inflation_win = {row['se_inflation_win']:.2f}{flag}")

    out_dir = Path(out_dir)
    (out_dir / "cate").mkdir(parents=True, exist_ok=True)
    cate_path = out_dir / "cate" / f"cate_{hero_id}_{label}_pos{position}.csv"
    pd.DataFrame(cate).to_csv(cate_path, index=False)
    print(f"  CATE (treated): {cate_path} ({n1:,} строк)")
    save_append(out_dir / f"results_dml_{label}.csv", pd.DataFrame([row]),
                ["hero_id", "side", "position"])


# ============================================================
# ГЛАВНЫЙ ЦИКЛ
# ============================================================
REQUIRED = ["match_id", "rank_num", "radiant_win", "duration"] + [
    f"{s}_{k}_{i}" for s in SIDES for k in ("hero", "pos", "imp") for i in range(1, 6)]


def load_wide(wide, extras):
    print(f"Загружаю {wide}...")
    df = pd.read_csv(wide)
    print(f"Матчей: {len(df):,}")
    need = list(REQUIRED)
    if WMODE == "draft":
        need += [f"{s}_pick_index_{i}" for s in SIDES for i in range(1, 6)]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise SystemExit(f"В {wide} нет колонок: {missing}")
    if WMODE == "draft":
        ex = pd.read_csv(extras, dtype={"sys_bans": str, "dbl": str})
        df = df.merge(ex, on="match_id", how="left", validate="one_to_one")
        print(f"Extras: баны есть у {int(df['bans_ok'].fillna(0).sum()):,} из {len(df):,} матчей, "
              f"даблпики у {int(df['dbl'].fillna('').ne('').sum()):,}")
    return df


def make_sdata(df):
    hero_cols = [f"{s}_hero_{i}" for s in SIDES for i in range(1, 6)]
    all_heroes = np.array(sorted({int(h) for c in hero_cols for h in df[c].dropna().unique() if h > 0}))
    ex = Extras(df, all_heroes) if WMODE == "draft" else None
    sdata = {s: SideData(df, s, ex) for s in SIDES}
    common = {
        "match_id": df["match_id"].to_numpy(),
        "rank": pd.to_numeric(df["rank_num"], errors="coerce").to_numpy(dtype=float),
        "duration": pd.to_numeric(df["duration"], errors="coerce").to_numpy(dtype=float),
    }
    return sdata, common, all_heroes


def main():
    global ITERS, DEPTH, CV, WMODE, KEEP_X_BANNED, USE_PRANKS
    ap = argparse.ArgumentParser()
    ap.add_argument("heroes", nargs="*", type=int)
    ap.add_argument("--positions", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--sides", nargs="*", default=list(SIDES), choices=list(SIDES))
    ap.add_argument("--mode", choices=["side", "pooled", "both"], default="both")
    ap.add_argument("--default-hero", type=int, default=31)
    ap.add_argument("--wide", type=Path, default=DEFAULT_WIDE)
    ap.add_argument("--heroes-json", type=Path, default=DEFAULT_HEROES)
    ap.add_argument("--w", choices=["draft", "full"], default="draft",
                    help="draft - только видимое при пике; full - финальный состав")
    ap.add_argument("--extras", type=Path, default=DATA_DIR / ("draft_extras.csv"),
                    help="баны/даблпики/ранги игроков (prepare_extras.py)")
    ap.add_argument("--keep-x-banned", action="store_true", help="не исключать матчи, где герой в бане")
    ap.add_argument("--no-player-ranks", action="store_true", help="не использовать ранги игроков")
    ap.add_argument("--rank-group", choices=["all", "low", "mid", "high"], default="all",
                    help="фильтр по группе рангов (2-3, 4-5, 6-7)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fast", action="store_true", help="быстрый тест: меньше деревьев")
    args = ap.parse_args()

    WMODE = args.w
    KEEP_X_BANNED = args.keep_x_banned
    USE_PRANKS = not args.no_player_ranks
    if args.out is None:
        args.out = DEFAULT_OUT if WMODE == "draft" else DEFAULT_OUT_FULL
    print(f"Режим W: {WMODE}; результаты: {args.out}")
    if args.fast:
        ITERS, DEPTH, CV = 60, 4, 2

    hero_ids = args.heroes or [args.default_hero]
    heroes = load_heroes(args.heroes_json)
    for h in hero_ids:
        if h not in heroes:
            raise SystemExit(f"Герой {h} не найден в heroes.json")

    df = load_wide(args.wide, args.extras)

    # Фильтр по группе рангов
    if args.rank_group != "all":
        lo, hi = RANK_GROUPS[args.rank_group]
        df = df[(df["rank_num"] >= lo) & (df["rank_num"] <= hi)].copy()
        print(f"Фильтр по рангам: {args.rank_group} ({lo}-{hi}), осталось {len(df):,} матчей")
        args.out = args.out / f"rank_{args.rank_group}"
        print(f"Результаты: {args.out}")

    sdata, common, all_heroes = make_sdata(df)
    for s_ in SIDES:
        print(f"  {s_}: валидных команд {int(sdata[s_].valid.sum()):,} из {len(df):,}")
    print(f"Героев в данных: {len(all_heroes)}")

    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for h in hero_ids:
        if h not in all_heroes:
            print(f"Герой {h} ({heroes[h]}) не встречается в матчах, пропускаю")
            continue
        target_col = int(np.searchsorted(all_heroes, h))
        for pos in args.positions:
            if args.mode in ("side", "both"):
                for side in args.sides:
                    tbl = build_side_table(sdata, side, h, pos, all_heroes, target_col, common)
                    run_slot(tbl, h, heroes[h], side, pos, args.out, pooled=False)
            if args.mode in ("pooled", "both"):
                tbl = build_pooled_table(sdata, h, pos, all_heroes, target_col, common)
                run_slot(tbl, h, heroes[h], "pooled", pos, args.out, pooled=True)

    print(f"\nГотово за {(time.time() - t0) / 60:.1f} мин. Результаты: {args.out}")


if __name__ == "__main__":
    main()