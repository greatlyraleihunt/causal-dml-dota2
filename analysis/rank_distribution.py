# rank_distribution.py - быстрый взгляд на распределение матчей
# по группам рангов (удобно перед разбиением на low/mid/high).

import pandas as pd

from config import WIDE_PATH as WIDE_CSV

def main():
    df = pd.read_csv(WIDE_CSV, usecols=["rank_num"])
    print(f"Всего матчей: {len(df):,}")
    df["group"] = pd.cut(df["rank_num"], bins=[0, 3, 5, 7, 8],
                         labels=["low (2-3)", "mid (4-5)", "high (6-7)", "out (1,8)"])
    print("\nРаспределение по группам:")
    for g, cnt in df["group"].value_counts().sort_index().items():
        print(f"  {g:<12}: {cnt:>8,} ({cnt/len(df)*100:>5.1f}%)")
    print("\nРаспределение по рангам:")
    for r, cnt in df["rank_num"].value_counts().sort_index().items():
        print(f"  ранг {int(r)}: {cnt:>8,}")


if __name__ == "__main__":
    main()
