import pandas as pd
import os

dataset_dir = '/home/trnmah/programming/thesis/demo/Glicko/dataset'
files = ['Country.csv', 'League.csv', 'Team.csv', 'Player.csv', 'Team_Attributes.csv', 'Player_Attributes.csv', 'Premier_League_Match.csv']

for fname in files:
    fpath = os.path.join(dataset_dir, fname)
    size = os.path.getsize(fpath)
    size_str = f'{size / (1024*1024):.1f} MB' if size > 1024*1024 else f'{size / 1024:.1f} KB'

    df = pd.read_csv(fpath)

    print('=' * 80)
    print(f'FILE: {fname} ({size_str})')
    print(f'ROWS: {len(df):,}  |  COLUMNS: {len(df.columns)}')
    print('=' * 80)

    print('Column Name                              Dtype       Nulls    Null%')
    print('-' * 75)
    for col in df.columns:
        nulls = int(df[col].isnull().sum())
        pct = nulls / len(df) * 100
        null_info = f'{nulls:>6}   {pct:5.1f}%' if nulls > 0 else '     0    0.0%'
        print(f'  {col:38s}  {str(df[col].dtype):10s}  {null_info}')

    dups = int(df.duplicated().sum())
    if dups > 0:
        print(f'\n  WARNING: {dups} duplicate rows!')
    else:
        print(f'\n  No duplicate rows.')

    print()
