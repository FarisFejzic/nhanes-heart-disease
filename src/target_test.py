import pandas as pd
import numpy as np

def target_test(mcq_file_path):
    
    df = pd.read_sas(mcq_file_path)

    target_cols = ['MCQ160B', 'MCQ160C', 'MCQ160D', 'MCQ160E']

    df['Heart_Disease'] = np.nan

    has_disease = (df[target_cols] == 1).any(axis=1)

    no_disease = (df[target_cols] == 2).all(axis=1)

    df.loc[has_disease, 'Heart_Disease'] = 1
    df.loc[no_disease, 'Heart_Disease'] = 0

    df_clean = df.dropna(subset=['Heart_Disease']).copy()

    counts = df_clean['Heart_Disease'].value_counts()
    
    print(f"Total valid respondents: {len(df_clean)}")
    print("-" * 30)
    print(f"People WITHOUT Heart Disease (0): {int(counts.get(0.0, 0))}")
    print(f"People WITH Heart Disease (1):    {int(counts.get(1.0, 0))}")
    

target_test('data/raw/P_MCQ.xpt')