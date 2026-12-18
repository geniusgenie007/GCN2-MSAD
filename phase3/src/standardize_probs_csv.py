import sys, os, pandas as pd
LABEL_CANDIDATES = ['y_true','label','y','target','gt','is_attack','attack','malicious','class']
SCORE_CANDIDATES = ['p1','prob','proba','prob1','score','pred','logit','y_score','attack_prob','prob_attack','p_attack']
def pick_cols(df):
    y = next((c for c in df.columns if c.lower() in LABEL_CANDIDATES), None)
    s = next((c for c in df.columns if any(k in c.lower() for k in SCORE_CANDIDATES)), None)
    if y is None or s is None:
        raise SystemExit(f'Could not infer columns; got {list(df.columns)}')
    return y, s
inp, out = sys.argv[1], sys.argv[2]
df = pd.read_csv(inp)
y, s = pick_cols(df)
os.makedirs(os.path.dirname(out), exist_ok=True)
df[[y, s]].rename(columns={y:'y_true', s:'p1'}).to_csv(out, index=False)
print("Wrote", out)
