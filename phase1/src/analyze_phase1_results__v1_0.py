import pandas as pd
from collections import defaultdict

print("[INFO] Loading predictions from: predictions_gcptranse_with_transe.csv")

# Load with proper column names
df = pd.read_csv("predictions_gcptranse_with_transe.csv")

# Normalize column names
df['Head'] = df['Head'].str.strip()
df['Tail'] = df['Tail'].str.strip()

# Load APT-relevant CWEs
apt_cwes = set([
    "CWE-22", "CWE-74", "CWE-78", "CWE-79", "CWE-89", "CWE-94", "CWE-119", "CWE-120",
    "CWE-125", "CWE-134", "CWE-190", "CWE-200", "CWE-264", "CWE-269", "CWE-276",
    "CWE-284", "CWE-287", "CWE-306", "CWE-312", "CWE-319", "CWE-352", "CWE-362",
    "CWE-384", "CWE-416", "CWE-434", "CWE-502", "CWE-611"
])

# Group by each CVE (Head)
top_k = 5
cve_to_top_cwes = defaultdict(list)

for cve, group in df.groupby('Head'):
    top_preds = group.sort_values(by='TransEScore', ascending=False).head(top_k)
    apt_matches = top_preds['Tail'].isin(apt_cwes).sum()
    cve_to_top_cwes[cve] = {
        'total_top': top_k,
        'apt_count': apt_matches,
        'apt_cwes': top_preds[top_preds['Tail'].isin(apt_cwes)]['Tail'].tolist()
    }

# Summary statistics
total_cves = len(cve_to_top_cwes)
detected_apt = sum(1 for result in cve_to_top_cwes.values() if result['apt_count'] > 0)

print(f"[RESULT] Total CVEs evaluated: {total_cves}")
print(f"[RESULT] CVEs with at least one APT-relevant CWE in top-{top_k}: {detected_apt}")
print(f"[RESULT] Detection Rate: {(detected_apt / total_cves) * 100:.2f}%")

# Optional: save detailed results to CSV
detailed_rows = []
for cve, data in cve_to_top_cwes.items():
    detailed_rows.append({
        'CVE': cve,
        'APT_CWE_Count': data['apt_count'],
        'APT_CWEs': '; '.join(data['apt_cwes']),
    })

pd.DataFrame(detailed_rows).to_csv("apt_detection_summary_phase1_reproduced.csv", index=False)
print("[DONE] Summary saved to apt_detection_summary_phase1_reproduced.csv")
