"""Rebuild data.js from model_artifacts.json and ecommerce_customers.csv."""
import json
import pandas as pd

with open("model_artifacts.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

df = pd.read_csv("ecommerce_customers.csv")
if "Time on App" in df.columns:
    df["Time on App"] = df["Time on App"].fillna(df["Time on App"].median())
df["App_to_Web_Ratio"] = (df["Time on App"] / df["Time on Website"].clip(lower=0.1)).round(4)
df["Engagement_Score"] = (df["Avg. Session Length"] * df["Length of Membership"]).round(2)

customers = [
    {
        "Email": str(r["Email"]),
        "Address": str(r["Address"]),
        "Avatar": str(r["Avatar"]),
        "Avg. Session Length": round(float(r["Avg. Session Length"]), 4),
        "Time on App": round(float(r["Time on App"]), 4),
        "Time on Website": round(float(r["Time on Website"]), 4),
        "Length of Membership": round(float(r["Length of Membership"]), 4),
        "Yearly Amount Spent": round(float(r["Yearly Amount Spent"]), 2),
        "App_to_Web_Ratio": float(r["App_to_Web_Ratio"]),
        "Engagement_Score": float(r["Engagement_Score"]),
    }
    for _, r in df.iterrows()
]

meta_compact = {k: v for k, v in meta.items() if k != "sample_records"}
with open("data.js", "w", encoding="utf-8") as f:
    f.write("window.CLV_MODEL_META = " + json.dumps(meta_compact, separators=(",", ":")) + ";\n")
    f.write("window.CLV_CUSTOMERS = " + json.dumps(customers, separators=(",", ":")) + ";\n")

print(f"Updated data.js with {len(customers)} customers.")
