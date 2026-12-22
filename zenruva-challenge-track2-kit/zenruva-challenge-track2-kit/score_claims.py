#!/usr/bin/env python3
"""
Track 2 scorer. Compares your predictions with the expected labels.

    python3 score_claims.py predictions.json bills/sample/labels.json

predictions.json is a list of objects, one per bill:
  {"file": "bill_001.jpg", "bill_date": "2026-07-14", "printed_total": 1520,
   "eligible_amount": 1220, "decision": "partial", "reasons": ["..."]}
We run the same script on the hidden test set after submissions close.
"""
import json, sys
def norm(x): return str(x).strip().lower() if x is not None else ""
def main(pred_path, gold_path):
    pred = {p["file"]: p for p in json.load(open(pred_path))}
    gold = json.load(open(gold_path))
    pts = {"fields_20": 0, "amount_15": 0, "decision_25": 0}
    n = len(gold)
    for g in gold:
        p = pred.get(g["file"], {})
        f = [norm(p.get(k)) == norm(g[k]) for k in ("bill_date", "bill_number", "patient_name", "provider_name")]
        try: f.append(abs(float(p.get("printed_total", -1)) - g["printed_total"]) < 1)
        except Exception: f.append(False)
        pts["fields_20"] += 20 * sum(f) / len(f) / n
        try: pts["amount_15"] += 15 * (abs(float(p.get("eligible_amount", -1)) - g["eligible_amount"]) < 1) / n
        except Exception: pass
        pts["decision_25"] += 25 * (norm(p.get("decision")) == g["decision"]) / n
    pts = {k: round(v, 1) for k, v in pts.items()}
    pts["auto_total_60"] = round(sum(pts.values()), 1)
    print(json.dumps(pts, indent=1))
    print("Auto score is 60 of 100. The other 40 come from your design note and demo.")
if __name__ == "__main__":
    main(*sys.argv[1:3])
