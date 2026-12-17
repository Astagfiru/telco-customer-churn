"""Measure local /predict requests. Run against a freshly started server."""
import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter

import httpx


def measure(client, profiles, title):
    timings = []
    hits = 0
    for row in profiles:
        start = perf_counter()
        result = client.post("/predict", json=row).raise_for_status().json()
        elapsed = 1000 * (perf_counter() - start)
        stages = result["stages"]
        hits += "CACHE" in stages[3]["name"]
        timings.append([elapsed, result["latency_ms"], *(stage["ms"] for stage in stages)])

    print(f"\n{title}  ·  запросов {len(timings)}  ·  из кэша {hits}")
    print(f"{'Этап':<24}{'Медиана, мс':>14}{'P95, мс':>14}")
    labels = ["HTTP", "Сервер", "Ввод", "Признаки", "Scaler / OHE", "Инференс", "SHAP и решение"]
    for name, values in zip(labels, zip(*timings)):
        p95 = sorted(values)[int(.95 * len(values)) - 1]
        print(f"{name:<24}{median(values):>14.3f}{p95:>14.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    data = Path(__file__).resolve().parents[1] / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    with data.open(encoding="utf-8-sig", newline="") as stream:
        rows = [
            {k: v for k, v in row.items() if k not in ("customerID", "Churn") and v.strip()}
            for row in csv.DictReader(stream)
        ]

    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", trust_env=False, timeout=30) as client:
        for row in rows[:10]:
            client.post("/predict", json=row).raise_for_status()
        measure(client, rows[100:200], "100 профилей из CSV")
        examples = client.get("/meta").raise_for_status().json()["presets"]
        profiles = [item["data"] for item in examples.values()][:3]
        measure(client, profiles * 20, "Три повторяющихся профиля API")


if __name__ == "__main__":
    main()
