"""Smoke-test a running service: python test_service.py [base_url]"""

import json
import sys

import requests

LOW_RISK = {
    "male": 0,
    "age": 36,
    "education": 3,
    "current_smoker": 0,
    "cigs_per_day": 0,
    "bp_meds": 0,
    "prevalent_stroke": 0,
    "prevalent_hyp": 0,
    "diabetes": 0,
    "tot_chol": 180,
    "sys_bp": 112,
    "dia_bp": 72,
    "bmi": 21.8,
    "heart_rate": 70,
    "glucose": 76,
}

HIGH_RISK = {
    "male": 1,
    "age": 54,
    "education": 2,
    "current_smoker": 1,
    "cigs_per_day": 15,
    "bp_meds": 0,
    "prevalent_stroke": 0,
    "prevalent_hyp": 1,
    "diabetes": 1,
    "tot_chol": 240,
    "sys_bp": 148,
    "dia_bp": 92,
    "bmi": 22.6,
    "heart_rate": 78,
    "glucose": 135,
}


def show(title, response):
    print(f"{title} -> HTTP {response.status_code}")
    print(json.dumps(response.json(), indent=2))
    assert response.status_code == 200, f"{title} failed"
    return response.json()


def main():
    base_url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:9696"

    health = show("GET /health", requests.get(f"{base_url}/health", timeout=10))
    assert health["status"] == "ok"

    for expected, patient in (("low", LOW_RISK), ("high", HIGH_RISK)):
        result = show(
            f"POST /predict ({expected}-risk profile)",
            requests.post(f"{base_url}/predict", json=patient, timeout=10),
        )
        assert result["risk_level"] == expected

    print("All checks passed.")


if __name__ == "__main__":
    main()
