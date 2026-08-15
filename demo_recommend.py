"""Demo executável da política adaptativa do Datathon Fase 05."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from datathon_fase5.policies.decision import (
    append_decision_log,
    decide_offer,
)


DEMO_CONTEXT = {
    "customer_ref": "BM-DEMO-001",
    "age": 44,
    "job": "management",
    "marital": "married",
    "education": "university.degree",
    "default": "no",
    "housing": "no",
    "loan": "no",
    "contact": "cellular",
    "month": "may",
    "day_of_week": "mon",
    "campaign": 1,
    "pdays": 999,
    "previous": 1,
    "poutcome": "success",
    "emp.var.rate": 1.1,
    "cons.price.idx": 93.994,
    "cons.conf.idx": -36.4,
    "euribor3m": 4.857,
    "nr.employed": 5191.0,
}


def main() -> None:
    """Executa uma recomendação demonstrável e auditável."""
    decision = decide_offer(DEMO_CONTEXT)

    append_decision_log(
        decision=decision,
        context=DEMO_CONTEXT,
    )

    print()
    print("=" * 60)
    print(" DATATHON FASE 05 - DEMO DE RECOMENDACAO ADAPTATIVA")
    print("=" * 60)
    print(f"Cliente tecnico : {DEMO_CONTEXT['customer_ref']}")
    print(f"Politica        : {decision['policy']}")
    print(f"Versao          : {decision['policy_version']}")
    print(f"Oferta          : {decision['offer_id']}")
    print(
        f"Media posterior : "
        f"{decision['posterior_mean_reward']:.4f}"
    )
    print(
        f"Aprovacao humana: "
        f"{decision['requires_human_approval']}"
    )

    print("Reason codes:")
    for reason in decision["reason_codes"]:
        print(f"  - {reason}")

    print("=" * 60)
    print()


if __name__ == "__main__":
    main()