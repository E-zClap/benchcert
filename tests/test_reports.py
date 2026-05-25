import json

import pandas as pd

from benchcert import audit_dataframe
from benchcert.reports import write_audit_report


def test_write_audit_report(tmp_path):
    data = pd.DataFrame(
        {
            "score": ["high", "high", "low"],
            "action": ["deploy", "hold", "hold"],
        }
    )
    result = audit_dataframe(data, evidence_columns=["score"], action_column="action")

    paths = write_audit_report(result, tmp_path)

    assert paths["summary"].exists()
    assert paths["fiber_table"].exists()
    assert paths["ambiguous_cases"].exists()
    assert paths["html"].exists()
    assert json.loads(paths["summary"].read_text(encoding="utf-8"))["summary"]["mixed_fibers"] == 1

