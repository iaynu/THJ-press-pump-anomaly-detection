import pandas as pd

import run


def test_predict_creates_custom_output_directory(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    (models / "final_system.pkl").touch()
    monkeypatch.setattr(run, "MODELS", str(models))
    monkeypatch.setattr(run, "RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(run.pickle, "load", lambda _: object())
    monkeypatch.setattr(run, "read_csv", lambda _: pd.DataFrame())

    class Analysis:
        rows = pd.DataFrame({
            "TimeStamp": ["2024-01-01"],
            "row_status": ["분석"], "segment_id": [0], "segment_rows": [8],
            "judged_directly": [True], "p_joint": [0.1], "p_current": [0.2],
            "normal_percentile": [0.99], "rarity": [0.01], "level": [2],
            "level_name": ["경고"], "trend_warning": [False], "pred_label": [1],
            "diagnosis": ["진동형"],
        })
        counts = {key: 0 for key in ("rows_total", "rows_analyzed", "rows_duplicate", "rows_invalid",
                                     "segments", "seg_normal", "seg_attention", "seg_warning")}

    monkeypatch.setattr(run, "analyze", lambda *_: Analysis())
    output = tmp_path / "new" / "nested" / "predictions.csv"

    run.predict("input.csv", str(output))

    assert output.is_file()
