def select_best_candidate(candidates: list[dict]) -> dict:
    return min(candidates, key=lambda c: c["val_log_loss"])


def test_select_best_candidate_picks_lowest_log_loss():
    candidates = [
        {"name": "c_0.1", "val_log_loss": 0.54},
        {"name": "c_1.0", "val_log_loss": 0.49},
    ]
    winner = select_best_candidate(candidates)
    assert winner["name"] == "c_1.0"
