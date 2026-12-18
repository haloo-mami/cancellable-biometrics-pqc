"""Analytic regression checks for the separate, abstract finite model."""

from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools.check_finite_model import (LifecycleState, check_collisions, check_equality_leakage,
                                      check_lifecycle, check_xor_preimages, equality_pattern,
                                      lifecycle_step, output_distribution)


def _fraction(value):
    return Fraction(value["numerator"], value["denominator"])


def test_known_single_function_table_distributions():
    # Four binary-output tables: the repeated input is equal with certainty;
    # different inputs are independent, including accidental equal outputs.
    assert output_distribution(((0,), (0,)), 1) == Counter({(0, 0): 2, (1, 1): 2})
    assert output_distribution(((0,), (1,)), 1) == Counter({(0, 0): 1, (0, 1): 1,
                                                         (1, 0): 1, (1, 1): 1})


def test_same_pattern_renaming_and_block_domain_separation():
    original = ((0, 0), (0, 1), (1, 0))
    renamed = ((1, 0), (1, 1), (0, 0))
    assert equality_pattern(original) == equality_pattern(renamed)
    assert output_distribution(original, 1) == output_distribution(renamed, 1)
    # Cross-block equality of the numerical codes has no significance because
    # the block index belongs to the random-function input domain.
    assert output_distribution(((0, 0),), 1) == output_distribution(((0, 1),), 1)


def test_changed_equality_pattern_is_detected():
    repeated, changed = ((0,), (0,)), ((0,), (1,))
    assert equality_pattern(repeated) != equality_pattern(changed)
    assert output_distribution(repeated) != output_distribution(changed)
    result = check_equality_leakage(2)
    assert result["passed"]
    assert result["equality_pattern_classes"] == 16
    assert result["same_pattern_pairs_checked"] == 96
    assert result["different_pattern_class_pairs_checked"] == 120
    assert result["matrix_table_evaluations"] == 16384
    assert _fraction(result["leakage_witness"]["total_variation_distance"]) == Fraction(3, 4)


@pytest.mark.parametrize("tag_bits", [1, 2])
def test_collision_probability_and_independent_two_block_union(tag_bits):
    result = check_collisions(tag_bits)
    one = Fraction(1, 1 << tag_bits)
    assert result["tables_enumerated"] == (1 << tag_bits) ** 4
    assert result["passed"]
    assert _fraction(result["single_block_collision_probability"]) == one
    assert _fraction(result["either_block_collision_probability"]) == 2 * one - one * one
    assert _fraction(result["two_block_union_bound"]) == 2 * one


def test_xor_preimage_counts_include_bijective_and_lossy_cases():
    result = check_xor_preimages()
    assert result["passed"] and result["inputs_enumerated"] == 682
    cases = {(case["bits_per_block"], case["sector_size"]): case for case in result["cases"]}
    assert cases[2, 1]["preimages_per_output"] == [1] * 4
    assert cases[2, 3]["preimages_per_output"] == [16] * 4
    assert cases[3, 3]["preimages_per_output"] == [64] * 8


def test_model_consumes_even_failed_responses_and_rejects_replay():
    state, _ = lifecycle_step(LifecycleState(), ("issue", 0))
    consumed, accepted = lifecycle_step(state, ("respond", 0, 1, False, True))
    assert not accepted and consumed.consumed == {0} and not consumed.pending
    replay, accepted = lifecycle_step(consumed, ("respond", 0, 1, True, True))
    assert replay == consumed and not accepted
    reissued, _ = lifecycle_step(consumed, ("issue", 0))
    assert reissued == consumed


def test_model_rotated_versions_and_current_challenges():
    old, _ = lifecycle_step(LifecycleState(), ("issue", 0))
    rotated, _ = lifecycle_step(old, ("rotate",))
    _, accepted = lifecycle_step(rotated, ("respond", 0, 1, True, True))
    assert not accepted and rotated.version == 2
    current, _ = lifecycle_step(rotated, ("issue", 1))
    _, accepted = lifecycle_step(current, ("respond", 1, 2, True, True))
    assert accepted
    _, accepted = lifecycle_step(current, ("respond", 1, 1, True, True))
    assert not accepted


def test_model_exhaustion_has_nonvacuous_acceptance_replay_and_rotation_checks():
    result = check_lifecycle(max_version=2, challenge_ids=1)
    assert result["passed"]
    assert result["transitions_enumerated"] == result["reachable_states"] * result["actions_per_state"]
    assert result["accepted_response_transitions"] > 0
    assert result["immediate_replay_rejections_checked"] > 0
    assert result["stale_response_rejections_after_rotation_checked"] > 0
    assert result["stale_or_inactive_response_rejections_checked"] > 0


@pytest.mark.parametrize("vectors", [[], [()], [(0,), (0, 1)], [(2,)]])
def test_invalid_code_matrices_are_rejected(vectors):
    with pytest.raises(ValueError):
        equality_pattern(vectors)


def test_cli_json_preserves_scope_and_optional_output(tmp_path):
    script = Path(__file__).resolve().parents[1] / "tools" / "check_finite_model.py"
    output = tmp_path / "finite.json"
    completed = subprocess.run([sys.executable, str(script), "--tag-bits", "1", "--output", str(output)],
                               capture_output=True, text=True, check=True)
    result = json.loads(completed.stdout)
    assert result == json.loads(output.read_text(encoding="utf-8"))
    assert result["all_checks_passed"]
    assert "Abstract finite model" in result["scope"]
    assert "Does not execute TaggedVault" in result["scope"]
    assert "NOT a machine-checked cryptographic security proof" in result["scope"]
    assert result["parameters"]["tag_bits"] == 1
