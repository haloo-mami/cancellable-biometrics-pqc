"""Exhaustive *finite sanity checks* of an idealized template-protection model.

This stdlib-only script does not execute TaggedVault, model HMAC, or prove
cryptographic security. Its random-function alphabet and lifecycle state space
are intentionally tiny. Equality patterns concern complete (block, code)
inputs, so equal code values at different block indices are domain separated.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path


SCOPE = (
    "Abstract finite model; exhaustive bounded sanity checks only. "
    "Does not execute TaggedVault and is NOT a machine-checked cryptographic security proof."
)


def exact(value: Fraction | int) -> dict:
    value = Fraction(value)
    return {"numerator": value.numerator, "denominator": value.denominator,
            "fraction": str(value)}


def _matrix(vectors):
    rows = tuple(tuple(row) for row in vectors)
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Use a nonempty rectangular matrix of code vectors.")
    if any(value not in (0, 1) for row in rows for value in row):
        raise ValueError("The finite code alphabet is {0, 1}.")
    return rows


def equality_pattern(vectors) -> tuple:
    """Canonical input equality pattern, independently within each block."""
    rows = _matrix(vectors)
    columns = []
    for block in range(len(rows[0])):
        labels = {}
        column = []
        for row in rows:
            labels.setdefault(row[block], len(labels))
            column.append(labels[row[block]])
        columns.append(tuple(column))
    return tuple(columns)


def output_distribution(vectors, tag_bits=2) -> Counter:
    """Enumerate every independent random-function table F(block, code)."""
    rows = _matrix(vectors)
    if not 1 <= tag_bits <= 3 or len(rows[0]) > 2 or len(rows) > 3:
        raise ValueError("Finite checks support 1-3 tag bits, at most 2 blocks and 3 observations.")
    outputs = 1 << tag_bits
    distribution = Counter()
    for table in product(range(outputs), repeat=2 * len(rows[0])):
        transcript = tuple(table[2 * block + code]
                           for row in rows for block, code in enumerate(row))
        distribution[transcript] += 1
    return distribution


def check_equality_leakage(tag_bits=2) -> dict:
    classes = defaultdict(list)
    tables_per_matrix = (1 << tag_bits) ** 4
    for values in product((0, 1), repeat=6):
        vectors = tuple(tuple(values[2 * i:2 * i + 2]) for i in range(3))
        classes[equality_pattern(vectors)].append(output_distribution(vectors, tag_bits))
    same_pairs = different_pairs = 0
    same_passed = different_passed = True
    for distributions in classes.values():
        for first, second in combinations(distributions, 2):
            same_pairs += 1
            same_passed &= first == second
    for first, second in combinations((group[0] for group in classes.values()), 2):
        different_pairs += 1
        different_passed &= first != second

    repeated = output_distribution(((0,), (0,)), tag_bits)
    changed = output_distribution(((0,), (1,)), tag_bits)
    total = sum(repeated.values())
    repeated_equality = Fraction(sum(n for out, n in repeated.items() if out[0] == out[1]), total)
    changed_equality = Fraction(sum(n for out, n in changed.items() if out[0] == out[1]), total)
    distance = sum((abs(Fraction(repeated[out] - changed[out], total))
                    for out in repeated.keys() | changed.keys()), Fraction()) / 2
    expected_collision = Fraction(1, 1 << tag_bits)
    passed = (same_passed and different_passed and repeated_equality == 1
              and changed_equality == expected_collision and distance == 1 - expected_collision)
    return {
        "code_matrices": 64, "equality_pattern_classes": len(classes),
        "tables_per_matrix": tables_per_matrix,
        "matrix_table_evaluations": 64 * tables_per_matrix,
        "same_pattern_pairs_checked": same_pairs,
        "same_pattern_distributions_identical": bool(same_passed),
        "different_pattern_class_pairs_checked": different_pairs,
        "different_pattern_distributions_distinct": bool(different_passed),
        "leakage_witness": {
            "repeated_vectors": [[0], [0]], "changed_vectors": [[0], [1]],
            "tables_per_witness": total,
            "repeated_tag_equality_probability": exact(repeated_equality),
            "changed_tag_equality_probability": exact(changed_equality),
            "total_variation_distance": exact(distance),
        },
        "passed": bool(passed),
    }


def check_collisions(tag_bits=2) -> dict:
    outputs = 1 << tag_bits
    total = first = second = either = both = 0
    for a0, a1, b0, b1 in product(range(outputs), repeat=4):
        total += 1
        collision_a, collision_b = a0 == a1, b0 == b1
        first += collision_a
        second += collision_b
        either += collision_a or collision_b
        both += collision_a and collision_b
    one = Fraction(1, outputs)
    union = Fraction(either, total)
    passed = (Fraction(first, total) == Fraction(second, total) == one
              and Fraction(both, total) == one * one
              and union == 2 * one - one * one and union <= 2 * one)
    return {
        "tables_enumerated": total, "unequal_code_collision_counts_per_block": [first, second],
        "either_block_collision_count": either, "both_blocks_collision_count": both,
        "single_block_collision_probability": exact(Fraction(first, total)),
        "either_block_collision_probability": exact(union),
        "two_block_union_bound": exact(2 * one), "passed": bool(passed),
    }


def check_xor_preimages() -> dict:
    """Count unconstrained code-space preimages, not biometric preimages."""
    cases = []
    for bits, sector_size in product(range(1, 4), repeat=2):
        counts = Counter()
        for inputs in product(range(1 << bits), repeat=sector_size):
            folded = 0
            for value in inputs:
                folded ^= value
            counts[folded] += 1
        expected = 1 << (bits * (sector_size - 1))
        passed = len(counts) == 1 << bits and set(counts.values()) == {expected}
        cases.append({"bits_per_block": bits, "sector_size": sector_size,
                      "inputs_enumerated": sum(counts.values()),
                      "output_values": len(counts), "preimages_per_output": sorted(counts.values()),
                      "expected_preimages_per_output": expected, "passed": passed})
    return {"scope": "Unconstrained discrete code space; no embedding or hyperplane constraints.",
            "cases": cases, "inputs_enumerated": sum(case["inputs_enumerated"] for case in cases),
            "passed": all(case["passed"] for case in cases)}


@dataclass(frozen=True)
class LifecycleState:
    """One subject, trusted monotone version state, never-reused challenge IDs."""
    version: int = 1
    active: bool = True
    pending: tuple[tuple[int, int], ...] = ()
    consumed: frozenset[int] = frozenset()


def lifecycle_step(state, action, max_version=3):
    """A specification transition, not a call into the production vault.

    Response fields are (token, payload_version, authenticator_valid, match).
    Authenticators and biometric matching are Boolean inputs, not implementations.
    Every response with a pending challenge consumes it, including failed responses.
    """
    kind, *args = action
    if kind == "issue":
        token, = args
        pending = dict(state.pending)
        if state.active and token not in pending and token not in state.consumed:
            pending[token] = state.version
            return replace(state, pending=tuple(sorted(pending.items()))), None
    elif kind == "rotate":
        if state.active and state.version < max_version:
            return replace(state, version=state.version + 1), None
    elif kind == "revoke":
        return replace(state, active=False), None
    elif kind == "enroll":
        if not state.active and state.version < max_version:
            return replace(state, version=state.version + 1, active=True), None
    elif kind == "respond":
        token, payload_version, authenticator_valid, match = args
        pending = dict(state.pending)
        challenge_version = pending.pop(token, None)
        if challenge_version is None:
            return state, False
        next_state = replace(state, pending=tuple(sorted(pending.items())),
                             consumed=state.consumed | {token})
        accepted = (state.active and challenge_version == state.version == payload_version
                    and authenticator_valid and match)
        return next_state, bool(accepted)
    else:
        raise ValueError("Unknown lifecycle action.")
    return state, None


def check_lifecycle(max_version=3, challenge_ids=2) -> dict:
    if not 2 <= max_version <= 4 or not 1 <= challenge_ids <= 3:
        raise ValueError("Use 2-4 versions and 1-3 challenge IDs for the finite model.")
    actions = [("rotate",), ("revoke",), ("enroll",)]
    actions += [("issue", token) for token in range(challenge_ids)]
    actions += [("respond", token, version, auth, match)
                for token, version, auth, match in product(range(challenge_ids),
                                                         range(1, max_version + 1),
                                                         (False, True), (False, True))]
    initial = LifecycleState()
    seen, queue = {initial}, deque([initial])
    transitions = response_attempts = consumed_responses = accepted_responses = 0
    stale_attempts = replay_checks = rotation_checks = 0
    invariants_hold = True
    while queue:
        state = queue.popleft()
        for action in actions:
            next_state, accepted = lifecycle_step(state, action, max_version)
            transitions += 1
            invariants_hold &= next_state.version >= state.version
            invariants_hold &= state.consumed <= next_state.consumed
            invariants_hold &= not (set(dict(next_state.pending)) & next_state.consumed)
            if action[0] == "respond":
                response_attempts += 1
                token, payload_version, _, _ = action[1:]
                challenge_version = dict(state.pending).get(token)
                accepted_responses += bool(accepted)
                if challenge_version is not None:
                    consumed_responses += 1
                    replay_state, replay_accepted = lifecycle_step(next_state, action, max_version)
                    replay_checks += 1
                    invariants_hold &= replay_accepted is False and replay_state == next_state
                    if not state.active or challenge_version != state.version or payload_version != state.version:
                        stale_attempts += 1
                        invariants_hold &= accepted is False
                else:
                    invariants_hold &= accepted is False
            if action[0] == "rotate" and next_state.version > state.version:
                for token, previous_version in state.pending:
                    _, stale_accepted = lifecycle_step(next_state, ("respond", token, previous_version, True, True), max_version)
                    rotation_checks += 1
                    invariants_hold &= stale_accepted is False
            if next_state not in seen:
                seen.add(next_state)
                queue.append(next_state)
    passed = bool(invariants_hold and accepted_responses and replay_checks and rotation_checks and stale_attempts)
    return {
        "scope": "Abstract specification; trusted state, atomic single-writer transitions, no rollback or concurrency.",
        "max_version": max_version, "unique_challenge_ids": challenge_ids,
        "subjects": 1, "reachable_states": len(seen), "actions_per_state": len(actions),
        "transitions_enumerated": transitions, "response_attempts": response_attempts,
        "accepted_response_transitions": accepted_responses,
        "responses_consuming_challenges": consumed_responses,
        "immediate_replay_rejections_checked": replay_checks,
        "stale_or_inactive_response_rejections_checked": stale_attempts,
        "stale_response_rejections_after_rotation_checked": rotation_checks,
        "invariants_hold": bool(invariants_hold), "passed": passed,
    }


def run_checks(tag_bits=2) -> dict:
    if not 1 <= tag_bits <= 3:
        raise ValueError("tag_bits must be between 1 and 3.")
    checks = {"equality_leakage": check_equality_leakage(tag_bits),
              "tag_collisions": check_collisions(tag_bits),
              "xor_preimages": check_xor_preimages(), "lifecycle": check_lifecycle()}
    return {"schema_version": 1, "scope": SCOPE,
            "parameters": {"tag_bits": tag_bits, "tag_alphabet_size": 1 << tag_bits,
                           "code_alphabet_size": 2, "blocks": 2, "observations": 3},
            "assumptions": ["Ideal independent random-function outputs for distinct (block, code) inputs.",
                            "No tagging oracle, side information, key compromise, or biometric distribution modeled.",
                            "Lifecycle authenticators and match decisions are abstract Boolean inputs.",
                            "Lifecycle state is trusted and challenge identifiers are never reused."],
            "checks": checks, "all_checks_passed": all(check["passed"] for check in checks.values())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=SCOPE)
    parser.add_argument("--tag-bits", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--output", type=Path, help="Also write the exact JSON report to this path.")
    args = parser.parse_args(argv)
    report = run_checks(args.tag_bits)
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
