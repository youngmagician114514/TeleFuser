"""Input collection boundaries for the direct whole-latent-step trace replay."""

from types import SimpleNamespace

import pytest

from tools.validation.benchmark_abot_livekit_burst import ControlConfig
from tools.validation.replay_abot_latent_step_trace import build_events


def test_phase_release_keeps_latest_controls_and_cancels_empty_windows():
    events = [
        (0.0, "session_arrival", True),
        (0.9, "user_idle", False),
        (1.4, "user_active", True),
        (2.0, "session_departure", None),
    ]
    scenario = SimpleNamespace(
        seed=17,
        diagnostic_initial_control_barrier=None,
        phases=(SimpleNamespace(duration_seconds=2.0),),
        session=SimpleNamespace(control=ControlConfig(0.5, 0.0, 0.0, 0.0, 0.0, (("KeyW",),))),
        raw={
            "lifecycle_trace": {
                "kind": "explicit_session_lifecycle_v1",
                "duration_seconds": 2.0,
                "events": [
                    {
                        "offset_seconds": at,
                        "sequence": sequence,
                        "event": kind,
                        "trace_session_id": "world",
                        "input_enabled": enabled,
                    }
                    for sequence, (at, kind, enabled) in enumerate(events)
                ],
            }
        },
    )
    actual, plan = build_events(scenario, 0.5)
    assert [event.at for event in actual if event.kind == "release"] == [0.5, 1.5]
    assert all(event.controls == ("KeyW",) for event in actual if event.kind == "release")
    assert plan["phase_action_releases"] == 2
    assert build_events(scenario, 0.5) == (actual, plan)


def test_original_minimum_interval_precedes_shared_phase_collection():
    # The 1.35-second message is too early after the accepted 0.9-second
    # message, even though it would fall in a different global phase.
    scenario = SimpleNamespace(
        seed=17,
        diagnostic_initial_control_barrier=None,
        phases=(SimpleNamespace(duration_seconds=1.6),),
        session=SimpleNamespace(control=ControlConfig(0.45, 0.0, 0.0, 0.0, 0.0, (("KeyW",),))),
        raw={
            "lifecycle_trace": {
                "kind": "explicit_session_lifecycle_v1",
                "duration_seconds": 1.6,
                "events": [
                    {
                        "offset_seconds": 0.0,
                        "sequence": 0,
                        "event": "session_arrival",
                        "trace_session_id": "world",
                        "input_enabled": True,
                    },
                    {
                        "offset_seconds": 1.6,
                        "sequence": 1,
                        "event": "session_departure",
                        "trace_session_id": "world",
                        "input_enabled": None,
                    },
                ],
            }
        },
    )
    events, _ = build_events(scenario, 0.5)
    assert [event.at for event in events if event.kind == "release"] == [0.5, 1.0]


def _recorded_scenario():
    return SimpleNamespace(
        seed=17,
        diagnostic_initial_control_barrier=None,
        phases=(SimpleNamespace(duration_seconds=3.0),),
        session=SimpleNamespace(control=ControlConfig(0.5, 0.0, 0.0, 0.0, 0.0, (("KeyW",),))),
        raw={
            "lifecycle_trace": {
                "kind": "explicit_session_lifecycle_v1",
                "duration_seconds": 3.0,
                "events": [
                    {
                        "offset_seconds": at,
                        "sequence": index,
                        "event": kind,
                        "trace_session_id": "world",
                        "input_enabled": enabled,
                    }
                    for index, (at, kind, enabled) in enumerate(
                        [(0.0, "session_arrival", True), (3.0, "session_departure", None)]
                    )
                ],
            }
        },
    )


def test_freezing_seeded_controls_preserves_all_replay_events():
    scenario = _recorded_scenario()
    original, original_plan = build_events(scenario, 0.5)
    scenario.raw["control_trace"] = {
        "kind": "explicit_control_state_v1",
        "events": [
            {
                "offset_seconds": event.at,
                "sequence": sequence,
                "trace_session_id": event.session_id,
                "controls": list(event.controls),
            }
            for sequence, event in enumerate(original)
            if event.kind == "control"
        ],
    }
    actual, plan = build_events(scenario, 0.5)
    assert actual == original
    assert plan["phase_action_releases"] == original_plan["phase_action_releases"]


def test_recorded_inputs_keep_latest_control_and_do_not_invent_heartbeats():
    scenario = _recorded_scenario()
    scenario.raw["control_trace"] = {
        "kind": "explicit_control_state_v1",
        "events": [
            {"offset_seconds": at, "sequence": i, "trace_session_id": "world", "controls": controls}
            for i, (at, controls) in enumerate(
                [(0.1, ["KeyW"]), (0.2, ["KeyA"]), (1.1, ["KeyD"]), (1.2, []), (2.1, ["KeyI"])]
            )
        ],
    }
    events, _ = build_events(scenario, 0.5)
    assert [(event.at, event.controls) for event in events if event.kind == "release"] == [
        (0.5, ("KeyA",)),
        (2.5, ("KeyI",)),
    ]


@pytest.mark.parametrize(
    "item",
    [
        {"offset_seconds": -0.1},
        {"offset_seconds": float("nan")},
        {"offset_seconds": 3.1},
        {"trace_session_id": "missing"},
        {"controls": ["unknown"]},
        {"controls": ["KeyW", "KeyW"]},
        {"sequence": True},
    ],
)
def test_invalid_recorded_inputs_fail_before_inference(item):
    scenario = _recorded_scenario()
    event = {"offset_seconds": 0.1, "sequence": 0, "trace_session_id": "world", "controls": ["KeyW"]}
    event.update(item)
    scenario.raw["control_trace"] = {"kind": "explicit_control_state_v1", "events": [event]}
    with pytest.raises(ValueError):
        build_events(scenario, 0.5)
