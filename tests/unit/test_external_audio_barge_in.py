"""Unit tests for external PipeWire/PulseAudio playback muting & restoration on wake barge-in."""

from __future__ import annotations

import os
from subprocess import CompletedProcess
from unittest.mock import patch

import pytest

from rebot_agent.core.event_bus import EventBus
from rebot_agent.voice.audio_io import (
    PAPLAY_CLIENT_NAME,
    PAPLAY_STREAM_NAME,
    HardwareAudioController,
    _is_own_sink_input,
    _parse_pactl_sink_inputs,
)

SAMPLE_PACTL_SINK_INPUTS = f"""\
Sink Input #101
\tDriver: PipeWire
\tSink: 8310
\tCorked: no
\tMute: no
\tProperties:
\t\tapplication.name = "Audacity"
\t\tmedia.name = "Playback"
\t\tapplication.process.id = "42001"

Sink Input #102
\tDriver: PipeWire
\tSink: 8310
\tCorked: no
\tMute: no
\tProperties:
\t\tapplication.name = "{PAPLAY_CLIENT_NAME}"
\t\tmedia.name = "{PAPLAY_STREAM_NAME}"
\t\tapplication.process.id = "42002"

Sink Input #103
\tDriver: PipeWire
\tSink: 8310
\tCorked: no
\tMute: yes
\tProperties:
\t\tapplication.name = "Google Chrome"
\t\tmedia.name = "Muted Tab"
\t\tapplication.process.id = "42003"

Sink Input #104
\tDriver: PipeWire
\tSink: 8310
\tCorked: yes
\tMute: no
\tProperties:
\t\tapplication.name = "VLC media player"
\t\tmedia.name = "Paused Track"
\t\tapplication.process.id = "42004"

Sink Input #105
\tDriver: PipeWire
\tSink: 8310
\tCorked: no
\tMute: no
\tProperties:
\t\tapplication.name = "ffplay"
\t\tmedia.name = "music.mp3"
\t\tapplication.process.id = "{os.getpid()}"

Sink Input #106
\tDriver: PipeWire
\tSink: 8310
\tCorked: no
\tMute: no
\tProperties:
\t\tapplication.name = "Spotify"
\t\tmedia.name = "Song"
\t\tapplication.process.id = "42006"
"""


def test_parse_pactl_sink_inputs_extracts_fields() -> None:
    entries = _parse_pactl_sink_inputs(SAMPLE_PACTL_SINK_INPUTS)
    assert [e["id"] for e in entries] == [101, 102, 103, 104, 105, 106]
    assert entries[0] == {
        "id": 101,
        "sink": "8310",
        "corked": False,
        "muted": False,
        "application_name": "Audacity",
        "media_name": "Playback",
        "pid": 42001,
    }
    assert entries[2]["muted"] is True
    assert entries[3]["corked"] is True
    assert _is_own_sink_input(entries[1], own_pids=set()) is True
    assert _is_own_sink_input(entries[4], own_pids={os.getpid()}) is True
    assert _is_own_sink_input(entries[0], own_pids={os.getpid()}) is False


def test_mute_and_restore_external_playback_skips_own_muted_and_corked() -> None:
    ctrl = HardwareAudioController(EventBus())
    run_calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> CompletedProcess[str]:
        run_calls.append(cmd)
        return CompletedProcess(cmd, 0)

    with (
        patch("rebot_agent.voice.audio_io.shutil.which", return_value="/usr/bin/pactl"),
        patch(
            "rebot_agent.voice.audio_io.subprocess.check_output",
            return_value=SAMPLE_PACTL_SINK_INPUTS,
        ),
        patch("rebot_agent.voice.audio_io.subprocess.run", side_effect=fake_run),
    ):
        muted = ctrl.mute_external_playback()
        assert muted == [101, 106]
        assert run_calls == [
            ["pactl", "set-sink-input-mute", "101", "1"],
            ["pactl", "set-sink-input-mute", "106", "1"],
        ]
        snap = ctrl.status_snapshot()
        assert snap["wake_word"]["external_audio_muted"] is True
        assert snap["wake_word"]["muted_external_streams"] == 2

        run_calls.clear()
        restored = ctrl.restore_external_playback()
        assert restored == [101, 106]
        assert run_calls == [
            ["pactl", "set-sink-input-mute", "101", "0"],
            ["pactl", "set-sink-input-mute", "106", "0"],
        ]
        snap_after = ctrl.status_snapshot()
        assert snap_after["wake_word"]["external_audio_muted"] is False
        assert snap_after["wake_word"]["muted_external_streams"] == 0

        # Idempotent second restore is a no-op
        run_calls.clear()
        assert ctrl.restore_external_playback() == []
        assert run_calls == []


@pytest.mark.asyncio
async def test_stop_listening_always_restores_muted_external_playback() -> None:
    ctrl = HardwareAudioController(EventBus())
    ctrl._muted_external_sink_inputs.add(205)
    run_calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> CompletedProcess[str]:
        run_calls.append(cmd)
        return CompletedProcess(cmd, 0)

    with (
        patch("rebot_agent.voice.audio_io.shutil.which", return_value="/usr/bin/pactl"),
        patch("rebot_agent.voice.audio_io.subprocess.run", side_effect=fake_run),
    ):
        await ctrl.stop_listening()

    assert run_calls == [["pactl", "set-sink-input-mute", "205", "0"]]
    assert ctrl._muted_external_sink_inputs == set()
