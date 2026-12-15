"""History size and read cost: compressed content, compact provider metadata, per-user file index."""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest

from mas import AgentSystemManager, decode_history_content
from mas.mas import Agent

LONG_TEXT = "receta con casancrem, cebolla, ajo y crema; " * 40


def _responses(manager, user_id):
    return [msg["message"][0]["content"]["response"] for msg in manager.get_messages(user_id)]


def _stored_contents(folder):
    values = []
    for path in sorted(Path(folder).glob("*.sqlite")):
        conn = sqlite3.connect(path)
        values.extend(row[0] for row in conn.execute("SELECT content FROM message_history ORDER BY id"))
        conn.close()
    return values


def _close_pool_like_maws(manager):
    # maws closes MAS's pooled connections before syncing files with S3; the index stays.
    for key, conn in list(manager._db_pool.items()):
        conn.close()
        manager._db_pool.pop(key, None)
    manager._tls.db_conn = None


@pytest.mark.parametrize("mode", ["shared", "per_user"])
def test_compressed_history_reads_back_the_same(workspace_tmp_path, mode):
    plain = AgentSystemManager(base_directory=str(workspace_tmp_path / "plain"), history_mode=mode)
    packed = AgentSystemManager(
        base_directory=str(workspace_tmp_path / "packed"), history_mode=mode, history_compression=True
    )
    for manager in (plain, packed):
        manager.add_blocks({"response": LONG_TEXT}, user_id="alice")
        manager.add_blocks({"response": "hola"}, user_id="alice")

    def without_timestamps(messages):
        return [{k: v for k, v in m.items() if k != "timestamp"} for m in messages]

    assert without_timestamps(packed.get_messages("alice")) == without_timestamps(plain.get_messages("alice"))
    stored = _stored_contents(packed.history_folder)
    plain_stored = _stored_contents(plain.history_folder)
    assert isinstance(stored[0], bytes)
    assert len(stored[0]) < len(plain_stored[0].encode("utf-8"))
    assert all(isinstance(value, str) for value in plain_stored)
    assert [json.loads(decode_history_content(v)) for v in stored] == [json.loads(v) for v in plain_stored]


def test_rows_written_before_compression_stay_readable(workspace_tmp_path):
    before = AgentSystemManager(base_directory=str(workspace_tmp_path), history_mode="shared")
    before.add_blocks({"response": LONG_TEXT}, user_id="alice")

    after = AgentSystemManager(
        base_directory=str(workspace_tmp_path), history_mode="shared", history_compression=True
    )
    after.add_blocks({"response": LONG_TEXT + "!"}, user_id="alice")

    assert _responses(after, "alice") == [LONG_TEXT, LONG_TEXT + "!"]
    assert [type(v) for v in _stored_contents(after.history_folder)] == [str, bytes]


def test_compressed_history_survives_export_import_and_journal_replay(workspace_tmp_path):
    first = AgentSystemManager(
        base_directory=str(workspace_tmp_path / "first"), history_mode="shared", history_compression=True
    )
    first.start_shared_history_journal()
    first.add_blocks({"response": LONG_TEXT}, user_id="alice")
    first.add_blocks({"response": "bob"}, user_id="bob")
    journal = first.take_shared_history_journal()

    second = AgentSystemManager(
        base_directory=str(workspace_tmp_path / "second"), history_mode="shared", history_compression=True
    )
    second.import_history("alice", first.export_history("alice"))
    assert _responses(second, "alice") == [LONG_TEXT]
    assert isinstance(_stored_contents(second.history_folder)[0], bytes)

    third = AgentSystemManager(base_directory=str(workspace_tmp_path / "third"), history_mode="shared")
    assert third.replay_shared_history_journal(journal) == 2
    assert _responses(third, "alice") == [LONG_TEXT]
    assert _responses(third, "bob") == ["bob"]


def test_history_options_from_general_parameters(workspace_tmp_path):
    config = workspace_tmp_path / "config.json"
    config.write_text(json.dumps({
        "general_parameters": {
            "history_storage": {"mode": "shared", "compression": True, "provider_metadata": "compact"}
        },
        "components": [],
    }), encoding="utf-8")
    manager = AgentSystemManager(config=str(config), base_directory=str(workspace_tmp_path))
    assert manager.history_compression is True
    assert manager.history_provider_metadata == "compact"

    with pytest.raises(ValueError):
        AgentSystemManager(base_directory=str(workspace_tmp_path), history_provider_metadata="tiny")
    with pytest.raises(ValueError):
        AgentSystemManager(base_directory=str(workspace_tmp_path), history_compression="maybe")


def _agent_output():
    provider_entry = {
        "provider": "google",
        "model": "gemini-x",
        "ok": True,
        "status_code": 200,
        "request_id": "req-1",
        "content": '{"response": "hola"}',
        "usage": {"input_tokens": 120, "output_tokens": 8, "total_tokens": 128, "raw": {"big": "x" * 500}},
        "error": None,
        "errors": [],
        "raw_response": {"candidates": [{"text": "x" * 2000}]},
    }
    return [{
        "type": "text",
        "content": {"response": "hola"},
        "metadata": {
            "usd_cost": 0.001,
            "provider_response": dict(provider_entry),
            "provider_attempts": [dict(provider_entry)],
            "provider_errors": [],
        },
    }]


@pytest.mark.parametrize("setting", ["full", "compact"])
def test_compact_provider_metadata_keeps_everything_but_the_raw_response(workspace_tmp_path, setting):
    manager = AgentSystemManager(
        base_directory=str(workspace_tmp_path), history_mode="shared", history_provider_metadata=setting
    )
    agent = Agent(
        name="responder", system_prompt="s", system_prompt_original="s", required_outputs={}, models=[]
    )
    output = _agent_output()
    original = json.loads(json.dumps(output))

    manager.set_current_user("alice")
    manager._save_component_output(None, agent, output, verbose=False)

    assert output == original  # what the automation goes on using is untouched
    saved = manager.get_messages("alice")[-1]
    assert saved["source"] == "responder"
    assert saved["model"] == "google:gemini-x"
    block = saved["message"][0]
    assert block["content"] == {"response": "hola"}
    metadata = block["metadata"]
    assert metadata["usd_cost"] == 0.001
    for entry in (metadata["provider_response"], metadata["provider_attempts"][0]):
        assert entry["provider"] == "google" and entry["model"] == "gemini-x" and entry["ok"] is True
        assert entry["usage"]["input_tokens"] == 120 and entry["usage"]["output_tokens"] == 8
        if setting == "compact":
            assert "raw_response" not in entry and "content" not in entry and "raw" not in entry["usage"]
        else:
            assert entry["raw_response"] == original[0]["metadata"]["provider_response"]["raw_response"]
    assert manager._usage_from_metadata(metadata) == (120, 8, 0.001)


def _opened_paths(manager, monkeypatch):
    opened = []
    real_open = manager._open_history_db_for_read

    def spy(db_path):
        opened.append(Path(db_path).name)
        return real_open(db_path)

    monkeypatch.setattr(manager, "_open_history_db_for_read", spy)
    return opened


def test_reading_a_user_opens_only_the_files_holding_that_user(workspace_tmp_path, monkeypatch):
    manager = AgentSystemManager(
        base_directory=str(workspace_tmp_path), history_mode="shared", history_max_messages=2
    )
    for i in range(3):
        manager.add_blocks({"response": f"b{i}"}, user_id="bob")
        manager.add_blocks({"response": f"c{i}"}, user_id="carol")
    manager.add_blocks({"response": "a1"}, user_id="alice")
    manager.add_blocks({"response": "a2"}, user_id="alice")

    files = sorted(p.name for p in Path(manager.history_folder).glob("*.sqlite"))
    assert len(files) == 4
    opened = _opened_paths(manager, monkeypatch)

    assert _responses(manager, "alice") == ["a1", "a2"]
    assert opened == [files[-1]]
    opened.clear()
    assert _responses(manager, "bob") == ["b0", "b1", "b2"]
    assert opened == files[:3]
    opened.clear()
    assert manager.get_messages("nobody") == []
    assert opened == []


def test_index_follows_a_file_replaced_by_a_newer_copy(workspace_tmp_path):
    # maws downloads a newer copy of a file when another worker uploaded it first.
    manager = AgentSystemManager(base_directory=str(workspace_tmp_path / "here"), history_mode="shared")
    manager.add_blocks({"response": "a1"}, user_id="alice")
    _close_pool_like_maws(manager)
    assert manager.get_messages("bob") == []
    name = "shared_history_000001.sqlite"
    target = Path(manager.history_folder) / name
    assert manager._shared_history_user_index[os.path.abspath(target)][1] == {"alice"}

    other = AgentSystemManager(base_directory=str(workspace_tmp_path / "there"), history_mode="shared")
    other.add_blocks({"response": "a1"}, user_id="alice")
    other.add_blocks({"response": "b1"}, user_id="bob")
    _close_pool_like_maws(other)

    _close_pool_like_maws(manager)
    for suffix in ("-wal", "-shm"):
        if os.path.exists(f"{target}{suffix}"):
            os.remove(f"{target}{suffix}")
    os.replace(str(Path(other.history_folder) / name), str(target))

    assert _responses(manager, "bob") == ["b1"]
    assert manager._shared_history_user_index[os.path.abspath(target)][1] == {"alice", "bob"}


def test_index_after_writes_clears_and_rotation(workspace_tmp_path):
    manager = AgentSystemManager(
        base_directory=str(workspace_tmp_path), history_mode="shared", history_max_messages=3
    )
    manager.add_blocks({"response": "b1"}, user_id="bob")
    assert manager.get_messages("alice") == []  # indexes the file without alice
    manager.add_blocks({"response": "a1"}, user_id="alice")  # same file, now with alice
    assert _responses(manager, "alice") == ["a1"]

    manager.clear_message_history("alice")
    assert manager.get_messages("alice") == []
    manager.add_blocks({"response": "a2"}, user_id="alice")
    manager.add_blocks({"response": "a3"}, user_id="alice")  # rotates to a second file
    manager.add_blocks({"response": "a4"}, user_id="alice")
    assert _responses(manager, "alice") == ["a2", "a3", "a4"]
    assert [m["msg_number"] for m in manager.get_messages("alice")] == [1, 2, 3]
    assert _responses(manager, "bob") == ["b1"]
