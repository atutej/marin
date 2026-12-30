# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from marin.training.drafting.checkpoint_sync import (
    TRAINING_STATE_FILE,
    CheckpointSync,
    restore_latest_checkpoint,
    restored_checkpoint,
)
from rigging.filesystem.storage_path import StoragePath


def write_checkpoint(root: Path, name: str, *, complete: bool = True) -> None:
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "model.safetensors").write_text(f"weights of {name}")
    if complete:
        (directory / TRAINING_STATE_FILE).write_text("{}")


def test_restore_takes_the_newest_complete_checkpoint(tmp_path: Path) -> None:
    mirror = tmp_path / "mirror"
    write_checkpoint(mirror, "checkpoint-1000")
    write_checkpoint(mirror, "checkpoint-2000")
    write_checkpoint(mirror, "checkpoint-3000", complete=False)
    write_checkpoint(mirror, "checkpoint-4000.tmp")
    root = tmp_path / "worker"
    root.mkdir()

    assert restore_latest_checkpoint(StoragePath(str(mirror)), root) == 2000

    assert [path.name for path in root.iterdir()] == ["checkpoint-2000"]
    assert (root / "checkpoint-2000" / "model.safetensors").read_text() == "weights of checkpoint-2000"


def test_restore_without_a_mirror_starts_fresh(tmp_path: Path) -> None:
    root = tmp_path / "worker"
    root.mkdir()

    assert restore_latest_checkpoint(StoragePath(str(tmp_path / "missing")), root) is None
    assert list(root.iterdir()) == []


def test_a_replacement_worker_resumes_from_what_the_preempted_one_mirrored(tmp_path: Path) -> None:
    mirror = StoragePath(str(tmp_path / "mirror"))
    first = tmp_path / "first"
    with CheckpointSync(first, mirror):
        for step in (1000, 2000, 3000):
            write_checkpoint(first, f"checkpoint-{step}")
        write_checkpoint(first, "checkpoint-4000.tmp")

    second = tmp_path / "second"
    with CheckpointSync(second, mirror) as resumed:
        assert sorted(path.name for path in second.iterdir()) == ["checkpoint-3000"]
        resumed.sync()

    # The mirror keeps only the newest two checkpoints.
    assert sorted(path.name for path in (tmp_path / "mirror").iterdir()) == ["checkpoint-2000", "checkpoint-3000"]


def test_a_follower_node_restores_the_mirror_but_never_writes_to_it(tmp_path: Path) -> None:
    mirror = tmp_path / "mirror"
    write_checkpoint(mirror, "checkpoint-1000")
    follower = tmp_path / "follower"

    with restored_checkpoint(follower, StoragePath(str(mirror))):
        assert [path.name for path in follower.iterdir()] == ["checkpoint-1000"]
        write_checkpoint(follower, "checkpoint-2000")

    assert [path.name for path in mirror.iterdir()] == ["checkpoint-1000"]
