# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mirror Speculators' step checkpoints to object storage so a preempted trainer can resume.

Speculators writes ``checkpoint-<global_step>/`` directories atomically and resumes from the newest complete one in
its save path. The save path is worker-local, so a preempted attempt loses it. ``CheckpointSync`` restores the newest
mirrored checkpoint into the save path before training starts and uploads each new checkpoint while training runs.
"""

import logging
import threading
from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from types import TracebackType

from rigging.filesystem.storage_path import StoragePath

logger = logging.getLogger(__name__)

STEP_PREFIX = "checkpoint-"
TEMPORARY_SUFFIX = ".tmp"
# Speculators writes this file last, so a directory that holds it is complete.
TRAINING_STATE_FILE = "training_state.json"
SYNC_INTERVAL_SECONDS = 30.0
KEPT_CHECKPOINTS = 2


def _checkpoint_step(name: str) -> int | None:
    if not name.startswith(STEP_PREFIX) or name.endswith(TEMPORARY_SUFFIX):
        return None
    suffix = name[len(STEP_PREFIX) :]
    return int(suffix) if suffix.isdecimal() else None


def _complete_checkpoints[D: (Path, StoragePath)](directories: Iterable[D]) -> dict[int, D]:
    """Map the global step of each complete checkpoint directory to that directory."""
    found = {}
    for directory in directories:
        step = _checkpoint_step(directory.name)
        if step is not None and (directory / TRAINING_STATE_FILE).exists():
            found[step] = directory
    return found


def _local_checkpoints(root: Path) -> dict[int, Path]:
    return _complete_checkpoints(root.iterdir() if root.exists() else ())


def _remote_checkpoints(store: StoragePath) -> dict[int, StoragePath]:
    return _complete_checkpoints(store.ls() if store.exists() else ())


def restore_latest_checkpoint(store: StoragePath, root: Path) -> int | None:
    """Download the newest complete mirrored checkpoint into ``root`` and return its global step."""

    remote = _remote_checkpoints(store)
    if not remote:
        return None
    step = max(remote)
    source = remote[step]
    destination = root / source.name
    destination.mkdir(parents=True)
    for file in source.ls():
        file.download_to(str(destination / file.name))
    return step


def _upload_checkpoint(directory: Path, store: StoragePath) -> None:
    # The completeness marker goes last so a half-uploaded checkpoint is never restored.
    target = store / directory.name
    target.mkdirs()
    for file in sorted(directory.iterdir(), key=lambda path: path.name == TRAINING_STATE_FILE):
        (target / file.name).upload_from(str(file))


def _prune_remote(store: StoragePath) -> None:
    remote = _remote_checkpoints(store)
    for step in sorted(remote)[:-KEPT_CHECKPOINTS]:
        remote[step].rmtree()


class CheckpointSync(AbstractContextManager["CheckpointSync"]):
    """Restore the newest mirrored checkpoint, then upload new ones from a background thread.

    Leaving the context uploads whatever the trainer wrote last, including after a trainer failure.
    """

    def __init__(self, root: Path, store: StoragePath) -> None:
        self._root = root
        self._store = store
        self._uploaded: set[int] = set()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="checkpoint-sync", daemon=True)

    def __enter__(self) -> "CheckpointSync":
        self._root.mkdir(parents=True, exist_ok=True)
        restored = restore_latest_checkpoint(self._store, self._root)
        if restored is None:
            logger.info("No mirrored checkpoint in %s; training from step 0", self._store)
        else:
            logger.info("Restored the checkpoint at step %d from %s", restored, self._store)
            self._uploaded.add(restored)
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._stop.set()
        self._thread.join()
        self.sync()

    def sync(self) -> None:
        """Upload checkpoints that are not yet mirrored, then drop the oldest mirrored ones."""

        for step, directory in sorted(_local_checkpoints(self._root).items()):
            if step in self._uploaded:
                continue
            _upload_checkpoint(directory, self._store)
            self._uploaded.add(step)
            logger.info("Mirrored the checkpoint at step %d to %s", step, self._store)
        _prune_remote(self._store)

    def _run(self) -> None:
        while not self._stop.wait(SYNC_INTERVAL_SECONDS):
            try:
                self.sync()
            except Exception:
                # A failed pass is retried on the next tick; the final pass on exit raises if it still fails.
                logger.exception("Checkpoint mirroring failed; retrying")


@contextmanager
def restored_checkpoint(root: Path, store: StoragePath) -> Iterator[None]:
    """Restore the newest mirrored checkpoint into ``root`` for a trainer node that does not mirror."""
    root.mkdir(parents=True, exist_ok=True)
    step = restore_latest_checkpoint(store, root)
    logger.info("Restored the checkpoint at step %s from %s", step, store)
    yield
