"""Reclaim detached folders in batches, including after a restart."""

import threading

RETRY_SECONDS = 30
MAX_RETRY_SECONDS = 3600


class FolderCleanup:
    def __init__(self, index, stop):
        self.index = index
        self.stop = stop
        self.wake = threading.Event()
        self.wake.set()
        self.cleaned = 0
        self.worker = threading.Thread(target=self.loop, name="folder-cleanup", daemon=True)

    def drain(self):
        """Run on the worker or synchronously before it starts."""
        db = self.index.db
        if not db.one("SELECT 1 FROM documents WHERE folder_id IS NULL LIMIT 1"):
            return
        with db.cleanup_writer() as writer:
            while batches := self.index.purge_batches():
                for batch in batches:
                    if self.stop.is_set():
                        return
                    self.index.purge_batch(batch, writer=writer)
                    self.cleaned += len(batch)
                    # Give an ingest or index build waiting for publication a turn.
                    if self.stop.wait(0.01):
                        return
        db.log_background(f"已移除文件夹的索引数据清理完成，共 {self.cleaned} 份文档，原文件不受影响。")
        self.cleaned = 0

    def loop(self):
        retry = None
        while not self.stop.is_set():
            # A new removal or shutdown interrupts even the longest retry delay.
            self.wake.wait(retry)
            self.wake.clear()
            if self.stop.is_set():
                return
            before = self.cleaned
            try:
                self.drain()
                retry = None
            except Exception as exc:  # noqa: BLE001
                if retry is None or self.cleaned > before:
                    retry = RETRY_SECONDS
                else:
                    retry = min(retry * 2, MAX_RETRY_SECONDS)
                self.index.db.log_background(
                    f"已移除文件夹的索引数据清理失败（{type(exc).__name__}），稍后重试。", "ERROR"
                )

    def close(self):
        self.stop.set()
        self.wake.set()
        if self.worker.is_alive():
            self.worker.join()
