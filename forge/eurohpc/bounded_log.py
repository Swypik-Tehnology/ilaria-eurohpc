"""Size-capped log sink: stdin -> PATH, rotating to PATH.1 at max_bytes/2.

At most ``max_bytes`` of the most recent output are kept on disk (two halves),
so a multi-day job chain cannot fill a GPFS quota with logs. The sink never
blocks or exits early on its own, so the producer never sees SIGPIPE.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


class BoundedLog:
    def __init__(self, path: str | os.PathLike[str], max_bytes: int):
        if type(max_bytes) is not int or max_bytes < 4096:
            raise ValueError("max_bytes must be an integer >= 4096")
        self.path = Path(path)
        self.half = max_bytes // 2
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = open(self.path, "ab")
        self.size = self.stream.tell()

    def write(self, data: bytes) -> None:
        if len(data) > self.half:  # a single giant line keeps only its tail
            data = b"[truncated]..." + data[-(self.half - 16):]
        if self.size + len(data) > self.half:
            self.stream.close()
            os.replace(self.path, self.path.with_name(self.path.name + ".1"))
            self.stream = open(self.path, "ab")
            self.size = 0
        self.stream.write(data)
        self.stream.flush()
        self.size += len(data)

    def close(self) -> None:
        self.stream.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--path", required=True)
    parser.add_argument("--max-bytes", type=int, required=True)
    args = parser.parse_args(argv)
    # Outlive the producer: on scancel/time-limit Slurm signals every process; if
    # the sink died first, the trainer's next print would raise BrokenPipeError
    # in the middle of its graceful checkpoint. The sink exits at EOF instead.
    import signal
    for name in ("SIGTERM", "SIGUSR1", "SIGINT", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_IGN)
    sink = BoundedLog(args.path, args.max_bytes)
    try:
        for line in sys.stdin.buffer:
            sink.write(line)
    finally:
        sink.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
