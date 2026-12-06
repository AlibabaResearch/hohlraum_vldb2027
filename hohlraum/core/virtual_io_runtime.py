"""Deterministic fluid-service SSD; bandwidths are aggregate decimal GB/s.

Calibration entries describe total throughput at a concurrency pair. Without
measurements, reads and writes divide the device in proportion to worker count,
then divide each direction's bandwidth equally among its active operations.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import os

from .parallel_file_io import (
    DEFAULT_READ_PRIORITY, DEFAULT_WRITE_YIELD_MAX_S, DEFAULT_WRITE_YIELD_MIN_FREE_FRAC,
    coalesce_backup_operations, write_yield_remaining,
)


@dataclass(eq=False)
class VirtualIO:
    remaining: float
    callback: object
    hash_value: tuple = ()
    ready_at: float = 0.0
    completed_at: float | None = None
    members: list = field(default_factory=list)
    total_bytes: float = field(init=False)
    cancelled: bool = False
    progress_callback: object = None
    enqueue_time: float = 0.0

    def __post_init__(self):
        self.total_bytes = self.remaining

    @property
    def bytes_done(self):
        return self.total_bytes - self.remaining

    def contiguous_completed_bytes(self):
        total = 0.0
        for page in self.members or [self]:
            if page.completed_at is None:
                break
            total += page.total_bytes
        return total


class SharedVirtualSSD:
    def __init__(self, disk_read_bandwidth_gb=1.0, disk_write_bandwidth_gb=1.0,
                 read_workers=8, write_workers=4, read_priority=DEFAULT_READ_PRIORITY,
                 disk_read_latency_s=0.0, disk_write_latency_s=0.0,
                 ssd_calibration=None, free_ratio_fn=lambda: 1.0,
                 batch_size=128, write_yield_max_s=None, write_yield_min_free_frac=None,
                 exclusive_rw=False, exclusive_read_quantum_s=3.0,
                 exclusive_write_quantum_s=1.0, exclusive_write_trigger_frac=0.50):
        self.exclusive_rw = bool(exclusive_rw)
        if self.exclusive_rw:
            if (not all(math.isfinite(v) and v >= 0 for v in
                        (exclusive_read_quantum_s, exclusive_write_quantum_s,
                         exclusive_write_trigger_frac))
                    or exclusive_write_trigger_frac > 1):
                raise ValueError('invalid exclusive read/write configuration')
        self.exclusive_read_quantum_s = exclusive_read_quantum_s
        self.exclusive_write_quantum_s = exclusive_write_quantum_s
        self.exclusive_write_trigger_frac = exclusive_write_trigger_frac
        def parameter(value, env, default):
            try:
                return max(0.0, float(os.environ.get(env, default) if value is None else value))
            except (TypeError, ValueError):
                return default
        self.write_yield_max_s = parameter(write_yield_max_s, 'SGLANG_HICACHE_FILE_WRITE_YIELD_MAX_S', DEFAULT_WRITE_YIELD_MAX_S)
        self.write_yield_min_free_frac = parameter(write_yield_min_free_frac, 'SGLANG_HICACHE_FILE_WRITE_YIELD_MIN_FREE_FRAC', DEFAULT_WRITE_YIELD_MIN_FREE_FRAC)
        values = (disk_read_bandwidth_gb, disk_write_bandwidth_gb)
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError('SSD bandwidths must be finite and positive')
        if any(not math.isfinite(v) or v < 0 for v in
               (disk_read_latency_s, disk_write_latency_s)):
            raise ValueError('SSD latencies must be finite and nonnegative')
        self.read_workers, self.write_workers = max(1, int(read_workers)), max(1, int(write_workers))
        self.read_priority, self.free_ratio_fn = read_priority, free_ratio_fn
        self.bandwidths = values
        self.latencies = disk_read_latency_s, disk_write_latency_s
        self.batch_size = batch_size
        self.calibration = {}
        for pair, rates in (ssd_calibration or {}).items():
            # JSON configurations may use "8,4" or "(8, 4)" keys.
            if isinstance(pair, str):
                pair = tuple(map(int, pair.strip('()[]').split(',')))
            if len(pair) != 2 or any(not math.isfinite(v) or v < 0 for v in rates):
                raise ValueError('invalid SSD calibration entry')
            if any(pair[i] > 0 and rates[i] <= 0 for i in (0, 1)):
                raise ValueError('active SSD directions require positive throughput')
            self.calibration[tuple(pair)] = tuple(rates)
        self.reset()

    def reset(self, now=0.0):
        self.bounce_capacity_bytes = getattr(self, 'bounce_capacity_bytes', 0)
        self.bounce_used_bytes = self.bounce_peak_bytes = 0
        self.bounce_copied_pages = self.bounce_full_events = 0
        self.now = float(now)
        self._active = [[], []]
        self._queued = [deque(), deque()]
        self._write_batches = deque()
        self._deadline = None
        self._timers = []
        self._watermark_draining = False
        self._rw_phase = 'read'
        self._rw_phase_start = self.now
        self._rw_draining_to = None
        self.exclusive_overlap_time_s = 0.0
        self.exclusive_read_time_s = self.exclusive_write_time_s = 0.0
        self.read_bytes_completed = self.write_bytes_completed = 0
        self.read_busy_time_s = self.write_busy_time_s = 0.0
        self.io_busy_time_s = 0.0
        self.exclusive_switches = 0
        self.write_max_pending_age_s = getattr(self, 'write_max_pending_age_s', 5.0)

    def configure_watermark(self, high=0.0, low=0.50, max_age_s=5.0):
        if (not all(math.isfinite(v) for v in (high, low, max_age_s))
                or not 0 <= high <= 1 or not 0 <= low <= 1
                or (high > 0 and low > high) or max_age_s < 0):
            raise ValueError('invalid write watermark configuration')
        self.write_watermark_high = high
        self.write_watermark_low = low
        self.write_max_pending_age_s = max_age_s
        self._watermark_draining = False

    def _watermark_enabled(self):
        return getattr(self, 'write_watermark_high', 0.0) > 0 and self.bounce_capacity_bytes > 0

    def _oldest_pending_time(self):
        return min((op.enqueue_time for op in (*self._queued[1], *self._write_batches)),
                   default=self.now)

    def _update_watermark(self):
        age = self.now - self._oldest_pending_time()
        free = self.free_ratio_fn()
        if (self.bounce_used_bytes >= self.write_watermark_high * self.bounce_capacity_bytes
                or age >= self.write_max_pending_age_s
                or free < self.write_yield_min_free_frac):
            self._watermark_draining = True
        elif (self.bounce_used_bytes <= self.write_watermark_low * self.bounce_capacity_bytes
              and age < self.write_max_pending_age_s
              and free >= self.write_yield_min_free_frac):
            self._watermark_draining = False

    def configure_bounce_buffer(self, gb):
        if not math.isfinite(gb) or gb < 0:
            raise ValueError('write_bounce_buffer_gb must be finite and nonnegative')
        self.bounce_capacity_bytes = int(gb * 1e9)

    def reserve_bounce(self, size, pages):
        if not self.bounce_capacity_bytes:
            return False
        if self.bounce_used_bytes + size > self.bounce_capacity_bytes:
            self.bounce_full_events += 1
            return False
        self.bounce_used_bytes += size
        self.bounce_peak_bytes = max(self.bounce_peak_bytes, self.bounce_used_bytes)
        self.bounce_copied_pages += pages
        return True

    def bounce_stats(self):
        result = {name: getattr(self, name) for name in (
            'bounce_capacity_bytes', 'bounce_used_bytes', 'bounce_peak_bytes',
            'bounce_copied_pages', 'bounce_full_events')}
        if self.exclusive_rw:
            result.update({name: getattr(self, name) for name in (
                'exclusive_overlap_time_s', 'exclusive_read_time_s',
                'exclusive_write_time_s', 'exclusive_switches')})
        return result

    def _exclusive_phase_update(self):
        def switch(phase):
            if self._rw_phase != phase:
                self.exclusive_switches += 1
            self._rw_phase = phase
            self._rw_phase_start = self.now
            self._rw_draining_to = None

        if not self.active_reads and not self.queued_reads and self.queued_writes:
            if self._rw_phase != 'write' or self._rw_draining_to:
                switch('write')
        elif not self.active_writes and not self.queued_writes and self.queued_reads:
            if self._rw_phase != 'read' or self._rw_draining_to:
                switch('read')
        if self._rw_draining_to is None:
            free = self.free_ratio_fn()
            if self._rw_phase == 'read' and self.queued_writes:
                if (free < self.write_yield_min_free_frac or
                    (self.now >= self._rw_phase_start + self.exclusive_read_quantum_s and
                     (not self.bounce_capacity_bytes or
                      self.bounce_used_bytes >= self.exclusive_write_trigger_frac * self.bounce_capacity_bytes or
                      self.now >= self._oldest_pending_time() + self.write_max_pending_age_s))):
                    self._rw_draining_to = 'write'
            elif (self._rw_phase == 'write' and self.queued_reads and
                  self.now >= self._rw_phase_start + self.exclusive_write_quantum_s and
                  free >= self.write_yield_min_free_frac):
                self._rw_draining_to = 'read'
        if self._rw_draining_to and not self._active[0 if self._rw_phase == 'read' else 1]:
            switch(self._rw_draining_to)

    @property
    def active_reads(self):
        return len(self._active[0])

    @property
    def active_writes(self):
        return len(self._active[1])

    @property
    def queued_reads(self):
        return len(self._queued[0])

    @property
    def queued_writes(self):
        return len(self._queued[1]) + len(self._write_batches)

    def submit_read(self, size_bytes, callback=None, *, keys=(), page_bytes=None):
        return self._submit(0, size_bytes, callback, keys, page_bytes=page_bytes)

    def cancel_read(self, handle):
        handle.cancelled = True
        for page in handle.members or [handle]:
            page.cancelled = True
            for reads in (self._active[0], self._queued[0]):
                if page in reads:
                    reads.remove(page)
        self._dispatch()

    def submit_write(self, size_bytes, callback=None, *, keys=(), defer=False, page_bytes=None):
        if keys:
            if not math.isfinite(size_bytes) or size_bytes < 0:
                raise ValueError('IO size must be finite and nonnegative')
            op = VirtualIO(float(size_bytes), callback, tuple(keys))
            op.enqueue_time = self.now
            op.page_bytes = page_bytes
            self._write_batches.append(op)
            if not defer:
                self._dispatch()
            return op
        return self._submit(1, size_bytes, callback, keys, defer, page_bytes)

    def _submit(self, direction, size, callback, keys, defer=False, page_bytes=None):
        if not math.isfinite(size) or size < 0:
            raise ValueError('IO size must be finite and nonnegative')
        op = VirtualIO(float(size), callback, tuple(keys))
        count = math.ceil(size/page_bytes) if page_bytes and page_bytes > 0 and size > page_bytes else 1
        if count > 1:
            op.members = [VirtualIO(float(min(page_bytes, size-i*page_bytes)), None) for i in range(count)]
            def progress(_):
                op.remaining = sum(page.remaining for page in op.members)
                if op.progress_callback and not op.cancelled:
                    op.progress_callback(op)
            def complete(at):
                progress(None)
                if not op.remaining and op.completed_at is None and not op.cancelled:
                    op.completed_at = at
                    if callback:
                        callback(at)
            for page in op.members:
                page.progress_callback = progress
                page.callback = complete
        if direction:
            op.write_started = False
            op.write_deadline = None
            for page in op.members or [op]:
                page.write_group = op
        self._queued[direction].extend(op.members or [op])
        for page in op.members or [op]:
            page.enqueue_time = self.now
        if not defer:
            self._dispatch()
        return op

    def schedule(self, delay, callback, progress_callback=None):
        """Schedule a host-memory route step without consuming an SSD slot."""
        self._timers.append((self.now + delay, callback, progress_callback))

    def _yield_remaining(self):
        if not self._queued[1]:
            return 0.0
        group = self._queued[1][0].write_group
        pressure = (self.bounce_capacity_bytes > 0 and
                    self.bounce_used_bytes * 2 >= self.bounce_capacity_bytes)
        backlog = bool(self._write_batches) or self._queued[1][-1].write_group is not group
        if group.write_started or pressure or backlog:
            group.write_started = True
            return 0.0
        self._deadline, remaining = write_yield_remaining(
            self.active_reads, self.read_priority, group.write_deadline,
            now_fn=lambda: self.now,
            free_check=lambda: self.free_ratio_fn() >= self.write_yield_min_free_frac,
            max_s=self.write_yield_max_s)
        group.write_deadline = self._deadline
        if remaining <= 0:
            group.write_started = True
        return remaining

    def _dispatch(self):
        if self._write_batches and not self._active[1] and not self._queued[1]:
            ops, pending = coalesce_backup_operations(
                self._write_batches.popleft(), self._write_batches.popleft, self.batch_size)
            if pending is not None:
                self._write_batches.appendleft(pending)
            def complete(at):
                for op in ops:
                    op.remaining = 0.0
                    op.completed_at = at
                for op in ops:
                    if op.callback:
                        op.callback(at)
            group = self._submit(1, sum(op.total_bytes for op in ops), complete, (),
                                 defer=True, page_bytes=ops[0].page_bytes)
            offset = 0.0
            index, end = 0, ops[0].total_bytes
            for page in group.members or [group]:
                while offset >= end and index < len(ops) - 1:
                    index += 1
                    end += ops[index].total_bytes
                page.enqueue_time = ops[index].enqueue_time
                offset += page.total_bytes
        if self.exclusive_rw:
            self._exclusive_phase_update()
        for direction, limit in enumerate((self.read_workers, self.write_workers)):
            queue, active = self._queued[direction], self._active[direction]
            if self.exclusive_rw:
                if (self._rw_draining_to is not None or
                        self._rw_phase != ('write' if direction else 'read') or
                        self._active[1-direction]):
                    continue
            if not self.exclusive_rw and direction and self._watermark_enabled():
                self._update_watermark()
            while queue and len(active) < limit:
                if direction and not self.exclusive_rw:
                    if self._watermark_enabled():
                        if self.active_reads and not self._watermark_draining:
                            break
                    elif self._yield_remaining() > 0:
                        break
                op = queue.popleft()
                op.ready_at = self.now + self.latencies[direction]
                active.append(op)
        if not self.queued_writes:
            self._deadline = None

    def _rates(self):
        r, w = self.active_reads, self.active_writes
        pair = r, w
        table = self.calibration
        if table and pair not in table:
            xs, ys = sorted({p[0] for p in table}), sorted({p[1] for p in table})
            x0, x1 = max((x for x in xs if x <= r), default=xs[0]), min((x for x in xs if x >= r), default=xs[-1])
            y0, y1 = max((y for y in ys if y <= w), default=ys[0]), min((y for y in ys if y >= w), default=ys[-1])
            if all(p in table for p in ((x0, y0), (x0, y1), (x1, y0), (x1, y1))):
                a = (r-x0)/(x1-x0) if x1 != x0 else 0
                b = (w-y0)/(y1-y0) if y1 != y0 else 0
                bw = tuple((1-a)*(1-b)*table[x0, y0][i] + (1-a)*b*table[x0, y1][i]
                           + a*(1-b)*table[x1, y0][i] + a*b*table[x1, y1][i] for i in (0, 1))
            else:
                bw = table[min(table, key=lambda p: ((p[0]-r)**2+(p[1]-w)**2, p))]
        elif table:
            bw = table[pair]
        else:
            bw = tuple(v*n/max(1, r+w) for v, n in zip(self.bandwidths, pair))
        # An axis-only nearest measurement cannot describe the other direction.
        return [((bw[i] or self.bandwidths[i]*n/max(1, r+w))*1e9/n if n else 0)
                for i, n in enumerate(pair)]

    def next_completion_time(self):
        """Next service boundary, including latency and write-yield expiry."""
        self._dispatch()
        rates = self._rates()
        times = [t for t, _, _ in self._timers]
        for i, active in enumerate(self._active):
            for op in active:
                times.append(op.ready_at if op.ready_at > self.now else self.now + op.remaining/rates[i])
        if self.exclusive_rw:
            if self._rw_draining_to is None:
                deadlines = []
                if self._rw_phase == 'read' and self.queued_writes:
                    deadlines = [self._rw_phase_start + self.exclusive_read_quantum_s,
                                 self._oldest_pending_time() + self.write_max_pending_age_s]
                elif self._rw_phase == 'write' and self.queued_reads:
                    deadlines = [self._rw_phase_start + self.exclusive_write_quantum_s]
                times.extend(t for t in deadlines if t > self.now)
        elif (self._watermark_enabled() and self.queued_writes and self.active_reads
                and not self._watermark_draining):
            times.append(self._oldest_pending_time() + self.write_max_pending_age_s)
        elif (not self._watermark_enabled() and self.queued_writes
              and self.active_writes < self.write_workers and self._yield_remaining() > 0):
            times.append(self._deadline)
        return min(times, default=math.inf)

    def advance_to(self, now):
        if not math.isfinite(now) or now < self.now:
            raise ValueError('virtual SSD clock must be finite and monotonic')
        while True:
            boundary = self.next_completion_time()
            end = min(now, boundary)
            elapsed = end - self.now
            if self.active_reads:
                self.read_busy_time_s += elapsed
            if self.active_writes:
                self.write_busy_time_s += elapsed
            if self.active_reads or self.active_writes:
                self.io_busy_time_s += elapsed
            if self.exclusive_rw:
                elapsed = end - self.now
                if self.active_reads and self.active_writes:
                    self.exclusive_overlap_time_s += elapsed
                elif self.active_reads:
                    self.exclusive_read_time_s += elapsed
                elif self.active_writes:
                    self.exclusive_write_time_s += elapsed
            rates = self._rates()
            predicted = {op: max(self.now, op.ready_at) + op.remaining/rates[i]
                         for i, active in enumerate(self._active) for op in active}
            for i, active in enumerate(self._active):
                for op in active:
                    op.remaining = max(0.0, op.remaining - rates[i]*max(0.0, end-max(self.now, op.ready_at)))
            self.now = end
            done = []
            for direction, active in enumerate(self._active):
                for op in active[:]:
                    if op.ready_at <= end and (
                            op.remaining <= max(1e-6, 1e-9*op.total_bytes) or
                            (end == boundary and predicted[op] <= end + 1e-12)):
                        op.remaining = 0.0
                        if direction:
                            self.write_bytes_completed += op.total_bytes
                        else:
                            self.read_bytes_completed += op.total_bytes
                        active.remove(op)
                        done.extend(op.members or [op])
            for op in predicted:
                if op in done:
                    op.completed_at = end
                if not op.cancelled and op.progress_callback:
                    op.progress_callback(op)
            for _, _, progress in tuple(self._timers):
                if progress:
                    progress(end)
            timers = [item for item in self._timers if item[0] <= end]
            self._timers = [item for item in self._timers if item[0] > end]
            for op in done:
                op.completed_at = end
                if op.callback and not op.cancelled:
                    op.callback(end)
            for _, callback, _ in timers:
                callback(end)
            self._dispatch()
            if end == now:
                break
