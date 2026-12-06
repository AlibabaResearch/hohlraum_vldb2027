"""Out-of-tree parallel file I/O and exact metadata index hooks for stock SGLang HiCacheFile.

Installed at server startup (before HiCacheController / HiCacheFile instantiation)
so third_party/sglang remains unmodified while every native policy shares identical
multi-threaded read/write pools, write coalescing, exact metadata lookup, and
lock-free query pre-hashing.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from collections import deque
from contextlib import contextmanager
from contextlib import nullcontext
from pathlib import Path
from functools import wraps
import logging
import ctypes
import errno
import fcntl
import math
import mmap
import operator
import os
from queue import Empty
import threading
import struct
import time
from typing import Any, List, Optional, Set
import uuid

logger = logging.getLogger(__name__)

DEFAULT_READ_PRIORITY = False
DEFAULT_WRITE_YIELD_MAX_S = 0.1
DEFAULT_WRITE_YIELD_MIN_FREE_FRAC = 0.002

_INSTALLED = False

_yield_local = threading.local()
_RAM_READ = object()  # Successful RAM reads must bypass disk metadata updates.
_DIRECT_ALIGNMENT = 4096
_DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024
_direct_local = threading.local()
# CDLL calls release the GIL. Cache signatures once, never load libc per page.
_libc = ctypes.CDLL(None, use_errno=True)
_pread = _libc.pread
_pread.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64)
_pread.restype = ctypes.c_ssize_t
_memmove = _libc.memmove
_memmove.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
_memmove.restype = ctypes.c_void_p


def _cpu_tensor_ptr(tensor, expected=None):
    """Only expose storage when raw byte I/O preserves tensor semantics."""
    if (getattr(getattr(tensor, 'device', None), 'type', None) != 'cpu'
            or not tensor.is_contiguous()
            or getattr(tensor, 'is_conj', lambda: False)()
            or getattr(tensor, 'is_neg', lambda: False)()):
        return 0
    if expected is not None and tensor.numel() * tensor.element_size() != expected:
        return 0
    return tensor.data_ptr()


def _copy_tensor(target, source):
    """Use libc for ordinary CPU pages; retain custom/strided tensor support."""
    size = source.numel() * source.element_size()
    dst, src = _cpu_tensor_ptr(target, size), _cpu_tensor_ptr(source, size)
    if dst and src and target.dtype == source.dtype:
        _memmove(dst, src, size)
    else:
        target.copy_(source.reshape(target.shape))


def _pool_page_views(host_pool, page_offset, spec):
    """Return CPU slices in the flat-page order of known pool contracts.

    Unknown pools keep their setter/getter semantics. Validate *all* layers
    before touching any destination. Views retain their underlying storage.
    """
    try:
        import torch

        shape, dtype = spec
        index = operator.index(page_offset)
        layers = operator.index(host_pool.layer_num)
        elements = math.prod(shape)
        layout = host_pool.layout
        if index < 0 or layers <= 0 or elements <= 0 or host_pool.dtype != dtype:
            return None

        buffer = getattr(host_pool, 'kv_buffer', None)
        if hasattr(host_pool, 'slot_page_size'):
            # DeepSeekV4PagedHostPool stores one byte item per layer/slot.
            page_size = operator.index(host_pool.slot_page_size)
            items = operator.index(host_pool.item_bytes)
            if (page_size <= 0 or items <= 0 or index % page_size
                    or elements != layers * items):
                return None
            slot = index // page_size
            if layout in ('page_first', 'page_first_direct'):
                if not isinstance(buffer, torch.Tensor) or slot >= buffer.shape[0]:
                    return None
                views = [buffer[slot]]
            elif layout == 'layer_first':
                if (not isinstance(buffer, (torch.Tensor, list, tuple))
                        or len(buffer) != layers):
                    return None
                if any(not isinstance(buffer[i], torch.Tensor)
                       or slot >= buffer[i].shape[0] for i in range(layers)):
                    return None
                views = [buffer[i][slot] for i in range(layers)]
                if any(v.numel() != items for v in views):
                    return None
            else:
                return None
        else:
            page_size = operator.index(host_pool.page_size)
            if page_size <= 0:
                return None
            end = index + page_size
            if buffer is not None:
                # MHA: a single tensor holds K followed by V in flat pages.
                heads = operator.index(host_pool.head_num)
                dim = operator.index(host_pool.head_dim)
                if (not isinstance(buffer, torch.Tensor) or heads <= 0 or dim <= 0
                        or elements != 2 * layers * page_size * heads * dim):
                    return None
                if layout == 'layer_first':
                    if (buffer.ndim != 5 or buffer.shape[:2] != (2, layers)
                            or buffer.shape[3:] != (heads, dim) or end > buffer.shape[2]):
                        return None
                    views = [buffer[k, l, index:end]
                             for k in range(2) for l in range(layers)]
                elif layout == 'page_first':
                    if (buffer.ndim != 5 or buffer.shape[0] != 2
                            or buffer.shape[2:] != (layers, heads, dim)
                            or end > buffer.shape[1]):
                        return None
                    views = [buffer[k, index:end] for k in range(2)]
                elif layout in ('page_first_direct', 'page_head'):
                    tail = ((layers, page_size, heads, dim) if layout == 'page_first_direct'
                            else (heads, page_size, layers, dim))
                    slot = index // page_size
                    if (index % page_size or buffer.ndim != 6 or buffer.shape[0] != 2
                            or buffer.shape[2:] != tail or slot + 1 > buffer.shape[1]):
                        return None
                    views = [buffer[k, slot:slot + 1] for k in range(2)]
                elif layout == 'page_unified':
                    slot = index // page_size
                    if index % page_size or slot + 1 > buffer.shape[0]:
                        return None
                    views = [buffer[slot:slot + 1]]
                else:
                    return None
            else:
                # MLA: only the latent K tensor participates in this contract.
                buffer = host_pool.k_buffer
                if not isinstance(buffer, torch.Tensor):
                    return None
                if layout == 'layer_first':
                    if buffer.ndim < 2 or buffer.shape[0] != layers or end > buffer.shape[1]:
                        return None
                    views = [buffer[l, index:end] for l in range(layers)]
                elif layout == 'page_first':
                    if buffer.ndim < 2 or buffer.shape[1] != layers or end > buffer.shape[0]:
                        return None
                    views = [buffer[index:end]]
                elif layout == 'page_first_direct':
                    slot = index // page_size
                    if (index % page_size or buffer.ndim < 3 or buffer.shape[1:3] != (layers, page_size)
                            or slot + 1 > buffer.shape[0]):
                        return None
                    views = [buffer[slot:slot + 1]]
                else:
                    return None
        if (sum(v.numel() for v in views) == elements
                and all(isinstance(v, torch.Tensor) and v.dtype == dtype
                        and _cpu_tensor_ptr(v) for v in views)):
            return views
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RuntimeError):
        pass
    return None


class _SharedRWGate:
    """Directory-wide gate memory. All mmap access is protected by flock.

    The header and sixteen 64-byte slots require 1088 bytes (not 1024).
    A local lock is also required: flock on one fd does not serialize threads.
    """

    SIZE = 64 + 16 * 64

    def __init__(self, file_path, tp_rank, name, initial_header):
        self._lock = threading.RLock()
        self._closed = False
        self._slot_index = tp_rank % 16
        os.makedirs(file_path, exist_ok=True)
        self._lock_fd = os.open(os.path.join(file_path, name + '.lock'),
                                os.O_CREAT | os.O_RDWR, 0o600)
        try:
            self._shm_fd = os.open(os.path.join(file_path, name + '.shm'),
                                   os.O_CREAT | os.O_RDWR, 0o600)
            with self._lock:
                fcntl.flock(self._lock_fd, fcntl.LOCK_EX)
                try:
                    if os.fstat(self._shm_fd).st_size < self.SIZE:
                        os.ftruncate(self._shm_fd, self.SIZE)
                    self._mmap = mmap.mmap(self._shm_fd, self.SIZE)
                    if self.HEADER.unpack_from(self._mmap)[0] != self.MAGIC:
                        self._mmap[:] = bytes(self.SIZE)
                        self.HEADER.pack_into(self._mmap, 0, self.MAGIC, *initial_header)
                    self._live_slots_locked()
                    slot = self._own_slot()
                    if slot[0]:
                        raise RuntimeError(f'RW gate rank slot {self._slot_index} already owned by PID {slot[0]}')
                    slot[0] = os.getpid()
                    self._save_slot(slot)
                finally:
                    fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
        except BaseException:
            if hasattr(self, '_mmap'):
                self._mmap.close()
            if hasattr(self, '_shm_fd'):
                os.close(self._shm_fd)
            os.close(self._lock_fd)
            raise

    @contextmanager
    def _locked(self):
        with self._lock:
            if self._closed:
                raise RuntimeError('RW gate is closed')
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)

    def _own_slot(self):
        return list(self.SLOT.unpack_from(self._mmap, 64 + self._slot_index * 64))

    def _save_slot(self, slot):
        self.SLOT.pack_into(self._mmap, 64 + self._slot_index * 64, *slot)

    def _live_slots_locked(self):
        slots = []
        for i in range(16):
            offset = 64 + i * 64
            slot = self.SLOT.unpack_from(self._mmap, offset)
            if slot[0] > 0:
                try:
                    os.kill(slot[0], 0)
                except ProcessLookupError:
                    self._mmap[offset:offset + 64] = bytes(64)
                    continue
                except PermissionError:
                    pass  # A live process owned by another user.
                slots.append(slot)
        return slots


class SharedExclusiveRWGate(_SharedRWGate):
    """Original exclusive read/write admission policy."""

    READ, WRITE, NONE = 0, 1, -1
    HEADER = struct.Struct('<Qiiqqqq16x')
    SLOT = struct.Struct('<5i3qi16x')
    MAGIC = 0x484F484C52574731

    def __init__(self, file_path, tp_rank=0, *, exclusive_read_quantum_s=3.0,
                 exclusive_write_quantum_s=1.0, exclusive_write_trigger_frac=0.50,
                 write_max_pending_age_s=5.0):
        self._waiting_writes = 0
        self._waiting_write_times = []
        self._bounce_oldest_ns = 0
        self._read_quantum_ns = int(exclusive_read_quantum_s * 1e9)
        self._write_quantum_ns = int(exclusive_write_quantum_s * 1e9)
        self._trigger_frac = exclusive_write_trigger_frac
        self._max_age_ns = int(write_max_pending_age_s * 1e9)
        super().__init__(file_path, tp_rank, '.hohlraum_rw_gate',
                         (self.READ, self.NONE, time.monotonic_ns(), 0, 0, 0))

    def _update_phase_locked(self, now_ns):
        slots = self._live_slots_locked()
        active_r, active_w, queued_r, queued_w, used, cap = (
            sum(s[i] for s in slots) for i in range(1, 7))
        oldest = min((s[7] for s in slots if s[7] > 0), default=0)
        low = any(s[8] for s in slots)
        header = list(self.HEADER.unpack_from(self._mmap))

        def switch(phase):
            if header[1] != phase:
                header[4] += 1
            header[1:4] = [phase, self.NONE, now_ns]

        if active_r == 0 and queued_r == 0 and queued_w > 0:
            if header[1] != self.WRITE or header[2] != self.NONE:
                switch(self.WRITE)
        elif active_w == 0 and queued_w == 0 and queued_r > 0:
            if header[1] != self.READ or header[2] != self.NONE:
                switch(self.READ)
        if header[2] == self.NONE:
            elapsed = now_ns - header[3]
            if header[1] == self.READ and queued_w > 0:
                high = cap == 0 or used >= self._trigger_frac * cap
                urgent = cap > 0 and used >= .90 * cap
                age_due = oldest > 0 and now_ns - oldest >= self._max_age_ns
                if low or urgent or (elapsed >= self._read_quantum_ns and (high or age_due)):
                    header[2] = self.WRITE
            elif header[1] == self.WRITE and queued_r > 0:
                critical = cap > 0 and used >= .95 * cap
                if elapsed >= self._write_quantum_ns and not low and not critical:
                    header[2] = self.READ
        if header[2] == self.WRITE and active_r == 0:
            switch(self.WRITE)
        if header[2] == self.READ and active_w == 0:
            switch(self.READ)
        self.HEADER.pack_into(self._mmap, 0, *header)
        return header, active_r, active_w

    def update_write_state(self, queued_writes, bounce_used_bytes, bounce_cap_bytes,
                           oldest_write_ns, host_low_free=False):
        with self._locked():
            self._bounce_oldest_ns = oldest_write_ns
            slot = self._own_slot()
            slot[4:] = [queued_writes + self._waiting_writes, bounce_used_bytes,
                        bounce_cap_bytes, self._oldest_write_ns(), int(host_low_free)]
            self._save_slot(slot)
            self._update_phase_locked(time.monotonic_ns())

    def _oldest_write_ns(self):
        return min((t for t in [self._bounce_oldest_ns, *self._waiting_write_times] if t),
                   default=0)

    @contextmanager
    def _phase(self, write):
        queued_idx, active_idx = (4, 2) if write else (3, 1)
        queued = active = False
        enqueued_ns = time.monotonic_ns()
        try:
            with self._locked():
                slot = self._own_slot()
                slot[queued_idx] += 1
                if write:
                    self._waiting_writes += 1
                    self._waiting_write_times.append(enqueued_ns)
                    slot[7] = self._oldest_write_ns()
                self._save_slot(slot)
                queued = True
            while True:
                with self._locked():
                    header, active_r, active_w = self._update_phase_locked(time.monotonic_ns())
                    if (header[1] == int(write) and header[2] == self.NONE
                            and (active_r if write else active_w) == 0):
                        slot = self._own_slot()
                        slot[queued_idx] -= 1
                        slot[active_idx] += 1
                        if write:
                            self._waiting_writes -= 1
                            self._waiting_write_times.remove(enqueued_ns)
                            slot[7] = self._oldest_write_ns()
                        self._save_slot(slot)
                        header[6 if write else 5] += 1
                        self.HEADER.pack_into(self._mmap, 0, *header)
                        queued, active = False, True
                        break
                time.sleep(.002 if write else .001)
            yield
        finally:
            if queued or active:
                with self._locked():
                    slot = self._own_slot()
                    slot[active_idx if active else queued_idx] -= 1
                    if write and queued:
                        self._waiting_writes -= 1
                        self._waiting_write_times.remove(enqueued_ns)
                        slot[7] = self._oldest_write_ns()
                    self._save_slot(slot)
                    self._update_phase_locked(time.monotonic_ns())

    def read_phase(self):
        return self._phase(False)

    def write_phase(self):
        return self._phase(True)

    def stats(self):
        with self._locked():
            h, ar, aw = self._update_phase_locked(time.monotonic_ns())
            return dict(phase=h[1], switches=h[4], read_ops=h[5], write_ops=h[6],
                        active_reads=ar, active_writes=aw,
                        host_low_free=sum(s[8] for s in self._live_slots_locked()))

    def close(self):
        with self._lock:
            if self._closed:
                return
            with self._locked():
                slot = self._own_slot()
                if any(slot[1:4]) or self._waiting_writes:
                    raise RuntimeError('Cannot close an active RW gate')
                self._save_slot([0] * 9)
                self._update_phase_locked(time.monotonic_ns())
            self._closed = True
            self._mmap.close()
            os.close(self._shm_fd)
            os.close(self._lock_fd)


class PreemptiveRWGate(_SharedRWGate):
    """Read priority below high water; uninterrupted draining under pressure.

    Reads only register activity: they never wait for a writer. Writers consult
    the shared state once per page, and only take chunk locks while preemptible.
    """

    HEADER = struct.Struct('<Qi4x4q16x')
    SLOT = struct.Struct('<3i4x2q2i24x')
    MAGIC = 0x484F484C50525731

    def __init__(self, file_path, tp_rank=0, *, high_water=.75, low_water=.50):
        if not 0 <= low_water < high_water <= 1:
            raise ValueError('preempt watermarks must satisfy 0 <= low < high <= 1')
        self.high_water, self.low_water = high_water, low_water
        super().__init__(file_path, tp_rank, '.hohlraum_preempt_rw_gate', (0, 0, 0, 0, 0))

    def _update_draining_locked(self):
        slots = self._live_slots_locked()
        total_used = sum(s[3] for s in slots)
        total_cap = sum(s[4] for s in slots)
        fill = total_used / total_cap if total_cap > 0 else 1.0
        any_waiters = sum(s[5] for s in slots) > 0
        any_low = any(s[6] for s in slots)
        h = list(self.HEADER.unpack_from(self._mmap))
        draining = h[1]
        if fill >= self.high_water or any_waiters or any_low:
            draining = 1
        elif draining == 1 and fill <= self.low_water and not any_waiters and not any_low:
            draining = 0
        if draining != h[1]:
            h[1] = draining
            h[2] += 1
        self.HEADER.pack_into(self._mmap, 0, *h)
        return h, slots

    def update_write_state(self, queued_writes, bounce_used_bytes, bounce_cap_bytes,
                           oldest_write_ns, host_low_free=False, *, bounce_waiters=0):
        with self._locked():
            slot = self._own_slot()
            slot[3:] = [bounce_used_bytes, bounce_cap_bytes, bounce_waiters, int(host_low_free)]
            self._save_slot(slot)
            self._update_draining_locked()

    @contextmanager
    def _phase(self, write):
        active_index, ops_index = (2, 4) if write else (1, 3)
        with self._locked():
            slot = self._own_slot()
            slot[active_index] += 1
            self._save_slot(slot)
            h = list(self.HEADER.unpack_from(self._mmap))
            h[ops_index] += 1
            self.HEADER.pack_into(self._mmap, 0, *h)
        try:
            yield
        finally:
            with self._locked():
                slot = self._own_slot()
                slot[active_index] -= 1
                self._save_slot(slot)

    def read_phase(self):
        return self._phase(False)

    def write_phase(self):
        return self._phase(True)

    def is_draining(self):
        with self._locked():
            h, _ = self._update_draining_locked()
            return bool(h[1])

    def should_write_full_page(self):
        return self.is_draining()

    def wait_before_chunk(self):
        """Return True when the rest of this page should drain without locks."""
        while True:
            with self._locked():
                h, slots = self._update_draining_locked()
                if h[1] or sum(s[1] for s in slots) == 0:
                    return bool(h[1])
                h[5] += 1
                self.HEADER.pack_into(self._mmap, 0, *h)
            time.sleep(.001)

    def stats(self):
        with self._locked():
            h, slots = self._update_draining_locked()
            return dict(draining=h[1], switches=h[2], read_ops=h[3], write_ops=h[4],
                        yield_events=h[5], active_reads=sum(s[1] for s in slots),
                        active_writes=sum(s[2] for s in slots),
                        bounce_waiters=sum(s[5] for s in slots))

    def close(self):
        with self._lock:
            if self._closed:
                return
            with self._locked():
                slot = self._own_slot()
                if any(slot[1:3]) or slot[5]:
                    raise RuntimeError('Cannot close an active RW gate')
                self._save_slot([0] * 7)
                self._update_draining_locked()
            self._closed = True
            self._mmap.close()
            os.close(self._shm_fd)
            os.close(self._lock_fd)


def _aligned_scratch(size):
    """One reusable, page-aligned anonymous mapping per I/O thread."""
    size = max(_DIRECT_ALIGNMENT, (size + _DIRECT_ALIGNMENT - 1) // _DIRECT_ALIGNMENT * _DIRECT_ALIGNMENT)
    buf = getattr(_direct_local, 'buffer', None)
    if buf is None or len(buf) < size:
        replacement = mmap.mmap(-1, size)
        if buf is not None:
            try:
                buf.close()
            except BaseException:
                replacement.close()
                raise
        buf = _direct_local.buffer = replacement
    return buf


def _direct_unsupported(exc):
    return exc.errno in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOTSUP)


def _open_direct(path, flags):
    while True:
        try:
            return os.open(path, flags, 0o644)
        except InterruptedError:
            continue
        except OSError as exc:
            if not _direct_unsupported(exc):
                raise
            return None


def _read_direct_into_tensor(tensor_path, target, expected, torch, *, gate=None):
    """Return False to retry buffered; aligned CPU tensors avoid the copy."""
    direct_flag = getattr(os, 'O_DIRECT', 0)
    ptr = _cpu_tensor_ptr(target, expected)
    if not direct_flag or expected <= 0 or expected % _DIRECT_ALIGNMENT or not ptr:
        return False
    if os.stat(tensor_path).st_size != expected:
        return False
    fd = _open_direct(tensor_path, os.O_RDONLY | direct_flag)
    if fd is None:
        return False
    try:
        read_ptr = ptr
        if ptr % _DIRECT_ALIGNMENT:
            buf = _aligned_scratch(expected)
            read_ptr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        with gate.read_phase() if gate is not None else nullcontext():
            total = 0
            while total < expected:
                n = _pread(fd, read_ptr + total, expected - total, total)
                if n < 0:
                    err = ctypes.get_errno()
                    if err == errno.EINTR:
                        continue
                    raise OSError(err, os.strerror(err))
                if not n:
                    raise IOError(f'Short direct read: {total}/{expected}')
                total += n
                if total < expected and total % _DIRECT_ALIGNMENT:
                    return False  # Retry from offset zero with buffered I/O.
        if read_ptr != ptr:
            _memmove(ptr, read_ptr, expected)
        return True
    except OSError as exc:
        if not _direct_unsupported(exc):
            raise
        return False
    finally:
        os.close(fd)


def _write_all(fd, view, *, aligned=False):
    total = 0
    while total < len(view):
        try:
            written = os.write(fd, view[total:])
        except InterruptedError:
            continue
        if not written:
            raise IOError('Short write')
        total += written
        if aligned and total < len(view) and total % _DIRECT_ALIGNMENT:
            raise OSError(errno.EINVAL, 'Unaligned short direct write')


def _write_chunks(fd, view, chunk_bytes, before_chunk, *, aligned=False):
    total = 0
    while total < len(view):
        if before_chunk is not None and before_chunk():
            before_chunk = None  # Draining is sticky until this page completes.
        size = min(chunk_bytes if before_chunk is not None else len(view),
                   len(view) - total)
        if aligned:
            buf = _aligned_scratch(size)
            with memoryview(buf)[:size] as scratch:
                scratch[:] = view[total:total + size]
                _write_all(fd, scratch, aligned=True)
        else:
            _write_all(fd, view[total:total + size])
        total += size


def _preempt_write_options(gate, chunk_bytes):
    if isinstance(gate, PreemptiveRWGate):
        return dict(chunk_bytes=chunk_bytes, before_chunk=(
            None if gate.should_write_full_page() else gate.wait_before_chunk))
    return dict(chunk_bytes=chunk_bytes)


def _write_bytes_to_file(tmp_path, raw_bytes, *, fsync=False, direct_io=False,
                         chunk_bytes=_DEFAULT_CHUNK_BYTES, before_chunk=None):
    """Write a page, returning whether direct I/O completed successfully."""
    # Keep a draining decision across a direct-to-buffered retry of this page.
    callback = before_chunk
    if callback is not None:
        def before_chunk():
            nonlocal callback
            if callback is None:
                return True
            if callback():
                callback = None
                return True
            return False

    chunk_bytes = max(_DIRECT_ALIGNMENT, int(chunk_bytes) // _DIRECT_ALIGNMENT * _DIRECT_ALIGNMENT)
    direct_flag = getattr(os, 'O_DIRECT', 0)
    with memoryview(raw_bytes).cast('B') as view:
        if direct_io and direct_flag and len(view) > 0 and len(view) % _DIRECT_ALIGNMENT == 0:
            fd = _open_direct(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | direct_flag)
            if fd is not None:
                try:
                    try:
                        _write_chunks(fd, view, chunk_bytes, before_chunk, aligned=True)
                    except OSError as exc:
                        if not _direct_unsupported(exc):
                            raise
                    else:
                        if fsync:
                            (os.fdatasync if hasattr(os, 'fdatasync') else os.fsync)(fd)
                        return True
                finally:
                    os.close(fd)
        # Reopen with truncation after a failed direct write, including partial I/O.
        with open(tmp_path, 'wb', buffering=0) as stream:
            if direct_io or before_chunk is not None:
                _write_chunks(stream.fileno(), view, chunk_bytes, before_chunk)
            else:
                # Preserve the original buffered path when the new modes are off.
                _write_buffered(stream, view)
            if fsync:
                (os.fdatasync if hasattr(os, 'fdatasync') else os.fsync)(stream.fileno())
            if fsync or direct_io:
                if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
                    os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return False


def _write_buffered(stream, view):
    total = 0
    while total < len(view):
        try:
            written = stream.write(view[total:])
        except InterruptedError:
            continue
        if not written:
            raise IOError('Short write')
        total += written


class AsyncWriteBounceBuffer:
    """Bounded FIFO RAM ownership through disk replacement and metadata commit."""

    def __init__(self, cap_bytes, tp_rank=0, *, gate=None, write_fsync=False,
                 host_low_free=lambda: False, direct_io=False,
                 chunk_bytes=_DEFAULT_CHUNK_BYTES, on_io_complete=None):
        self.cap_bytes = int(cap_bytes)
        if self.cap_bytes <= 0:
            raise ValueError('Bounce capacity must be positive')
        self._gate, self._write_fsync = gate, write_fsync
        self._direct_io, self._chunk_bytes = direct_io, chunk_bytes
        self._on_io_complete = on_io_complete
        self._bounce_waiters = 0
        self._host_low_free = host_low_free
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._queue = deque()
        self._inflight: dict[str, bytes] = {}
        self._active = None
        self._closed = self._clearing = False
        self._worker_error = None
        self.used_bytes = self.peak_bytes = self.full_events = 0
        self.copied_pages = self.ram_read_hits = 0
        self._thread = threading.Thread(target=self._flush_worker, daemon=True,
                                        name=f'hicache-bounce-flush-tp{tp_rank}')
        with self._cond:
            self._publish_locked()
        self._thread.start()

    def _publish_locked(self):
        if self._gate is not None:
            oldest = self._active[5] if self._active else (self._queue[0][5] if self._queue else 0)
            self._gate.update_write_state(len(self._queue) + int(self._active is not None),
                                          self.used_bytes, self.cap_bytes, oldest,
                                          self._host_low_free(),
                                          **({'bounce_waiters': self._bounce_waiters}
                                             if isinstance(self._gate, PreemptiveRWGate) else {}))

    def submit(self, suffixed, tensor_path, raw_bytes, on_commit, on_abort):
        raw_bytes = bytes(raw_bytes)
        with self._cond:
            while True:
                self._raise_worker_error_locked()
                if self._closed:
                    raise RuntimeError('Bounce buffer is closed')
                if len(raw_bytes) > self.cap_bytes:
                    return False
                if suffixed in self._inflight:
                    raise ValueError(f'Duplicate inflight key: {suffixed}')
                if not self._clearing and self.used_bytes + len(raw_bytes) <= self.cap_bytes:
                    break
                self.full_events += 1
                waiting_for_space = (isinstance(self._gate, PreemptiveRWGate)
                                     and self.used_bytes + len(raw_bytes) > self.cap_bytes)
                if waiting_for_space:
                    self._bounce_waiters += 1
                try:
                    self._publish_locked()
                    self._cond.wait(.02)
                finally:
                    if waiting_for_space:
                        self._bounce_waiters -= 1
                        self._publish_locked()
            self._queue.append((suffixed, tensor_path, raw_bytes, on_commit, on_abort,
                                time.monotonic_ns()))
            self._inflight[suffixed] = raw_bytes
            self.used_bytes += len(raw_bytes)
            self.peak_bytes = max(self.peak_bytes, self.used_bytes)
            self.copied_pages += 1
            self._publish_locked()
            self._cond.notify_all()
        return True

    def get_inflight(self, suffixed):
        with self._lock:
            raw = self._inflight.get(suffixed)
            if raw is not None:
                self.ram_read_hits += 1
            return raw

    def has_inflight(self, suffixed):
        with self._lock:
            return suffixed in self._inflight

    def inflight_keys(self):
        with self._lock:
            return set(self._inflight)

    def _flush_worker(self):
        try:
            self._drain_queue()
        except BaseException as exc:
            with self._cond:
                self._worker_error = exc
                self._cond.notify_all()
            logger.exception('Bounce worker failed')

    def _raise_worker_error_locked(self):
        if self._worker_error is not None:
            raise RuntimeError('Bounce worker failed') from self._worker_error

    def _drain_queue(self):
        while True:
            with self._cond:
                while not self._queue:
                    if self._closed:
                        return
                    self._cond.wait()
                item = self._active = self._queue.popleft()
            key, path, raw, commit, abort, _ = item
            tmp, error = None, None
            try:
                try:
                    tmp = os.path.join(os.path.dirname(path), f'.{uuid.uuid4().hex}.tmp')
                    with self._gate.write_phase() if self._gate else nullcontext():
                        direct = _write_bytes_to_file(
                            tmp, raw, fsync=self._write_fsync, direct_io=self._direct_io,
                            **_preempt_write_options(self._gate, self._chunk_bytes))
                        if self._direct_io and self._on_io_complete is not None:
                            self._on_io_complete('write', direct)
                        os.replace(tmp, path)
                        commit()
                except BaseException as exc:
                    error = exc
                    logger.exception('Bounce flush failed for %s', key)
                    try:
                        abort()
                    except BaseException as exc:
                        error = exc
                        logger.exception('Bounce abort failed for %s', key)
                finally:
                    if tmp is not None:
                        try:
                            os.unlink(tmp)
                        except FileNotFoundError:
                            pass
                        except BaseException as exc:
                            error = exc
            finally:
                with self._cond:
                    self._inflight.pop(key, None)
                    self.used_bytes -= len(raw)
                    self._active = None
                    try:
                        self._publish_locked()
                    except BaseException as exc:
                        error = exc
                    finally:
                        if error is not None:
                            self._worker_error = error
                        self._cond.notify_all()

    def flush_all(self, timeout_s=30.0):
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        with self._cond:
            while self._inflight:
                self._raise_worker_error_locked()
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError('Timed out draining bounce buffer')
                self._cond.wait(remaining)
            self._raise_worker_error_locked()

    def clear(self):
        with self._cond:
            while self._clearing:
                self._cond.wait()
            if self._closed:
                raise RuntimeError('Bounce buffer is closed')
            self._clearing = True
            error = None
            try:
                while self._queue:
                    key, _, raw, _, abort, _ = self._queue.popleft()
                    try:
                        abort()
                    except BaseException as exc:
                        error = exc
                    finally:
                        self._inflight.pop(key, None)
                        self.used_bytes -= len(raw)
                self._publish_locked()
                while self._active is not None:
                    self._cond.wait(.02)
                self._worker_error = error
                if error is not None:
                    self._raise_worker_error_locked()
            finally:
                self._clearing = False
                self._cond.notify_all()

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._thread.join()  # Never abandon acknowledged pages on shutdown.
        self.flush_all(timeout_s=None)


def persisted_ssd_keys(backend):
    """Snapshot logical keys from simulator metadata or a native file backend."""
    stored = getattr(backend, 'storage', None)
    if stored is not None:
        with getattr(backend, 'lock', nullcontext()):
            return set(stored)
    bounce = getattr(backend, '_bounce_buffer', None)
    # Snapshot RAM first: committed metadata is published before RAM is removed.
    inflight = bounce.inflight_keys() if bounce is not None else set()
    with getattr(backend, '_exact_index_lock', nullcontext()):
        index = getattr(backend, '_exact_index', None)
        persisted = set(index) if index is not None else None
    if persisted is None:
        directory = getattr(backend, 'file_path', None)
        persisted = ({p.stem for p in Path(directory).glob('*.bin') if p.is_file()}
                     if directory else set())
    suffix = getattr(backend, 'config_suffix', '')
    persisted.update(inflight)
    return {key[:-len(suffix)] if suffix else key for key in persisted
            if not suffix or key.endswith(suffix)}


@contextmanager
def _yield_guard():
    outer = not hasattr(_yield_local, 'yielded')
    if outer:
        _yield_local.yielded = False
    try:
        yield
    finally:
        if outer:
            del _yield_local.yielded


def _guard_io(fn):
    @wraps(fn)
    def guarded(self, *args, **kwargs):
        with self._work_guard():
            return fn(self, *args, **kwargs)
    return guarded


def _guard_write(fn):
    @wraps(fn)
    @_guard_io
    def guarded(*args, **kwargs):
        with _yield_guard(), getattr(args[0], '_submission_lock', nullcontext()):
            return fn(*args, **kwargs)
    return guarded


def write_yield_remaining(active_reads, read_priority, deadline=None, *,
                          now_fn=time.monotonic, free_check=lambda: True,
                          max_s=DEFAULT_WRITE_YIELD_MAX_S):
    """One iteration of the native bounded read-over-write wait."""
    if not read_priority or max_s <= 0 or not active_reads or not free_check():
        return deadline, 0.0
    now = now_fn()
    deadline = now + max_s if deadline is None else deadline
    return deadline, max(0.0, deadline - now)


def coalesce_backup_operations(operation, take_next, batch_size):
    """Consume compatible FIFO backups, returning the first incompatible item."""
    ops = [operation]
    keys = getattr(operation, 'hash_value', None)
    if not keys:
        return ops, None
    total, seen = len(keys), set(keys)
    while total < batch_size:
        try:
            nxt = take_next()
        except (Empty, IndexError):
            break
        if nxt is None:
            break
        keys = getattr(nxt, 'hash_value', None)
        if not keys or total + len(keys) > batch_size or any(k in seen for k in keys):
            return ops, nxt
        ops.append(nxt)
        total += len(keys)
        seen.update(keys)
    return ops, None


def _parse_bool_env(name: str) -> Optional[bool]:
    val = os.environ.get(name)
    if val is None:
        return None
    return val.strip().lower() in ("1", "true", "yes", "on")


def _file_option(extra, name, env, default):
    raw = extra.get(name)
    if raw is None:
        raw = os.environ.get(env, default)
    if isinstance(default, bool):
        return raw.strip().lower() in ('1', 'true', 'yes', 'on') if isinstance(raw, str) else bool(raw)
    try:
        value = float(raw)
        return value if math.isfinite(value) and value >= 0 else default
    except (ValueError, TypeError):
        return default


def _install_hicache_file_hooks() -> None:
    import torch
    from sglang.srt.mem_cache.hicache_storage import (
        HiCacheFile,
        HiCacheStorageExtraInfo,
        PoolTransfer,
    )

    if getattr(HiCacheFile, "_hohlraum_parallel_io_installed", False):
        return

    orig_init = HiCacheFile.__init__
    orig_exists = HiCacheFile.exists
    orig_collect = HiCacheFile._collect_existing_component_keys
    orig_clear = HiCacheFile.clear
    orig_batch_set_v2 = getattr(HiCacheFile, 'batch_set_v2', None)

    @wraps(orig_init)
    def __init__(self, storage_config):
        extra = storage_config.extra_config or {}
        exclusive = _file_option(extra, 'exclusive_rw', 'SGLANG_HICACHE_FILE_EXCLUSIVE_RW', False)
        preempt = _file_option(extra, 'preempt_rw', 'SGLANG_HICACHE_FILE_PREEMPT_RW', False)
        if exclusive and preempt:
            raise ValueError('exclusive_rw and preempt_rw are mutually exclusive')
        self._direct_io = _file_option(extra, 'direct_io', 'SGLANG_HICACHE_FILE_DIRECT_IO', False)
        chunk_mb = max(.25, _file_option(extra, 'preempt_chunk_mb',
                                         'SGLANG_HICACHE_FILE_PREEMPT_CHUNK_MB', 4.0))
        self._preempt_chunk_bytes = int(chunk_mb * 1024 * 1024) // _DIRECT_ALIGNMENT * _DIRECT_ALIGNMENT
        high_water = _file_option(extra, 'preempt_high_water',
                                   'SGLANG_HICACHE_FILE_PREEMPT_HIGH_WATER', .75)
        low_water = _file_option(extra, 'preempt_low_water',
                                  'SGLANG_HICACHE_FILE_PREEMPT_LOW_WATER', .50)
        if preempt and not 0 <= low_water < high_water <= 1:
            raise ValueError('preempt watermarks must satisfy 0 <= low < high <= 1')
        orig_init(self, storage_config)
        self._direct_stats_lock = threading.Lock()
        self._direct_read_ops = self._direct_read_fallbacks = 0
        self._direct_read_zero_copy_ops = self._direct_read_copy_ops = 0
        self._direct_write_ops = self._direct_write_fallbacks = 0
        self._pool_fast_copy_reads = self._pool_fallback_reads = 0
        tp_rank = storage_config.tp_rank
        tp_size = storage_config.tp_size
        is_mla_model = storage_config.is_mla_model

        exact_idx_raw = extra.get("exact_metadata_index")
        if exact_idx_raw is None:
            exact_idx_raw = _parse_bool_env("SGLANG_HICACHE_FILE_EXACT_INDEX")
        self._exact_index_lock = threading.Lock()
        self._exact_index: Optional[Set[str]] = None
        if bool(exact_idx_raw) and (not is_mla_model or tp_size == 1):
            self._exact_index = set()
            self._scan_existing_files_to_exact_index()
            prev_on_evict = getattr(self._evictor, "_on_evict", None)

            def _chained_on_evict(suffixed_key: str) -> None:
                if prev_on_evict is not None:
                    prev_on_evict(suffixed_key)
                if self._exact_index is not None:
                    with self._exact_index_lock:
                        self._exact_index.discard(suffixed_key)

            self._evictor._on_evict = _chained_on_evict

        workers_raw = extra.get("io_workers")
        if workers_raw is None:
            workers_raw = os.environ.get("SGLANG_HICACHE_FILE_IO_WORKERS")
        try:
            self._io_workers = max(1, int(workers_raw)) if workers_raw is not None else 8
        except (TypeError, ValueError):
            self._io_workers = 8
        self._io_executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(
                max_workers=self._io_workers,
                thread_name_prefix=f"hicache-file-io-tp{tp_rank}",
            )
            if self._io_workers > 1
            else None
        )

        write_workers_raw = extra.get("write_workers")
        if write_workers_raw is None:
            write_workers_raw = os.environ.get("SGLANG_HICACHE_FILE_WRITE_WORKERS")
        try:
            self._write_workers = (
                max(1, int(write_workers_raw))
                if write_workers_raw is not None
                else self._io_workers
            )
        except (TypeError, ValueError):
            self._write_workers = self._io_workers
        self._write_executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(
                max_workers=self._write_workers,
                thread_name_prefix=f"hicache-file-write-tp{tp_rank}",
            )
            if self._write_workers > 1
            else None
        )
        self._scratch_local = threading.local()
        self._flat_page_specs: dict[int, tuple[torch.Size, torch.dtype]] = {}

        # Read-over-Write priority: background writes yield while foreground
        # reads are active, as long as Host DRAM free space stays above the
        # low-water threshold (default 0.2%) and within a bounded max yield time.
        rp_raw = extra.get("read_priority")
        if rp_raw is None:
            rp_raw = _parse_bool_env("SGLANG_HICACHE_FILE_READ_PRIORITY")
        self._read_priority = DEFAULT_READ_PRIORITY if rp_raw is None else bool(rp_raw)
        try:
            self._write_yield_max_s = max(
                0.0,
                float(
                    extra.get(
                        "write_yield_max_s",
                        os.environ.get("SGLANG_HICACHE_FILE_WRITE_YIELD_MAX_S", DEFAULT_WRITE_YIELD_MAX_S),
                    )
                ),
            )
        except (TypeError, ValueError):
            self._write_yield_max_s = DEFAULT_WRITE_YIELD_MAX_S
        try:
            self._write_yield_min_free_frac = max(
                0.0,
                float(
                    extra.get(
                        "write_yield_min_free_frac",
                        os.environ.get(
                            "SGLANG_HICACHE_FILE_WRITE_YIELD_MIN_FREE_FRAC", DEFAULT_WRITE_YIELD_MIN_FREE_FRAC
                        ),
                    )
                ),
            )
        except (TypeError, ValueError):
            self._write_yield_min_free_frac = DEFAULT_WRITE_YIELD_MIN_FREE_FRAC
        self._io_cond = threading.Condition()
        self._active_reads = 0
        self._active_work = 0
        self._operation_local = threading.local()
        self._closing = self._closed = self._clearing = False
        bounce_gb = _file_option(extra, 'write_bounce_buffer_gb',
                                 'SGLANG_HICACHE_FILE_WRITE_BOUNCE_GB', 0.0)
        self._write_fsync = _file_option(extra, 'write_fsync',
                                         'SGLANG_HICACHE_FILE_WRITE_FSYNC', exclusive and not self._direct_io)
        self._rw_gate = None
        self._bounce_buffer = None
        if exclusive or preempt or bounce_gb > 0:
            self._submission_lock = threading.RLock()
        if exclusive:
            options = {name: _file_option(extra, name, 'SGLANG_HICACHE_FILE_' + name.upper(), default)
                       for name, default in (
                           ('exclusive_read_quantum_s', 3.0),
                           ('exclusive_write_quantum_s', 1.0),
                           ('exclusive_write_trigger_frac', .50),
                           ('write_max_pending_age_s', 5.0))}
            self._rw_gate = SharedExclusiveRWGate(self.file_path, tp_rank, **options)
        elif preempt:
            self._rw_gate = PreemptiveRWGate(self.file_path, tp_rank,
                                             high_water=high_water, low_water=low_water)
        if bounce_gb > 0:
            self._bounce_buffer = AsyncWriteBounceBuffer(
                max(1, int(bounce_gb * 1e9)), tp_rank, gate=self._rw_gate,
                write_fsync=self._write_fsync, direct_io=self._direct_io,
                chunk_bytes=self._preempt_chunk_bytes,
                on_io_complete=self._record_direct_io,
                # A warm host LRU stays full; copied pages are freed before SSD I/O.
                # Bounce occupancy/waiters provide the backpressure signal.
                host_low_free=lambda: False)
        if exclusive or preempt or self._direct_io or bounce_gb > 0:
            logger.info('HiCacheFile tp%d exclusive_rw=%s direct_io=%s preempt_rw=%s '
                        'preempt_chunk_bytes=%d preempt_high_water=%g preempt_low_water=%g '
                        'write_bounce_buffer_gb=%g write_fsync=%s', tp_rank, exclusive,
                        self._direct_io, preempt, self._preempt_chunk_bytes, high_water,
                        low_water, bounce_gb, self._write_fsync)

    @contextmanager
    def _work_guard(self):
        local = getattr(self, '_operation_local', None)
        if local is None or getattr(local, 'active', False):
            yield
            return
        with self._io_cond:
            while self._clearing and not self._closing:
                self._io_cond.wait()
            if self._closing:
                raise RuntimeError('HiCacheFile is closing')
            self._active_work += 1
            local.active = True
        try:
            yield
        finally:
            with self._io_cond:
                local.active = False
                self._active_work -= 1
                self._io_cond.notify_all()

    @contextmanager
    def _track_read(self):
        with self._io_cond:
            self._active_reads += 1
        try:
            yield
        finally:
            with self._io_cond:
                self._active_reads -= 1
                if self._active_reads == 0:
                    self._io_cond.notify_all()

    def _host_free_above_low_water(self, host_pool=None) -> bool:
        pool = host_pool if host_pool is not None else getattr(self, "mem_pool_host", None)
        if pool is None or self._write_yield_min_free_frac <= 0.0:
            return True
        try:
            total = int(getattr(pool, "size", 0) or 0)
            avail_fn = getattr(pool, "available_size", None)
            if total <= 0 or avail_fn is None:
                return True
            avail = int(avail_fn())
            return avail / total >= self._write_yield_min_free_frac
        except Exception:
            return True

    def _yield_write_if_reading(self, host_pool=None, stop_event=None) -> None:
        if isinstance(getattr(self, '_rw_gate', None), PreemptiveRWGate):
            return
        if getattr(_yield_local, 'yielded', False):
            return
        if hasattr(_yield_local, 'yielded'):
            _yield_local.yielded = True
        if not self._read_priority or self._write_yield_max_s <= 0.0:
            return
        deadline = None
        with self._io_cond:
            while self._active_reads > 0:
                if stop_event is not None and stop_event.is_set():
                    return
                deadline, remaining = write_yield_remaining(
                    self._active_reads, self._read_priority, deadline,
                    free_check=lambda: self._host_free_above_low_water(host_pool),
                    max_s=self._write_yield_max_s)
                if remaining <= 0.0:
                    return
                self._io_cond.wait(timeout=min(0.02, remaining))

    def _record_direct_io(self, direction, direct, *, zero_copy=False):
        name = f'_direct_{direction}_{"ops" if direct else "fallbacks"}'
        with self._direct_stats_lock:
            setattr(self, name, getattr(self, name) + 1)
            if direction == 'read' and direct:
                copy_name = '_direct_read_zero_copy_ops' if zero_copy else '_direct_read_copy_ops'
                setattr(self, copy_name, getattr(self, copy_name) + 1)

    def _write_disk_bytes(self, tmp_path, raw, **options):
        direct = _write_bytes_to_file(tmp_path, raw, direct_io=self._direct_io, **options)
        if self._direct_io:
            self._record_direct_io('write', direct)

    def io_stats(self):
        """Snapshot disk outcomes, shared admission, and bounce ownership counters."""
        if hasattr(self, '_final_io_stats'):
            return self._final_io_stats
        with self._direct_stats_lock:
            stats = {name: getattr(self, '_' + name) for name in (
                'direct_read_ops', 'direct_read_fallbacks',
                'direct_read_zero_copy_ops', 'direct_read_copy_ops',
                'direct_write_ops', 'direct_write_fallbacks',
                'pool_fast_copy_reads', 'pool_fallback_reads')}
        gate = getattr(self, '_rw_gate', None)
        stats['gate'] = gate.stats() if gate is not None else {}
        bounce = getattr(self, '_bounce_buffer', None)
        stats['bounce'] = {}
        if bounce is not None:
            with bounce._lock:
                stats['bounce'] = {name: getattr(bounce, name) for name in (
                    'used_bytes', 'cap_bytes', 'peak_bytes', 'full_events',
                    'copied_pages', 'ram_read_hits')}
                stats['bounce']['bounce_waiters'] = bounce._bounce_waiters
        return stats

    def close(self) -> None:
        with self._io_cond:
            if self._closing:
                while not self._closed:
                    self._io_cond.wait()
                return
            self._closing = True
            self._io_cond.notify_all()
            while self._active_work or self._clearing:
                self._io_cond.wait()
        try:
            for name in ('_io_executor', '_write_executor'):
                executor = getattr(self, name, None)
                if executor is not None:
                    executor.shutdown(wait=True)
                    setattr(self, name, None)
            bounce = getattr(self, '_bounce_buffer', None)
            if bounce is not None:
                bounce.close()
        finally:
            try:
                gate = getattr(self, '_rw_gate', None)
                try:
                    self._final_io_stats = self.io_stats()
                    logger.info('HiCacheFile I/O stats: %s', self._final_io_stats)
                finally:
                    if gate is not None:
                        gate.close()
            finally:
                with self._io_cond:
                    self._closed = True
                    self._io_cond.notify_all()

    def _scan_existing_files_to_exact_index(self) -> None:
        try:
            names = os.listdir(self.file_path)
        except FileNotFoundError:
            return
        found = []
        for fn in names:
            if not fn.endswith(".bin"):
                continue
            stem = fn[:-4]
            if stem.endswith(self.config_suffix):
                found.append(stem)
        with self._exact_index_lock:
            self._exact_index.update(found)

    def _flat_page_spec(self, host_pool) -> tuple[torch.Size, torch.dtype]:
        pool_id = id(host_pool)
        spec = self._flat_page_specs.get(pool_id)
        if spec is None:
            sample = host_pool.get_dummy_flat_data_page()
            spec = (sample.shape, sample.dtype)
            del sample
            self._flat_page_specs[pool_id] = spec
        return spec

    def _get_thread_scratch(
        self, spec: tuple[torch.Size, torch.dtype]
    ) -> torch.Tensor:
        cache = getattr(self._scratch_local, "buffers", None)
        if cache is None:
            cache = {}
            self._scratch_local.buffers = cache
        buf = cache.get(spec)
        if buf is None:
            shape, dtype = spec
            # Older torch dtypes do not expose itemsize. Query a tiny tensor,
            # rather than silently using the ordinary (unaligned) allocator.
            probe = torch.empty((1,), dtype=dtype, device='cpu', pin_memory=False)
            if hasattr(probe, 'data_ptr'):
                nbytes = math.prod(shape) * probe.element_size()
                storage = torch.empty(nbytes + _DIRECT_ALIGNMENT, dtype=torch.uint8,
                                      device='cpu', pin_memory=False)
                offset = -storage.data_ptr() % _DIRECT_ALIGNMENT
                # dtype views and slices retain the original untyped storage.
                buf = storage[offset:offset + nbytes].view(dtype).reshape(shape)
            else:
                # Non-tensor emulators retain their existing allocator.
                buf = torch.empty(shape, dtype=dtype, device='cpu', pin_memory=False)
            cache[spec] = buf
        return buf

    def _read_file_into_tensor(
        self, suffixed: str, tensor_path: str, target_location: torch.Tensor
    ) -> bool:
        expected = target_location.numel() * target_location.element_size()
        bounce = getattr(self, '_bounce_buffer', None)
        if bounce is not None:
            raw = bounce.get_inflight(suffixed)
            if raw is not None:
                if len(raw) != expected:
                    raise IOError(f'Invalid RAM page size for {suffixed}: {len(raw)}/{expected}')
                ptr = _cpu_tensor_ptr(target_location, expected)
                if ptr:
                    _memmove(ptr, raw, expected)
                elif expected:
                    source = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                    _copy_tensor(target_location, source.view(target_location.dtype).reshape(target_location.shape))
                return _RAM_READ
        try:
            return self._read_disk_into_tensor(suffixed, tensor_path, target_location, expected)
        except FileNotFoundError:
            return False

    def _read_disk_into_tensor(self, suffixed, tensor_path, target_location, expected):
        gate = getattr(self, '_rw_gate', None)
        if getattr(self, '_direct_io', False) and _read_direct_into_tensor(
                tensor_path, target_location, expected, torch, gate=gate):
            self._record_direct_io('read', True, zero_copy=(target_location.data_ptr() % _DIRECT_ALIGNMENT == 0))
            return True
        # Open before admission: cache misses must never queue on a read gate.
        with open(tensor_path, "rb", buffering=0) as f:
            if os.fstat(f.fileno()).st_size != expected:
                raise IOError(f'Invalid disk page size for {suffixed}: expected {expected}')
            destination = target_location
            if not getattr(target_location, 'is_contiguous', lambda: True)():
                destination = self._get_thread_scratch((target_location.shape, target_location.dtype))
            with memoryview(destination.view(torch.uint8).numpy()).cast('B') as mv:
                with gate.read_phase() if gate is not None else nullcontext():
                    total = 0
                    while total < expected:
                        n = f.readinto(mv[total:])
                        if not n:
                            raise IOError(
                                f"Short read for {suffixed}: got {total}/{expected}"
                            )
                        total += n
            if destination is not target_location:
                _copy_tensor(target_location, destination)
        if getattr(self, '_direct_io', False):
            self._record_direct_io('read', False)
        return True

    def _finalize_read(
        self, key: str, suffixed: str, tensor_path: str, ok: bool
    ) -> bool:
        if ok:
            self._evictor.touch(suffixed, tensor_path)
            if self.metadata_cache is not None:
                self.metadata_cache.add(suffixed)
            if self._exact_index is not None:
                with self._exact_index_lock:
                    self._exact_index.add(suffixed)
            return True
        if self.metadata_cache is not None:
            self.metadata_cache.remove(suffixed)
        if self._exact_index is not None:
            with self._exact_index_lock:
                self._exact_index.discard(suffixed)
        logger.warning(f"Failed to fetch {key} from HiCacheFile storage.")
        return False

    @_guard_io
    def get(
        self,
        key: str,
        target_location: torch.Tensor,
        target_sizes: Optional[Any] = None,
    ) -> torch.Tensor | None:
        suffixed = self._get_suffixed_key(key)
        tensor_path = os.path.join(self.file_path, f"{suffixed}.bin")
        with self._track_read():
            ok = self._read_file_into_tensor(suffixed, tensor_path, target_location)
        if ok is _RAM_READ or self._finalize_read(key, suffixed, tensor_path, ok):
            return target_location
        return None

    @_guard_io
    def batch_get(
        self,
        keys: List[str],
        target_locations: List[torch.Tensor],
        target_sizes: Optional[Any] = None,
    ) -> List[torch.Tensor | None]:
        targets = target_locations or [None] * len(keys)
        if len(keys) <= 1 or self._io_executor is None:
            return [
                self.get(key, target_location)
                for key, target_location in zip(keys, targets)
            ]
        with self._track_read():
            jobs = []
            for key, target_location in zip(keys, targets):
                suffixed = self._get_suffixed_key(key)
                tensor_path = os.path.join(self.file_path, f"{suffixed}.bin")
                future = self._io_executor.submit(
                    self._read_file_into_tensor, suffixed, tensor_path, target_location
                )
                jobs.append((key, suffixed, tensor_path, target_location, future))
            results: List[torch.Tensor | None] = []
            for key, suffixed, tensor_path, target_location, future in jobs:
                ok = future.result()
                if ok is _RAM_READ or self._finalize_read(key, suffixed, tensor_path, ok):
                    results.append(target_location)
                else:
                    results.append(None)
            return results

    def _read_page_into_pool(
        self,
        storage_key: str,
        host_pool,
        page_offset: int,
        spec: tuple[torch.Size, torch.dtype],
    ) -> tuple[bool, str, str]:
        suffixed = self._get_suffixed_key(storage_key)
        tensor_path = os.path.join(self.file_path, f"{suffixed}.bin")
        views = _pool_page_views(host_pool, page_offset, spec)
        if (views is not None and len(views) == 1
                and views[0].data_ptr() % _DIRECT_ALIGNMENT == 0):
            # _read_file_into_tensor handles both aligned pread and RAM memmove.
            ok = self._read_file_into_tensor(suffixed, tensor_path, views[0])
        else:
            scratch = self._get_thread_scratch(spec)
            ok = self._read_file_into_tensor(suffixed, tensor_path, scratch)
            if ok:
                if views is not None:
                    source = scratch.data_ptr()
                    for view in views:
                        size = view.numel() * view.element_size()
                        _memmove(view.data_ptr(), source, size)
                        source += size
                else:
                    host_pool.set_from_flat_data_page(page_offset, scratch)
        if ok:
            # Count successful RAM/disk reads, including direct-to-pool reads.
            name = '_pool_fast_copy_reads' if views is not None else '_pool_fallback_reads'
            with self._direct_stats_lock:
                setattr(self, name, getattr(self, name) + 1)
        return ok, suffixed, tensor_path

    def _serialize_page_from_pool(self, host_pool, page_offset):
        """Gather known pool pages without parallel PyTorch copies.

        Multi-slice results borrow thread-local scratch: callers must finish
        consuming it on this thread before serializing another page.
        """
        # Unknown/custom pools retain their getter contract, including mocks
        # without a dummy-page allocator.
        if not callable(getattr(host_pool, 'get_dummy_flat_data_page', None)):
            return host_pool.get_data_page(page_offset)
        spec = self._flat_page_spec(host_pool)
        views = _pool_page_views(host_pool, page_offset, spec)
        if views is None:
            return host_pool.get_data_page(page_offset)
        if len(views) == 1:
            return views[0].reshape(spec[0])
        scratch = self._get_thread_scratch(spec)
        destination = scratch.data_ptr()
        for view in views:
            size = view.numel() * view.element_size()
            _memmove(destination, view.data_ptr(), size)
            destination += size
        return scratch

    @_guard_io
    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        if not keys:
            return []
        host_pool = self.mem_pool_host
        page_size = getattr(host_pool, "page_size", 1) or 1
        spec = self._flat_page_spec(host_pool)
        offsets = [int(host_indices[i * page_size].item()) for i in range(len(keys))]

        with self._track_read():
            if len(keys) == 1 or self._io_executor is None:
                results: List[bool] = []
                for key, page_offset in zip(keys, offsets):
                    ok, suffixed, tensor_path = self._read_page_into_pool(
                        key, host_pool, page_offset, spec
                    )
                    results.append(ok is _RAM_READ or self._finalize_read(key, suffixed, tensor_path, ok))
                return results

            futures = [
                (
                    key,
                    self._io_executor.submit(
                        self._read_page_into_pool, key, host_pool, page_offset, spec
                    ),
                )
                for key, page_offset in zip(keys, offsets)
            ]
            results = []
            for key, future in futures:
                ok, suffixed, tensor_path = future.result()
                results.append(ok is _RAM_READ or self._finalize_read(key, suffixed, tensor_path, ok))
            return results

    @_guard_io
    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        results: dict[str, List[bool]] = {}
        for transfer in transfers:
            host_pool = self.registered_pools[transfer.name]
            keys = transfer.keys or []
            page_size = getattr(host_pool, "page_size", 1) or 1
            expected = len(keys) * page_size
            host_indices = transfer.host_indices

            if host_indices is None or host_indices.numel() != expected:
                logger.error(
                    "_read_page indices length mismatch for %s: expected %s, got %s",
                    transfer.name,
                    expected,
                    host_indices.numel() if host_indices is not None else 0,
                )
                results[transfer.name] = [False] * len(keys)
                continue

            if not keys:
                results[transfer.name] = []
                continue

            spec = self._flat_page_spec(host_pool)
            storage_keys = [self._log_key(transfer.name, key) for key in keys]
            offsets = [
                int(host_indices[i * page_size].item()) for i in range(len(keys))
            ]

            with self._track_read():
                if len(keys) == 1 or self._io_executor is None:
                    pool_results: List[bool] = []
                    for storage_key, page_offset in zip(storage_keys, offsets):
                        ok, suffixed, tensor_path = self._read_page_into_pool(
                            storage_key, host_pool, page_offset, spec
                        )
                        pool_results.append(
                            ok is _RAM_READ or self._finalize_read(storage_key, suffixed, tensor_path, ok)
                        )
                    results[transfer.name] = pool_results
                else:
                    futures = [
                        (
                            storage_key,
                            self._io_executor.submit(
                                self._read_page_into_pool,
                                storage_key,
                                host_pool,
                                page_offset,
                                spec,
                            ),
                        )
                        for storage_key, page_offset in zip(storage_keys, offsets)
                    ]
                    pool_results = []
                    for storage_key, future in futures:
                        ok, suffixed, tensor_path = future.result()
                        pool_results.append(
                            ok is _RAM_READ or self._finalize_read(storage_key, suffixed, tensor_path, ok)
                        )
                    results[transfer.name] = pool_results
        return results

    def _write_page_to_tmp(
        self,
        key: str,
        host_pool,
        page_offset: int,
    ) -> tuple[bool, Optional[str]]:
        tmp_path = None
        try:
            data_page = self._serialize_page_from_pool(host_pool, page_offset)
            tmp_path = os.path.join(self.file_path, f".{uuid.uuid4().hex}.tmp")
            raw = data_page.contiguous().view(dtype=torch.uint8).numpy()
            if getattr(self, '_write_fsync', False) or getattr(self, '_direct_io', False):
                self._write_disk_bytes(tmp_path, raw.tobytes(), fsync=self._write_fsync)
            else:
                raw.tofile(tmp_path)
            return True, tmp_path
        except Exception as e:
            logger.error(f"Failed to save tensor {key}: {e}")
            if tmp_path is not None:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            return False, None

    @_guard_write
    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        if not keys:
            return []
        host_pool = self.mem_pool_host
        self._yield_write_if_reading(host_pool)
        page_size = getattr(host_pool, "page_size", 1) or 1
        if getattr(self, '_bounce_buffer', None) is not None or getattr(self, '_rw_gate', None) is not None:
            # Copy on the caller thread before returning ownership of host_indices.
            # Each set consumes scratch into owned bytes before the next gather.
            return [self.set(key, self._serialize_page_from_pool(host_pool, int(host_indices[i * page_size].item())))
                    for i, key in enumerate(keys)]
        if len(keys) == 1 or self._write_executor is None:
            results: List[bool] = []
            for i, key in enumerate(keys):
                data_page = self._serialize_page_from_pool(host_pool,
                    int(host_indices[i * page_size].item())
                )
                results.append(self.set(key, data_page))
            return results

        shape, dtype = self._flat_page_spec(host_pool)
        n_elem = 1
        for dim in shape:
            n_elem *= int(dim)
        value_bytes = n_elem * torch.empty((), dtype=dtype).element_size()

        results = [False] * len(keys)
        jobs = []
        seen_in_batch: dict[str, int] = {}
        dup_of_job: dict[str, list[int]] = {}

        # Phase 1 (caller thread, FIFO): check exists & reserve disk space via evictor.
        for i, key in enumerate(keys):
            suffixed = self._get_suffixed_key(key)
            tensor_path = os.path.join(self.file_path, f"{suffixed}.bin")
            if key in seen_in_batch:
                prev = seen_in_batch[key]
                if prev == -1:
                    results[i] = True
                else:
                    dup_of_job.setdefault(key, []).append(i)
                continue
            if self.exists(key):
                self._evictor.touch(suffixed, tensor_path)
                results[i] = True
                seen_in_batch[key] = -1
                continue
            if not self._evictor.reserve(suffixed, value_bytes, key=key):
                results[i] = False
                continue
            page_offset = int(host_indices[i * page_size].item())
            # Gather in the worker, then finish writing before its scratch is reused.
            future = self._write_executor.submit(
                self._write_page_to_tmp, key, host_pool, page_offset
            )
            seen_in_batch[key] = i
            jobs.append((i, key, suffixed, tensor_path, future))

        # Phase 2 & 3 (caller thread, exact FIFO order): wait for parallel tmp writes and commit.
        for orig_idx, key, suffixed, tensor_path, future in jobs:
            ok, tmp_path = future.result()
            committed = False
            if ok and tmp_path is not None:
                try:
                    os.replace(tmp_path, tensor_path)
                    if self.metadata_cache is not None:
                        self.metadata_cache.add(suffixed)
                    if self._exact_index is not None:
                        with self._exact_index_lock:
                            self._exact_index.add(suffixed)
                    self._evictor.commit(suffixed)
                    committed = True
                except Exception as e:
                    logger.error(f"Failed to commit tensor {key}: {e}")
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
            if not committed:
                self._evictor.abort(suffixed)
                if self.metadata_cache is not None:
                    self.metadata_cache.remove(suffixed)
                if self._exact_index is not None:
                    with self._exact_index_lock:
                        self._exact_index.discard(suffixed)
            results[orig_idx] = committed
            for dup_idx in dup_of_job.get(key, ()):
                results[dup_idx] = committed
        return results

    def _write_page(self, pool_name, key, host_pool, page_offset):
        return self.set(self._log_key(pool_name, key),
                        self._serialize_page_from_pool(host_pool, page_offset))

    @_guard_write
    def batch_set_v2(self, transfers, extra_info=None):
        # Keep the entire batch alive across clear/close and share one yield
        # budget, just like v1. Each set owns its bytes before scratch reuse.
        self._yield_write_if_reading()
        return orig_batch_set_v2(self, transfers, extra_info)

    @_guard_write
    def _file_set(
        self,
        key: str,
        value: Optional[Any] = None,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        suffixed = self._get_suffixed_key(key)
        tensor_path = os.path.join(self.file_path, f"{suffixed}.bin")

        if self.exists(key):
            logger.debug(f"Key {key} already exists. Skipped.")
            self._evictor.touch(suffixed, tensor_path)
            return True

        self._yield_write_if_reading()
        tmp_path = None
        reserved = False
        try:
            value_bytes = value.numel() * value.element_size()
            if not self._evictor.reserve(suffixed, value_bytes, key=key):
                return False
            reserved = True

            tmp_path = os.path.join(self.file_path, f".{uuid.uuid4().hex}.tmp")
            bounce = getattr(self, '_bounce_buffer', None)
            gate = getattr(self, '_rw_gate', None)
            if bounce is not None or gate is not None:
                raw = value.contiguous().view(dtype=torch.uint8).numpy().tobytes()

                def on_commit():
                    if self.metadata_cache is not None:
                        self.metadata_cache.add(suffixed)
                    if self._exact_index is not None:
                        with self._exact_index_lock:
                            self._exact_index.add(suffixed)
                    self._evictor.commit(suffixed)

                def on_abort():
                    self._evictor.abort(suffixed)
                    if self.metadata_cache is not None:
                        self.metadata_cache.remove(suffixed)
                    if self._exact_index is not None:
                        with self._exact_index_lock:
                            self._exact_index.discard(suffixed)

                if bounce is not None and bounce.submit(suffixed, tensor_path, raw, on_commit, on_abort):
                    return True
                with gate.write_phase() if gate is not None else nullcontext():
                    self._write_disk_bytes(tmp_path, raw, fsync=self._write_fsync,
                                           **_preempt_write_options(gate, self._preempt_chunk_bytes))
                    os.replace(tmp_path, tensor_path)
                    on_commit()
                return True
            raw = value.contiguous().view(dtype=torch.uint8).numpy()
            if getattr(self, '_write_fsync', False) or getattr(self, '_direct_io', False):
                self._write_disk_bytes(tmp_path, raw.tobytes(), fsync=self._write_fsync)
            else:
                raw.tofile(tmp_path)
            os.replace(tmp_path, tensor_path)
            if self.metadata_cache is not None:
                self.metadata_cache.add(suffixed)
            if self._exact_index is not None:
                with self._exact_index_lock:
                    self._exact_index.add(suffixed)
            self._evictor.commit(suffixed)
            return True
        except Exception as e:
            logger.error(f"Failed to save tensor {key}: {e}")
            if reserved:
                self._evictor.abort(suffixed)
            if tmp_path is not None:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            if self.metadata_cache is not None:
                self.metadata_cache.remove(suffixed)
            if self._exact_index is not None:
                with self._exact_index_lock:
                    self._exact_index.discard(suffixed)
            return False

    def exists(self, key: str) -> bool:
        suffixed = self._get_suffixed_key(key)
        bounce = getattr(self, '_bounce_buffer', None)
        if bounce is not None and bounce.has_inflight(suffixed):
            return True
        if self._exact_index is not None:
            with self._exact_index_lock:
                return suffixed in self._exact_index
        return orig_exists(self, key)

    def _collect_existing_component_keys(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
    ) -> Set[str]:
        bounce = getattr(self, '_bounce_buffer', None)
        if self._exact_index is not None or bounce is not None:
            target_files = {f"{self._get_component_key(key)}.bin" for key in keys}
            for transfer in pool_transfers or []:
                for key in keys:
                    target_files.add(
                        f"{self._get_component_key(key, transfer.name)}.bin"
                    )
            inflight = bounce.inflight_keys() if bounce is not None else set()
            existing = orig_collect(self, keys, pool_transfers) if self._exact_index is None else set()
            with self._exact_index_lock:
                if self._exact_index is not None:
                    existing.update(fn for fn in target_files if fn[:-4] in self._exact_index)
            existing.update(fn for fn in target_files if fn[:-4] in inflight)
            return existing
        return orig_collect(self, keys, pool_transfers)

    def clear(self) -> bool:
        with self._io_cond:
            while self._clearing and not self._closing:
                self._io_cond.wait()
            if self._closing:
                raise RuntimeError('HiCacheFile is closing')
            self._clearing = True
            while self._active_work:
                self._io_cond.wait()
        try:
            return _clear_storage(self)
        finally:
            with self._io_cond:
                self._clearing = False
                self._io_cond.notify_all()

    def _clear_storage(self) -> bool:
        bounce = getattr(self, '_bounce_buffer', None)
        gate = getattr(self, '_rw_gate', None)
        if bounce is not None:
            bounce.clear()
        if gate is not None:
            # Never unlink flock/mmap files: live ranks must keep the same inode.
            with gate.write_phase():
                try:
                    for filename in os.listdir(self.file_path):
                        if filename in ('.hohlraum_rw_gate.lock', '.hohlraum_rw_gate.shm',
                                        '.hohlraum_preempt_rw_gate.lock', '.hohlraum_preempt_rw_gate.shm'):
                            continue
                        path = os.path.join(self.file_path, filename)
                        if os.path.isfile(path):
                            os.remove(path)
                    self._evictor.clear()
                    if self.metadata_cache is not None:
                        self.metadata_cache.clear()
                    ok = True
                except OSError:
                    logger.exception('Failed to clear HiCacheFile storage')
                    ok = False
        else:
            ok = orig_clear(self)
        if ok and self._exact_index is not None:
            with self._exact_index_lock:
                self._exact_index.clear()
        return ok

    HiCacheFile.__init__ = __init__
    HiCacheFile.close = close
    HiCacheFile.io_stats = io_stats
    HiCacheFile._record_direct_io = _record_direct_io
    HiCacheFile._write_disk_bytes = _write_disk_bytes
    HiCacheFile._work_guard = _work_guard
    HiCacheFile._track_read = _track_read
    HiCacheFile._host_free_above_low_water = _host_free_above_low_water
    HiCacheFile._yield_write_if_reading = _yield_write_if_reading
    HiCacheFile._scan_existing_files_to_exact_index = _scan_existing_files_to_exact_index
    HiCacheFile._flat_page_spec = _flat_page_spec
    HiCacheFile._get_thread_scratch = _get_thread_scratch
    HiCacheFile._read_file_into_tensor = _read_file_into_tensor
    HiCacheFile._read_disk_into_tensor = _read_disk_into_tensor
    HiCacheFile._finalize_read = _finalize_read
    HiCacheFile.get = get
    HiCacheFile.batch_get = batch_get
    HiCacheFile._read_page_into_pool = _read_page_into_pool
    HiCacheFile.batch_get_v1 = batch_get_v1
    HiCacheFile.batch_get_v2 = batch_get_v2
    HiCacheFile._write_page_to_tmp = _write_page_to_tmp
    HiCacheFile._serialize_page_from_pool = _serialize_page_from_pool
    HiCacheFile._write_page = _write_page
    HiCacheFile.batch_set_v1 = batch_set_v1
    if orig_batch_set_v2 is not None:
        HiCacheFile.batch_set_v2 = batch_set_v2
    HiCacheFile.set = _file_set
    HiCacheFile.exists = exists
    HiCacheFile._collect_existing_component_keys = _collect_existing_component_keys
    HiCacheFile.clear = clear
    HiCacheFile._hohlraum_parallel_io_installed = True


def _install_cache_controller_hooks() -> None:
    import torch
    from sglang.srt.managers.cache_controller import (
        STORAGE_BATCH_SIZE,
        HiCacheController,
    )
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorageExtraInfo
    from sglang.srt.mem_cache.utils import get_storage_hash_str

    if getattr(HiCacheController, "_hohlraum_parallel_io_installed", False):
        return

    orig_start = HiCacheController._start_storage_threads

    @wraps(orig_start)
    def _start_storage_threads(self):
        if self.storage_backend_type == "file":
            self.page_get_func = self._page_get_zero_copy
            self.page_set_func = self._page_set_zero_copy
        return orig_start(self)

    def _storage_hit_query(self, operation) -> tuple[list[str], int]:
        last_hash = operation.last_hash
        tokens_to_fetch = operation.token_ids
        prefix_keys = operation.prefix_keys

        storage_query_count = 0
        hash_value = []
        page_hashes = operation.all_hash_values
        if page_hashes is None:
            page_hashes = get_storage_hash_str(
                tokens_to_fetch, last_hash, page_size=self.page_size
            )
            operation.all_hash_values = page_hashes

        for start in range(0, len(page_hashes), STORAGE_BATCH_SIZE):
            batch_hashes = page_hashes[start : start + STORAGE_BATCH_SIZE]
            extra_info = HiCacheStorageExtraInfo(prefix_keys=prefix_keys)
            hit_page_num = self.storage_backend.batch_exists(batch_hashes, extra_info)
            hash_value.extend(batch_hashes[:hit_page_num])
            storage_query_count += hit_page_num * self.page_size
            if hit_page_num < len(batch_hashes):
                break
            if prefix_keys is not None:
                prefix_keys = prefix_keys + batch_hashes

        return hash_value, storage_query_count

    def backup_thread_func(self):
        pending_next = None
        while not self.storage_stop_event.is_set():
            try:
                if pending_next is not None:
                    operation = pending_next
                    pending_next = None
                else:
                    operation = self.backup_queue.get(block=True, timeout=1)
                if operation is None:
                    continue

                if not self.backup_skip:
                    with _yield_guard():
                        yield_fn = getattr(
                            self.storage_backend, "_yield_write_if_reading", None
                        )
                        # File batches perform their own single guarded wait.
                        if yield_fn is not None and not hasattr(
                            self.storage_backend, '_write_page_to_tmp'
                        ):
                            yield_fn(
                                host_pool=getattr(self, "storage_host_pool", None)
                                or getattr(self, "mem_pool_host", None),
                                stop_event=self.storage_stop_event,
                            )
                        if (
                            self.page_set_func == self._page_set_zero_copy
                            and getattr(self.storage_backend, "_write_executor", None) is not None
                            and operation.hash_value
                            and len(operation.hash_value) < STORAGE_BATCH_SIZE
                        ):
                            ops, pending_next = coalesce_backup_operations(
                                operation, self.backup_queue.get_nowait, STORAGE_BATCH_SIZE)
                            if len(ops) == 1:
                                self._page_backup(operation)
                                self.ack_backup_queue.put(operation)
                            else:
                                all_hashes = [h for op in ops for h in op.hash_value]
                                all_indices = torch.cat([op.host_indices for op in ops])
                                results = self.storage_backend.batch_set_v1(
                                    all_hashes, all_indices, HiCacheStorageExtraInfo()
                                )
                                pos = 0
                                for op in ops:
                                    n = len(op.hash_value)
                                    op_res = results[pos : pos + n]
                                    pos += n
                                    if all(op_res):
                                        op.completed_tokens += self.page_size * n
                                    else:
                                        logger.warning(
                                            f"Write page to storage: {n} pages failed."
                                        )
                                    self.ack_backup_queue.put(op)
                        else:
                            self._page_backup(operation)
                            self.ack_backup_queue.put(operation)
                else:
                    self.ack_backup_queue.put(operation)

            except Empty:
                continue

    HiCacheController._start_storage_threads = _start_storage_threads
    HiCacheController._storage_hit_query = _storage_hit_query
    HiCacheController.backup_thread_func = backup_thread_func
    HiCacheController._hohlraum_parallel_io_installed = True


def install() -> None:
    """Install parallel HiCacheFile I/O hooks once on native (non-HiSim) workers."""
    global _INSTALLED
    if _INSTALLED or os.environ.get("SGLANG_SIMULATOR_CONFIG_PATH"):
        return
    _install_hicache_file_hooks()
    _install_cache_controller_hooks()
    _INSTALLED = True
