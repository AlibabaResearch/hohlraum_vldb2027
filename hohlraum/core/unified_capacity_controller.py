"""Balance one capacity step of Read eviction ghosts against Staging TTD/slack.

Both marginals measure GPU prefill-equivalent tokens per second. Little's Law
maps one capacity step to a dwell-time shift; budget utilization, admission reuse
probability, and measured SSD cost weight the writes that shift would save.
The concave bounds G_expand <= G_shrink keep the two decisions exclusive.
"""
from collections import Counter, OrderedDict, defaultdict, deque
import json
import math
import os
from pathlib import Path

from .read_pressure import ReadPressure


class UnifiedCapacityController:
    def __init__(self, host):
        self.host = host
        c = host.cfg.get('capacity_control', {})
        unknown = c.keys() - {'mode', 'period_s', 'window_s', 'step_fraction', 'min_read_fraction',
                              'max_staging_gb'}
        if unknown:
            raise ValueError('unknown unified capacity parameters: ' + ', '.join(sorted(unknown)))
        self.mode = c.get('mode', 'throughput')
        self.period = float(c.get('period_s', 300.0))
        self.window_s = float(c.get('window_s', 5.0 * self.period))
        self.step_fraction = float(c.get('step_fraction', 0.05))
        self.min_read_fraction = float(c.get('min_read_fraction', 0.25))
        max_staging_gb = c.get('max_staging_gb', 100.0)
        self.max_staging_gb = None if max_staging_gb is None else float(max_staging_gb)
        if (self.mode != 'throughput' or not math.isfinite(self.period) or self.period <= 0
                or not math.isfinite(self.window_s) or self.window_s < self.period
                or not 0 < self.step_fraction < 1 or not 0 < self.min_read_fraction < 1
                or (self.max_staging_gb is not None
                    and (not math.isfinite(self.max_staging_gb) or self.max_staging_gb <= 0))):
            raise ValueError('invalid unified capacity controller parameters')
        self.page = page = host.cache.page_size
        self.step_tokens = max(page, int(host.total_tokens * self.step_fraction) // page * page)
        self.ghost_max_pages = max(1, self.step_tokens // page)
        self.noise_floor_tok_s = page / self.period
        self.min_net_tok_s = max(self.noise_floor_tok_s, 0.20 * self.step_tokens / self.period)
        self.hysteresis_ratio = 1.20
        cap_by_read = host.total_tokens - math.ceil(host.total_tokens * self.min_read_fraction / page) * page
        if self.max_staging_gb is not None:
            # Match staging_storage.create_host: decimal node GB -> rank bytes
            # -> tokens, rounded down to pages. HiSim uses aggregate KV bytes
            # and one cache rank, even when simulating a multi-GPU node.
            tp_size = (1 if os.environ.get('SGLANG_SIMULATOR_CONFIG_PATH') else
                       max(1, int(getattr(host.cache, 'tp_world_size', 1) or 1)))
            per_rank_max_bytes = self.max_staging_gb * 1e9 / tp_size
            cap_by_gb = int(per_rank_max_bytes / max(1, host.kv_bytes_per_token)) // page * page
            self.maximum = min(cap_by_read, cap_by_gb)
        else:
            self.maximum = cap_by_read
        # Oversized initial staging may shrink normally, but cannot expand.
        if self.maximum < page or host.staging_limit > cap_by_read:
            raise ValueError('initial staging exceeds minimum read capacity')
        self.reset()

    def reset(self, hard=False):
        """Rebase measurements at formal activation; physical storage stays owned by host."""
        # Keep the hard keyword for the shared controller interface.
        now = self.host.now()
        self.accepted, self.slack, self.states = deque(), deque(), {}
        self._read_ghost = OrderedDict()
        # Storage callbacks retain this dictionary, including across a hard reset.
        self.unresolved = getattr(self, 'unresolved', {})
        self.unresolved.clear()
        self.events, self.last_decision, self.epoch = Counter(), None, 0
        self._ticks_since_reset = 0
        self._reset_at = self.window_start = now
        self.next_tick = now + self.period
        self.known_capacity = self.host.staging_limit
        self._last_direction = self._pending_reverse_dir = self._pending_reverse_count = 0
        self._in_resize = False
        self.read_pressure = ReadPressure()
        self._seen_budget = self.host.write_budget_bytes
        self._prev_charged_bytes = self.host.budget_charged_bytes
        self._prev_ssd_prefetched_tokens = getattr(self.host, 'ssd_prefetched_tokens', 0)
        self._raw_rates, self._decay = defaultdict(float), 1.0
        self._admit_prob = float(self.host.admission_threshold)
        self.t_prefill_s_per_tok = None
        self._clear_interval()
        self._observe_residents(now)

    def _clear_interval(self):
        self.read_pressure.clear()
        self.capacity_failed_tokens = self.writeback_failed_tokens = 0
        self._interval_ghost_ssd_tokens = 0
        self._interval_prefill_tokens = self._interval_prefill_time_s = 0.0
        self._interval_stage_exits_tokens = 0
        self._interval_ssd_tokens = self._interval_ssd_wait_s = 0.0
        self._interval_write_bytes = 0

    def _new_epoch(self, now, reason='reset'):
        # Accept the reason passed by CapacityConsensus's shared controller API.
        self.epoch += 1
        self.window_start = now
        self.next_tick = now + self.period
        self.known_capacity = self.host.staging_limit
        self._last_direction = self._pending_reverse_dir = self._pending_reverse_count = 0
        self._clear_interval()
        self._observe_residents(now)

    def _smooth(self, name, sample, alpha, norm):
        raw = alpha * sample + (1.0 - alpha) * self._raw_rates[name]
        self._raw_rates[name] = raw
        return raw * norm

    # Staging dwell-to-decision (TTD) and rejection slack.
    def _observe_residents(self, now):
        entries = [e for e in self.host.stage.values() if e.operation is None]
        if entries:
            profiles = self.host.sli.profiles([e.hash_value[0] for e in entries], now)
            for e in entries:
                self.observe(e, profiles[e.hash_value[0]], now)

    def observe(self, entry, profile, now):
        accepted = (profile[0] >= self.host.admission_threshold
                    or self.host.sli.pending.get(entry.hash_value[0], 0) > 0)
        state = self.states.setdefault(entry.id, [False, now, None])
        if accepted:
            state[:] = [True, now, None]
        elif state[0] and state[2] is None:
            state[2] = 0.5 * (state[1] + now)

    def entered(self, entry):
        key, now = entry.hash_value[0], self.host.now()
        self._read_ghost.pop(key, None)  # Still resident in Host DRAM.
        self.observe(entry, self.host.sli.profiles([key], now)[key], now)

    def write_sample(self, entry, *, pages=1):
        if self._in_resize:
            return None
        key, now = entry.hash_value[0], self.host.now()
        profile = self.host.sli.profiles([key], now)[key]
        self.observe(entry, profile, now)
        eligible = profile[0] >= self.host.admission_threshold and not self.host.sli.pending.get(key, 0)
        wait = profile[1] if eligible and math.isfinite(profile[1]) else math.inf
        return (now, wait, self.page * max(1, int(pages)), float(profile[0]))

    def wrote(self, sample):
        if sample is not None:
            self.accepted.append(sample)
            self._interval_stage_exits_tokens += sample[2]

    def discarded(self, entry, budget_exhausted=False, rejected_on_entry=False):
        if rejected_on_entry:
            return  # This page never joined waiting Staging.
        key, now = entry.hash_value[0], self.host.now()
        self.observe(entry, self.host.sli.profiles([key], now)[key], now)
        state = self.states.get(entry.id)
        self._interval_stage_exits_tokens += self.page
        if (not self._in_resize and not budget_exhausted
                and state is not None and state[0] and state[2] is not None):
            self.slack.append((now, max(0.0, now - state[2]), self.page, self._admit_prob))

    def removed(self, entry, promoted=True):
        # Keep the promoted keyword for the shared controller interface.
        self.states.pop(entry.id, None)

    # A fixed one-step space ghost retains the most recent Read eviction victims.
    def observe_read_membership(self, key, in_read):
        if in_read:
            self._read_ghost.pop(key, None)
        else:
            self._read_ghost[key] = None
            self._read_ghost.move_to_end(key)
            while len(self._read_ghost) > self.ghost_max_pages:
                self._read_ghost.popitem(last=False)

    def observe_request_hits(self, hashes, _now):
        h, ghost = self.host, self._read_ghost
        backend = getattr(h, 'ssd_backend', None)
        for key in hashes:
            if (key in h._host_index.native_live_keys or key in h._host_index.host_keys
                    or key in h.stage):
                continue
            if key not in ghost:
                continue
            ghost.pop(key)
            # Use the backend API, including BudgetStorage/ParallelFileIO wrappers.
            if backend is not None and backend.exists(key):
                self._interval_ghost_ssd_tokens += self.page

    def observe_batch_prefill(self, extend_tokens, duration_s, avg_context=0.0):
        # Keep the avg_context keyword used by staging_storage's prefill observer.
        if extend_tokens > 0 and duration_s > 0.0:
            self._interval_prefill_tokens += extend_tokens
            self._interval_prefill_time_s += duration_s
            self.t_prefill_s_per_tok = self._interval_prefill_time_s / self._interval_prefill_tokens

    observe_prefill_work = observe_batch_prefill

    def observe_ssd_read(self, tokens, duration_s=0.0):
        self._interval_ssd_tokens += max(0, tokens)
        self._interval_ssd_wait_s += max(0.0, duration_s)

    def observe_exposed_ssd_wait(self, duration_s):
        self._interval_ssd_wait_s += max(0.0, duration_s)

    def observe_write_bytes(self, count):
        self._interval_write_bytes += max(0, count)

    def observe_ssd_commit(self, keys):
        pass  # Required by staging_storage's shared controller interface.

    def read_progress(self, rid, waiting, now, has_ssd):
        pass  # Required by the shared controller interface; waits use ReadPressure.

    def end_read(self, rid, now):
        pass  # Required by staging_storage's shared controller interface.

    def failed(self, rid, tokens, reason):
        if tokens <= 0 or reason is None:
            return
        self.events[reason] += 1  # Keep raw events for excluded failure reasons.
        if reason in ('host_capacity', 'cache_admission_shortfall', 'dropped'):
            self.capacity_failed_tokens += int(tokens)

    def finish_prefetch(self, rid, _fulfilled_tokens, lost_tokens, reason):
        # Host resolve/finish callbacks already partition unresolved tokens.
        self.failed(rid, lost_tokens, reason)

    def discard_prefetch(self, rid):
        self.unresolved.pop(rid, None)  # Aborts are lifecycle cleanup, not capacity loss.

    def writeback_failed(self, _node_id, tokens):
        if tokens > 0:
            self.writeback_failed_tokens += int(tokens)
            self.events['writeback_host_failure'] += 1

    def _budget_ratio(self, now, write_rate_bps):
        h = self.host
        budget = h.write_budget_bytes
        if budget is None:
            return 0.0
        remaining = max(0.0, budget - h.budget_charged_bytes)  # Already per TP rank.
        if remaining <= 0:
            return 0.0
        end_s = getattr(getattr(h, 'staging_policy', None), '_admission_end', None)
        if end_s is None:
            end_s = float(h.cfg.get('duration_s', 14400.0))  # Absolute host-clock endpoint.
        sustainable_bps = remaining / max(1.0, end_s - now)
        return min(1.0, max(0.0, write_rate_bps / sustainable_bps))

    def _shift_ttd_on_resize(self, delta_tokens, stage_rate):
        if delta_tokens == 0:
            return
        dtau = (max(1.0, min(3600.0, abs(delta_tokens) / stage_rate))
                if stage_rate > 1e-3 else self.window_s)
        if delta_tokens > 0:
            acc = [(t, w - dtau, tok, p) for t, w, tok, p in self.accepted if w > dtau]
            slk = ([(t, s + dtau, tok, p) for t, s, tok, p in self.slack]
                   + [(t, dtau - w, tok, p) for t, w, tok, p in self.accepted if w <= dtau])
        else:
            acc = ([(t, w + dtau, tok, p) for t, w, tok, p in self.accepted]
                   + [(t, dtau - s, tok, p) for t, s, tok, p in self.slack if s <= dtau])
            slk = [(t, s - dtau, tok, p) for t, s, tok, p in self.slack if s > dtau]
        self.accepted = deque(sorted(acc, key=lambda x: x[0]))
        self.slack = deque(sorted(slk, key=lambda x: x[0]))

    def tick(self, now, *, force=False, synchronize=None):
        h = self.host
        remaining = None if h.write_budget_bytes is None else max(0.0, h.write_budget_bytes - h.budget_charged_bytes)
        exhausted = h._budget_exhausted() or (remaining is not None and remaining <= 0)
        if h.staging_limit != self.known_capacity:
            self._new_epoch(now)
        if not force and now < self.next_tick and not (exhausted and h.staging_limit > 0):
            return
        self._ticks_since_reset += 1
        dt = max(1e-3, now - self.window_start)
        alpha = min(1.0, 2.0 * dt / (self.window_s + dt))
        self._decay *= 1.0 - alpha
        norm = 1.0 / max(1e-9, 1.0 - self._decay)
        cutoff = now - self.window_s
        for samples in (self.accepted, self.slack):
            while samples and samples[0][0] < cutoff:
                samples.popleft()
        self._observe_residents(now)

        # Volume-weighted physical rates, with bias-corrected EWMA.
        r_prefill_tok = self._smooth('prefill_tok', self._interval_prefill_tokens / dt, alpha, norm)
        r_prefill_time = self._smooth('prefill_time', self._interval_prefill_time_s / dt, alpha, norm)
        if r_prefill_tok > 0:
            self.t_prefill_s_per_tok = r_prefill_time / r_prefill_tok
        t_prefill = self.t_prefill_s_per_tok if self.t_prefill_s_per_tok is not None else 2e-5
        wall_wait = self._interval_ssd_wait_s + self.read_pressure.stats()['exposed_ssd_wall_wait_sum_s']
        ssd_now = getattr(h, 'ssd_prefetched_tokens', 0)
        interval_ssd = max(self._interval_ssd_tokens, max(0, ssd_now - self._prev_ssd_prefetched_tokens))
        self._prev_ssd_prefetched_tokens = ssd_now
        r_ssd_tok = self._smooth('ssd_tok', interval_ssd / dt, alpha, norm)
        r_ssd_wait = self._smooth('ssd_wait', wall_wait / dt, alpha, norm)
        w_ssd_exposed = r_ssd_wait / r_ssd_tok if r_ssd_tok >= self.noise_floor_tok_s else 0.0
        w_ssd = w_ssd_exposed
        kv_bpt = float(h.kv_bytes_per_token)

        charged_now = h.budget_charged_bytes
        if h.write_budget_bytes != self._seen_budget or charged_now < self._prev_charged_bytes:
            self._seen_budget, self._prev_charged_bytes = h.write_budget_bytes, 0
        interval_charged = max(self._interval_write_bytes, charged_now - self._prev_charged_bytes)
        self._prev_charged_bytes = charged_now
        obs_span = min(self.window_s, max(1e-3, now - self._reset_at))
        admitted_bps = sum(x[2] for x in self.accepted) / obs_span * kv_bpt
        write_bps = self._smooth('write_bps', max(interval_charged / dt, admitted_bps), alpha, norm)
        stage_rate = self._smooth('stage_rate', self._interval_stage_exits_tokens / dt, alpha, norm)
        ghost_ssd_rate = self._smooth('ghost_ssd', self._interval_ghost_ssd_tokens / dt, alpha, norm)
        if self.accepted:
            mean_p = sum(x[3] for x in self.accepted) / len(self.accepted)
            self._admit_prob = alpha * mean_p + (1.0 - alpha) * self._admit_prob
        admit_prob = max(0.0, min(1.0, self._admit_prob))

        # TTD/slack marginals on one prefill-throughput scale.
        alpha_ssd = w_ssd / max(1e-9, t_prefill)
        net_ssd_saving = max(0.0, 1.0 - alpha_ssd)
        failed_tokens = self.capacity_failed_tokens + self.writeback_failed_tokens
        r_fail_tok = self._smooth('fail_tok', failed_tokens / dt, alpha, norm)
        r_ssd_demand = r_ssd_tok + r_fail_tok
        p_fail = min(1.0, r_fail_tok / r_ssd_demand) if r_ssd_demand >= self.noise_floor_tok_s else 0.0
        unit_read_cost = alpha_ssd * (1.0 - p_fail) + p_fail
        loss_evict = ghost_ssd_rate * unit_read_cost
        loss_capacity = r_fail_tok * p_fail
        loss_read = loss_evict + loss_capacity
        delta_tau_s = (max(1.0, min(3600.0, self.step_tokens / stage_rate))
                       if stage_rate > 1e-3 else self.window_s)
        dw_expand = sum(x[2] for x in self.accepted if x[1] <= delta_tau_s) / obs_span
        dw_shrink = sum(x[2] for x in self.slack if x[1] <= delta_tau_s) / obs_span
        rho_expand = self._budget_ratio(now, write_bps)
        rho_shrink = self._budget_ratio(now, write_bps + dw_shrink * kv_bpt)
        gain_expand = dw_expand * rho_expand * admit_prob * net_ssd_saving
        gain_shrink = max(gain_expand, dw_shrink * rho_shrink * admit_prob * net_ssd_saving)
        net_expand, net_shrink = gain_expand - loss_read, loss_read - gain_shrink

        before, target, reason = h.staging_limit, h.staging_limit, 'balanced'
        min_active_tokens = (min(self.step_tokens, self.maximum) if not exhausted and self.maximum >= self.page
                             and getattr(h, 'admission_policy', 'agent') != 'write_none' else 0)
        pending = h.read_allocated() > h.read_limit or h.waiting_staging_tokens() > before
        if exhausted:
            target, reason = 0, 'budget_exhausted'
            self._last_direction = self._pending_reverse_dir = self._pending_reverse_count = 0
        elif before < min_active_tokens:
            target, reason = min(self.maximum, min_active_tokens), 'floor_expand'
            self._pending_reverse_dir = self._pending_reverse_count = 0
        elif pending:
            reason = 'resize_pending'
            self._pending_reverse_dir = self._pending_reverse_count = 0
        elif self._ticks_since_reset <= 1:
            reason = 'warmup_observe'
            self._pending_reverse_dir = self._pending_reverse_count = 0
        else:
            want_shrink = (before > 0
                           and net_shrink > self.min_net_tok_s
                           and loss_read > self.hysteresis_ratio * gain_shrink)
            want_expand = (before < self.maximum
                           and net_expand > self.min_net_tok_s
                           and gain_expand > self.hysteresis_ratio * loss_read)
            cand_dir = -1 if want_shrink else (1 if want_expand else 0)
            if cand_dir == 0:
                self._pending_reverse_dir = 0
                self._pending_reverse_count = 0
            elif self._last_direction != 0 and cand_dir == -self._last_direction:
                if self._pending_reverse_dir == cand_dir:
                    self._pending_reverse_count += 1
                else:
                    self._pending_reverse_dir = cand_dir
                    self._pending_reverse_count = 1
                if self._pending_reverse_count >= 2:
                    self._pending_reverse_dir = 0
                    self._pending_reverse_count = 0
                    if cand_dir < 0:
                        target = max(min_active_tokens, (before - self.step_tokens) // self.page * self.page)
                        reason = 'throughput_shrink'
                    else:
                        target = min(self.maximum, before + self.step_tokens)
                        reason = 'throughput_expand'
                else:
                    reason = 'reversal_confirm'
            else:
                self._pending_reverse_dir = 0
                self._pending_reverse_count = 0
                if cand_dir < 0:
                    target = max(min_active_tokens, (before - self.step_tokens) // self.page * self.page)
                    reason = 'throughput_shrink'
                else:
                    target = min(self.maximum, before + self.step_tokens)
                    reason = 'throughput_expand'
        if synchronize is not None:
            decision = synchronize(dict(target=target, reason=reason))
            target, reason = decision['target'], decision['reason']
        applied = True
        if target != before:
            self._in_resize = True
            try:
                applied = h.resize_staging(target) is not False
            finally:
                self._in_resize = False
        actual_delta = h.staging_limit - before
        if not exhausted:
            if actual_delta > 0:
                self._last_direction = 1
            elif actual_delta < 0:
                self._last_direction = -1
        self.last_decision = dict(
            t=now, mode=self.mode, epoch=self.epoch, reason=reason,
            ticks_since_reset=self._ticks_since_reset,
            before_tokens=before, target_tokens=target, actual_target_tokens=h.staging_limit,
            applied=applied, changed=actual_delta != 0,
            t_prefill_s_per_tok=t_prefill, w_ssd_s_per_tok=w_ssd, alpha_ssd=alpha_ssd,
            w_ssd_exposed_s_per_tok=w_ssd_exposed,
            delta_tau_s=delta_tau_s, dw_expand_tok_s=dw_expand, dw_shrink_tok_s=dw_shrink,
            rho_expand=rho_expand, rho_shrink=rho_shrink, admit_prob=admit_prob,
            ghost_ssd_tok_s=ghost_ssd_rate,
            p_fail=p_fail, unit_read_cost=unit_read_cost,
            r_fail_tok_s=r_fail_tok, ssd_demand_tok_s=r_ssd_demand, failed_tokens=failed_tokens,
            loss_read_tok_s=loss_read,
            loss_evict_tok_s=loss_evict, loss_capacity_tok_s=loss_capacity,
            gain_write_expand_tok_s=gain_expand, gain_write_shrink_tok_s=gain_shrink,
            net_expand_tok_s=net_expand, net_shrink_tok_s=net_shrink, noise_floor_tok_s=self.noise_floor_tok_s,
            min_net_tok_s=self.min_net_tok_s, hysteresis_ratio=self.hysteresis_ratio,
            last_direction=self._last_direction, pending_reverse_count=self._pending_reverse_count,
            exposed_ssd_wall_wait_sum_s=wall_wait, interval_ssd_tokens=interval_ssd)
        if actual_delta:
            self._shift_ttd_on_resize(actual_delta, stage_rate)
            self.epoch += 1
            self.known_capacity = h.staging_limit
        self.events[reason] += 1
        self.window_start, self.next_tick = now, now + self.period
        self._clear_interval()
        if h.stats_path:
            with Path(str(h.stats_path) + '.capacity.jsonl').open('a') as f:
                f.write(json.dumps(self.last_decision, allow_nan=False) + '\n')

    maybe_step = tick

    def stats(self):
        return dict(mode=self.mode, next_tick=self.next_tick, events=dict(self.events),
                    last_decision=self.last_decision, epoch=self.epoch,
                    accepted_samples=len(self.accepted), slack_samples=len(self.slack),
                    read_ghost_pages=len(self._read_ghost),
                    maximum_staging_tokens=self.maximum,
                    max_staging_gb=self.max_staging_gb,
                    step_tokens=self.step_tokens, noise_floor_tok_s=self.noise_floor_tok_s,
                    **self.read_pressure.stats())

    snapshot = stats
