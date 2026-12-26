"""AXI4 Burst Splitter (4KB + Max-Beats) & Outstanding Sliding-Window Latency Model.

Design-Doc: verif/ca_model/p1_ca_model_lld.md
Sections: §4.1, §4.2.2, §4.2.3, §4.3, 附录 A
Contracts: arch/configs/npu_sku_params.jsonc, arch/configs/npu_isa_v1.jsonc

Implements Red-Team P1-6(c) fix:
    max_burst_bytes = max_beats * beat_bytes - (addr % beat_bytes)
guaranteeing strictly 1 <= beats <= max_beats for every burst regardless of alignment,
and supports Phase 2A-2 TMA_LOAD_IM2COL valid-tap burst scheduling (0 AXI reads on OOB pad taps)
and LUT_SRAM bypass direct load bursts.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .sku_config import AxiMetrics, MicroarchTimingProfile, SkuHardwareConfig


@dataclass(frozen=True)
class AxiBurst:
    addr: int
    nbytes: int
    beats: int


def build_axi_bursts_from_spans(
    spans: Sequence[Tuple[int, int]],
    beat_bytes: int,
    max_beats: int,
    boundary_bytes: int = 4096,
) -> Tuple[List[AxiBurst], int]:
    """Decompose arbitrary `(ext_addr, nbytes)` spans into legal AXI4 bursts (<= max_beats, no 4KB crossing)."""
    bursts: List[AxiBurst] = []
    split_4kb_cnt = 0
    mask_4kb = ~(boundary_bytes - 1)

    for addr, rem in spans:
        while rem > 0:
            addr_off = addr % beat_bytes
            # P1-6(c): deduct unaligned offset so beats never exceed max_beats (no illegal 17-beat burst)
            max_burst_bytes = max_beats * beat_bytes - addr_off
            next_4kb = (addr & mask_4kb) + boundary_bytes
            to_4kb = next_4kb - addr
            chunk = min(rem, max_burst_bytes, to_4kb)
            if chunk == to_4kb and rem > to_4kb and to_4kb < max_burst_bytes:
                split_4kb_cnt += 1
            beats = math.ceil((addr_off + chunk) / beat_bytes)
            assert 1 <= beats <= max_beats, f"Illegal burst beats={beats} > {max_beats}"
            bursts.append(AxiBurst(addr=addr, nbytes=chunk, beats=beats))
            addr += chunk
            rem -= chunk

    return bursts, split_4kb_cnt


def build_axi_bursts(
    ext_start: int,
    rows: int,
    row_bytes: int,
    ext_stride_b: int,
    beat_bytes: int,
    max_beats: int,
    coalesce: bool = True,
    boundary_bytes: int = 4096,
) -> Tuple[List[AxiBurst], int]:
    """Decompose a 2D external transfer into legal AXI4 bursts (<= max_beats, no 4KB crossing)."""
    if rows <= 0 or row_bytes <= 0:
        return [], 0

    if coalesce and (rows == 1 or ext_stride_b == row_bytes):
        spans = [(ext_start, rows * row_bytes)]
    else:
        spans = [(ext_start + r * ext_stride_b, row_bytes) for r in range(rows)]

    return build_axi_bursts_from_spans(spans, beat_bytes, max_beats, boundary_bytes)


class _AxiChannelState:
    """Sliding outstanding-window tracker for one AXI4 Read or Write channel."""

    def __init__(self, max_outstanding: int) -> None:
        self.max_outstanding = max(1, max_outstanding)
        self.inflight_done: List[float] = []  # min-heap of completion cycles
        self.last_req_cycle: float = -1.0
        self.bus_free_cycle: float = 0.0
        self.peak_outstanding: int = 0
        self.total_bursts: int = 0
        self.total_latency_sum: float = 0.0
        self.last_done_cycle: float = 0.0

    def _evict_completed(self, now: float) -> None:
        eps = max(1e-9, abs(now) * 1e-12)
        while self.inflight_done and self.inflight_done[0] <= now + eps:
            heapq.heappop(self.inflight_done)

    def schedule_bursts(
        self,
        bursts: List[AxiBurst],
        start_cycle: float,
        *,
        is_write: bool,
        rd_latency: float,
        wr_bresp_latency: float,
        ddr_bytes_per_cyc: float,
        inter_burst_bubble: float = 0.0,
    ) -> float:
        """Schedule a list of bursts onto this channel; returns final completion cycle."""
        if not bursts:
            return start_cycle

        t_req_floor = start_cycle
        cmd_done = start_cycle

        for b in bursts:
            t_req = max(t_req_floor, self.last_req_cycle + 1.0)
            self._evict_completed(t_req)
            while len(self.inflight_done) >= self.max_outstanding:
                earliest = heapq.heappop(self.inflight_done)
                if earliest > t_req:
                    t_req = earliest
                self._evict_completed(t_req)

            self.last_req_cycle = t_req
            d_beat = float(b.beats)
            if ddr_bytes_per_cyc > 0.0:
                d_beat = max(d_beat, b.nbytes / ddr_bytes_per_cyc)

            if not is_write:
                t_first = max(t_req + rd_latency, self.bus_free_cycle)
                t_done = t_first + d_beat
                self.bus_free_cycle = t_done
            else:
                t_w_start = max(t_req, self.bus_free_cycle)
                t_w_last = t_w_start + d_beat
                self.bus_free_cycle = t_w_last + inter_burst_bubble
                t_done = t_w_last + wr_bresp_latency + inter_burst_bubble

            heapq.heappush(self.inflight_done, t_done)
            if len(self.inflight_done) > self.peak_outstanding:
                self.peak_outstanding = len(self.inflight_done)

            self.total_bursts += 1
            self.total_latency_sum += (t_done - t_req)
            if t_done > cmd_done:
                cmd_done = t_done
            if t_done > self.last_done_cycle:
                self.last_done_cycle = t_done
            t_req_floor = t_req

        return cmd_done


class AxiSubsystemModel:
    """Full-duplex AXI4 subsystem tracking IFETCH, TMA_LD (read / Im2Col / LUT), and TMA_ST (write)."""

    def __init__(self, sku: SkuHardwareConfig, prof: MicroarchTimingProfile) -> None:
        self.sku = sku
        self.prof = prof
        self.eff_ports = (
            prof.axi_port_count_override
            if prof.axi_port_count_override is not None
            else sku.axi_num_ports
        )
        # DDR bandwidth ceiling in bytes/cycle (0.0 => unlimited ideal Verilator slave)
        self.ddr_bytes_per_cyc = (
            (prof.axi_ddr_eff_bw_gbps * 1000.0) / sku.freq_mhz
            if prof.axi_ddr_eff_bw_gbps > 0.0
            else 0.0
        )
        eff_outst = (
            prof.axi_outstanding_override
            if prof.axi_outstanding_override is not None
            else sku.axi_outstanding
        )
        self.rd_ch = _AxiChannelState(eff_outst)
        self.wr_ch = _AxiChannelState(eff_outst)
        self.ifetch_ch = self.rd_ch if self.eff_ports == 1 else _AxiChannelState(eff_outst)

        self.read_bytes: int = 0
        self.write_bytes: int = 0
        self.ifetch_bytes: int = 0
        self.boundary_4kb_splits: int = 0

    @property
    def all_drained_cycle(self) -> float:
        return max(
            self.rd_ch.last_done_cycle,
            self.wr_ch.last_done_cycle,
            self.ifetch_ch.last_done_cycle,
        )

    def schedule_ifetch_cold_fill(self, cmd_total_bytes: int, cmd_base_addr: int = 0) -> float:
        """Schedule initial instruction fetch into InstFIFO; returns cycle PC=0 is ready."""
        if cmd_total_bytes <= 0:
            return 0.0
        if self.prof.ifetch_blocking_window:
            win_bytes = min(cmd_total_bytes, self.sku.inst_fifo_kb * 1024)
            win_insns = win_bytes // 8
            bursts, splits = build_axi_bursts(
                cmd_base_addr,
                1,
                win_bytes,
                win_bytes,
                self.sku.axi_beat_bytes,
                self.prof.axi_max_burst_beats,
                coalesce=True,
                boundary_bytes=self.prof.axi_4kb_boundary_bytes,
            )
            self.boundary_4kb_splits += splits
            self.ifetch_ch.schedule_bursts(
                bursts,
                0.0,
                is_write=False,
                rd_latency=float(self.prof.axi_rd_latency_cycles),
                wr_bresp_latency=float(self.prof.axi_wr_bresp_latency_cycles),
                ddr_bytes_per_cyc=self.ddr_bytes_per_cyc,
            )
            self.ifetch_bytes += cmd_total_bytes
            total_beats = sum(b.beats for b in bursts)
            fill_cyc = float(
                win_insns
                + total_beats
                + len(bursts) * (2 + self.prof.axi_rd_latency_cycles)
            )
            if self.ifetch_ch.bus_free_cycle < fill_cyc:
                self.ifetch_ch.bus_free_cycle = fill_cyc
            if self.ifetch_ch.last_done_cycle < fill_cyc:
                self.ifetch_ch.last_done_cycle = fill_cyc
            return fill_cyc

        first_chunk = min(cmd_total_bytes, max(64, self.sku.axi_beat_bytes))
        first_bursts, s0 = build_axi_bursts(
            cmd_base_addr,
            1,
            first_chunk,
            first_chunk,
            self.sku.axi_beat_bytes,
            self.prof.axi_max_burst_beats,
            coalesce=True,
            boundary_bytes=self.prof.axi_4kb_boundary_bytes,
        )
        self.boundary_4kb_splits += s0
        pc0_ready = self.ifetch_ch.schedule_bursts(
            first_bursts,
            0.0,
            is_write=False,
            rd_latency=float(self.prof.axi_rd_latency_cycles),
            wr_bresp_latency=float(self.prof.axi_wr_bresp_latency_cycles),
            ddr_bytes_per_cyc=self.ddr_bytes_per_cyc,
        )
        rem_bytes = min(cmd_total_bytes, self.sku.inst_fifo_kb * 1024) - first_chunk
        if rem_bytes > 0:
            rem_bursts, s1 = build_axi_bursts(
                cmd_base_addr + first_chunk,
                1,
                rem_bytes,
                rem_bytes,
                self.sku.axi_beat_bytes,
                self.prof.axi_max_burst_beats,
                coalesce=True,
                boundary_bytes=self.prof.axi_4kb_boundary_bytes,
            )
            self.boundary_4kb_splits += s1
            self.ifetch_ch.schedule_bursts(
                rem_bursts,
                1.0,
                is_write=False,
                rd_latency=float(self.prof.axi_rd_latency_cycles),
                wr_bresp_latency=float(self.prof.axi_wr_bresp_latency_cycles),
                ddr_bytes_per_cyc=self.ddr_bytes_per_cyc,
            )
        self.ifetch_bytes += cmd_total_bytes
        return pc0_ready

    def schedule_tma_load(
        self,
        ext_start: int,
        rows: int,
        row_bytes: int,
        ext_stride_b: int,
        start_cycle: float,
    ) -> float:
        bursts, splits = build_axi_bursts(
            ext_start,
            rows,
            row_bytes,
            ext_stride_b,
            self.sku.axi_beat_bytes,
            self.prof.axi_max_burst_beats,
            coalesce=self.prof.tma_coalesce_contiguous,
            boundary_bytes=self.prof.axi_4kb_boundary_bytes,
        )
        self.boundary_4kb_splits += splits
        self.read_bytes += rows * row_bytes
        rd_lat = float(self.prof.axi_rd_latency_cycles + self.prof.tma_ld_burst_setup_cycles)
        done = self.rd_ch.schedule_bursts(
            bursts,
            start_cycle,
            is_write=False,
            rd_latency=rd_lat,
            wr_bresp_latency=float(self.prof.axi_wr_bresp_latency_cycles),
            ddr_bytes_per_cyc=self.ddr_bytes_per_cyc,
        )
        extra = float(rows * self.prof.tma_ld_row_overhead_cycles)
        if self.prof.tma_ld_l1_wr_serial:
            total_lines = rows * math.ceil(row_bytes / self.sku.l1_line_bytes) if row_bytes > 0 else 0
            extra += float(total_lines)
        return done + extra + self.prof.tma_l1_tail_cycles

    def schedule_tma_im2col(
        self,
        valid_spans: Sequence[Tuple[int, int]],
        start_cycle: float,
    ) -> float:
        """Schedule valid (non-padded) Im2Col tap reads through 4KB splitter & outstanding min-heap.

        Out-of-bounds pad taps are omitted from `valid_spans` and incur strictly 0 AXI read bytes/bursts.
        """
        if not valid_spans:
            return start_cycle
        bursts, splits = build_axi_bursts_from_spans(
            valid_spans,
            self.sku.axi_beat_bytes,
            self.prof.axi_max_burst_beats,
            boundary_bytes=self.prof.axi_4kb_boundary_bytes,
        )
        self.boundary_4kb_splits += splits
        self.read_bytes += sum(nbytes for _, nbytes in valid_spans)
        rd_lat = float(self.prof.axi_rd_latency_cycles + self.prof.tma_ld_burst_setup_cycles)
        done = self.rd_ch.schedule_bursts(
            bursts,
            start_cycle + float(self.prof.im2col_init_cycles),
            is_write=False,
            rd_latency=rd_lat,
            wr_bresp_latency=float(self.prof.axi_wr_bresp_latency_cycles),
            ddr_bytes_per_cyc=self.ddr_bytes_per_cyc,
        )
        return done + float(self.prof.im2col_out_pipe_cycles)

    def schedule_tma_store(
        self,
        ext_start: int,
        rows: int,
        row_bytes: int,
        ext_stride_b: int,
        start_cycle: float,
    ) -> float:
        bursts, splits = build_axi_bursts(
            ext_start,
            rows,
            row_bytes,
            ext_stride_b,
            self.sku.axi_beat_bytes,
            self.prof.axi_max_burst_beats,
            coalesce=self.prof.tma_coalesce_contiguous,
            boundary_bytes=self.prof.axi_4kb_boundary_bytes,
        )
        self.boundary_4kb_splits += splits
        self.write_bytes += rows * row_bytes
        if self.prof.tma_st_serial_per_line:
            row_lines = math.ceil(row_bytes / self.sku.l1_line_bytes) if row_bytes > 0 else 0
            total_lines = rows * row_lines
            beats_per_line = max(1, math.ceil(self.sku.l1_line_bytes / self.sku.axi_beat_bytes))
            cyc_per_line = 3 + 2 * beats_per_line + self.prof.axi_wr_bresp_latency_cycles
            t_start = max(start_cycle, self.wr_ch.bus_free_cycle)
            done = t_start + float(total_lines * cyc_per_line + rows * self.prof.tma_st_row_overhead_cycles + 3)
            self.wr_ch.bus_free_cycle = done
            self.wr_ch.last_done_cycle = max(self.wr_ch.last_done_cycle, done)
            self.wr_ch.total_bursts += max(len(bursts), total_lines)
            self.wr_ch.peak_outstanding = max(self.wr_ch.peak_outstanding, 1)
            self.wr_ch.total_latency_sum += float(total_lines * cyc_per_line)
            return done
        done = self.wr_ch.schedule_bursts(
            bursts,
            start_cycle,
            is_write=True,
            rd_latency=float(self.prof.axi_rd_latency_cycles),
            wr_bresp_latency=float(self.prof.axi_wr_bresp_latency_cycles),
            ddr_bytes_per_cyc=self.ddr_bytes_per_cyc,
            inter_burst_bubble=float(self.prof.axi_wr_inter_burst_bubble_cycles),
        )
        return done + float(self.prof.tma_st_pipe_latency_cycles)

    def build_metrics(self, total_cycles: int) -> AxiMetrics:
        cyc = max(1, total_cycles)
        freq_ghz = self.sku.freq_mhz / 1000.0
        achieved_rd = ((self.read_bytes + self.ifetch_bytes) * freq_ghz) / cyc
        achieved_wr = (self.write_bytes * freq_ghz) / cyc
        achieved_tot = achieved_rd + achieved_wr

        port_peak_gbps = self.eff_ports * 2.0 * self.sku.axi_beat_bytes * freq_ghz
        if self.prof.axi_ddr_eff_bw_gbps > 0.0:
            peak_bw = min(port_peak_gbps, self.prof.axi_ddr_eff_bw_gbps)
        else:
            peak_bw = port_peak_gbps
        bw_util = min(1.0, achieved_tot / peak_bw) if peak_bw > 0.0 else 0.0

        rd_bursts = self.rd_ch.total_bursts + (
            0 if self.ifetch_ch is self.rd_ch else self.ifetch_ch.total_bursts
        )
        rd_lat_sum = self.rd_ch.total_latency_sum + (
            0.0 if self.ifetch_ch is self.rd_ch else self.ifetch_ch.total_latency_sum
        )
        avg_rd_lat = (rd_lat_sum / rd_bursts) if rd_bursts > 0 else 0.0
        avg_wr_lat = (
            (self.wr_ch.total_latency_sum / self.wr_ch.total_bursts)
            if self.wr_ch.total_bursts > 0
            else 0.0
        )

        return AxiMetrics(
            read_bytes=self.read_bytes,
            write_bytes=self.write_bytes,
            ifetch_bytes=self.ifetch_bytes,
            read_bursts=rd_bursts,
            write_bursts=self.wr_ch.total_bursts,
            boundary_4kb_splits=self.boundary_4kb_splits,
            peak_rd_outstanding=self.rd_ch.peak_outstanding,
            peak_wr_outstanding=self.wr_ch.peak_outstanding,
            avg_rd_burst_latency=avg_rd_lat,
            avg_wr_burst_latency=avg_wr_lat,
            achieved_rd_bw_gbps=achieved_rd,
            achieved_wr_bw_gbps=achieved_wr,
            achieved_total_bw_gbps=achieved_tot,
            axi_bw_utilization=bw_util,
        )
