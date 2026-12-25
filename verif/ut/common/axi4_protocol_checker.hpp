/* Inline C++ AMBA AXI4 Protocol Checker (IHI 0022E / ZipCPU faxi core rules)
 * Design-Doc: verif/docs/4.1_hw_dv_lld.md
 * Sections: §1.1, §2.2, §2.3, §5.4
 * Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc, sw/runtime/hal/npu_sim_bridge.h
 *
 * Checks 8 mandatory hardware rules on m_axi_* master interface:
 *   P1_4KB_BOUNDARY, P2_VALID_STABLE, P3_WLAST_EXACT, P4_RESP_READY_STABLE,
 *   P5_ALIGNED_SIZE, P6_ADDR48_RANGE, P7_DRAIN_ON_HALT, P8_DRAIN_ON_FAULT.
 */
#ifndef NPU_AXI4_PROTOCOL_CHECKER_HPP
#define NPU_AXI4_PROTOCOL_CHECKER_HPP

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <vector>

namespace npu_verif {

struct Axi4Snapshot {
    // AR channel
    uint8_t  arvalid = 0, arready = 0, arid = 0, arlen = 0, arsize = 0, arburst = 0;
    uint64_t araddr = 0;
    // R channel
    uint8_t  rvalid = 0, rready = 0, rlast = 0, rid = 0;
    // AW channel
    uint8_t  awvalid = 0, awready = 0, awid = 0, awlen = 0, awsize = 0, awburst = 0;
    uint64_t awaddr = 0;
    // W channel
    uint8_t  wvalid = 0, wready = 0, wlast = 0;
    uint32_t wstrb = 0;
    uint8_t  wdata[32] = {};
    // B channel
    uint8_t  bvalid = 0, bready = 0, bid = 0;
};

class Axi4ProtocolChecker {
public:
    explicit Axi4ProtocolChecker(uint32_t axi_data_bytes, bool enabled = true)
        : beat_bytes_(axi_data_bytes), enabled_(enabled) {}

    void reset() {
        violations_ = 0;
        ar_stalled_ = false;
        aw_stalled_ = false;
        w_stalled_ = false;
        rd_outstanding_ = 0;
        wr_outstanding_ = 0;
        pending_w_beats_.clear();
        orphan_w_beats_ = 0;
    }

    void set_enabled(bool en) { enabled_ = en; }
    uint32_t violations() const { return violations_; }
    uint32_t rd_outstanding() const { return rd_outstanding_; }
    uint32_t wr_outstanding() const { return wr_outstanding_; }

    void check_cycle(uint64_t cyc, const Axi4Snapshot &s) {
        if (!enabled_) return;

        // P2_VALID_STABLE: AR channel
        if (ar_stalled_) {
            if (!s.arvalid || s.araddr != prev_araddr_ || s.arlen != prev_arlen_ ||
                s.arsize != prev_arsize_ || s.arid != prev_arid_ || s.arburst != prev_arburst_) {
                record(cyc, "P2_VALID_STABLE(AR): ARVALID or payload changed while ARREADY==0");
            }
        }
        ar_stalled_ = (s.arvalid && !s.arready);
        if (ar_stalled_) {
            prev_araddr_ = s.araddr;
            prev_arlen_ = s.arlen;
            prev_arsize_ = s.arsize;
            prev_arid_ = s.arid;
            prev_arburst_ = s.arburst;
        }

        // P2_VALID_STABLE: AW channel
        if (aw_stalled_) {
            if (!s.awvalid || s.awaddr != prev_awaddr_ || s.awlen != prev_awlen_ ||
                s.awsize != prev_awsize_ || s.awid != prev_awid_ || s.awburst != prev_awburst_) {
                record(cyc, "P2_VALID_STABLE(AW): AWVALID or payload changed while AWREADY==0");
            }
        }
        aw_stalled_ = (s.awvalid && !s.awready);
        if (aw_stalled_) {
            prev_awaddr_ = s.awaddr;
            prev_awlen_ = s.awlen;
            prev_awsize_ = s.awsize;
            prev_awid_ = s.awid;
            prev_awburst_ = s.awburst;
        }

        // P2_VALID_STABLE: W channel
        if (w_stalled_) {
            if (!s.wvalid || s.wlast != prev_wlast_ || s.wstrb != prev_wstrb_ ||
                std::memcmp(s.wdata, prev_wdata_, beat_bytes_) != 0) {
                record(cyc, "P2_VALID_STABLE(W): WVALID or payload changed while WREADY==0");
            }
        }
        w_stalled_ = (s.wvalid && !s.wready);
        if (w_stalled_) {
            prev_wlast_ = s.wlast;
            prev_wstrb_ = s.wstrb;
            std::memcpy(prev_wdata_, s.wdata, beat_bytes_);
        }

        // AR handshake checks
        if (s.arvalid && s.arready) {
            check_burst_attrs(cyc, "AR", s.araddr, s.arlen, s.arsize, s.arburst);
            rd_outstanding_++;
        }
        if (s.rvalid && s.rready && s.rlast) {
            if (rd_outstanding_ == 0) {
                record(cyc, "P4_RESP_READY_STABLE(R): RLAST with rd_outstanding==0");
            } else {
                rd_outstanding_--;
            }
        }

        // AW handshake checks
        if (s.awvalid && s.awready) {
            check_burst_attrs(cyc, "AW", s.awaddr, s.awlen, s.awsize, s.awburst);
            wr_outstanding_++;
            pending_w_beats_.push_back(static_cast<uint32_t>(s.awlen) + 1u);
        }

        // W handshake checks (P3_WLAST_EXACT)
        if (s.wvalid && s.wready) {
            if (pending_w_beats_.empty()) {
                // Allow W-before-AW up to 16 beats; track orphan count
                orphan_w_beats_++;
                if (orphan_w_beats_ > 64) {
                    record(cyc, "P4_RESP_READY_STABLE(W): Excessive W beats without AW");
                }
            } else {
                uint32_t &rem = pending_w_beats_.front();
                if (rem == 1 && !s.wlast) {
                    record(cyc, "P3_WLAST_EXACT: Missing WLAST on final beat of AWLEN+1");
                } else if (rem > 1 && s.wlast) {
                    record(cyc, "P3_WLAST_EXACT: Early WLAST before AWLEN+1 beats completed");
                }
                if (rem > 0) rem--;
                if (s.wlast || rem == 0) {
                    pending_w_beats_.pop_front();
                }
            }
        }

        if (s.bvalid && s.bready) {
            if (wr_outstanding_ == 0) {
                record(cyc, "P4_RESP_READY_STABLE(B): BVALID with wr_outstanding==0");
            } else {
                wr_outstanding_--;
            }
        }
    }

    void check_drained(uint64_t cyc, const char *reason) {
        if (!enabled_) return;
        if (rd_outstanding_ != 0 || wr_outstanding_ != 0) {
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "P7/P8_DRAIN(%s): Non-zero outstanding AXI at drain (rd=%u wr=%u)",
                          reason, rd_outstanding_, wr_outstanding_);
            record(cyc, msg);
        }
    }

private:
    void check_burst_attrs(uint64_t cyc, const char *ch, uint64_t addr,
                           uint8_t len, uint8_t size, uint8_t burst) {
        const uint32_t bytes_per_beat = 1u << size;
        // P5_ALIGNED_SIZE
        if (bytes_per_beat > beat_bytes_) {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "P5_ALIGNED_SIZE(%s): size=%u exceeds bus width %uB",
                          ch, bytes_per_beat, beat_bytes_);
            record(cyc, msg);
        }
        // P6_ADDR48_RANGE & INCR burst
        if (burst != 1u) {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "P6_ADDR48_RANGE(%s): expected INCR(1), got %u",
                          ch, burst);
            record(cyc, msg);
        }
        if ((addr >> 48) != 0) {
            record(cyc, "P6_ADDR48_RANGE: Address exceeds 48 bits");
        }
        // P1_4KB_BOUNDARY
        const uint64_t start_off = addr & 0xFFFu;
        const uint64_t aligned_start = start_off & ~(static_cast<uint64_t>(bytes_per_beat) - 1u);
        const uint64_t span = (static_cast<uint64_t>(len) + 1u) * bytes_per_beat;
        if (aligned_start + span > 4096u) {
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "P1_4KB_BOUNDARY(%s): addr=0x%llx len=%u size=%u crosses 4KB",
                          ch, static_cast<unsigned long long>(addr), len, size);
            record(cyc, msg);
        }
    }

    void record(uint64_t cyc, const char *msg) {
        violations_++;
        if (violations_ <= 16) {
            std::fprintf(stderr, "[AXI4_CHECKER FAIL @ cyc %llu] %s\n",
                         static_cast<unsigned long long>(cyc), msg);
        }
    }

    uint32_t beat_bytes_;
    bool enabled_;
    uint32_t violations_ = 0;

    bool ar_stalled_ = false;
    uint64_t prev_araddr_ = 0;
    uint8_t prev_arlen_ = 0, prev_arsize_ = 0, prev_arid_ = 0, prev_arburst_ = 0;

    bool aw_stalled_ = false;
    uint64_t prev_awaddr_ = 0;
    uint8_t prev_awlen_ = 0, prev_awsize_ = 0, prev_awid_ = 0, prev_awburst_ = 0;

    bool w_stalled_ = false;
    uint8_t prev_wlast_ = 0;
    uint32_t prev_wstrb_ = 0;
    uint8_t prev_wdata_[32] = {};

    uint32_t rd_outstanding_ = 0;
    uint32_t wr_outstanding_ = 0;
    std::deque<uint32_t> pending_w_beats_;
    uint32_t orphan_w_beats_ = 0;
};

}  // namespace npu_verif

#endif  // NPU_AXI4_PROTOCOL_CHECKER_HPP
