#pragma once
// Dynamic closed-loop PCIe offload balancer (opt-in: STRATA_PCIE_BALANCER=1).
// Minimizes total verify round wall-time (dw + dp = ver.ms_wait + ver.ms_pool) per window
// via a damped hill-climbing / perturb-and-observe controller on drive.d.pcie_num (0..256).
// Unlike equating wait == pool (which ignores non-PCIe pre-doorbell GPU time), this directly
// minimizes total round latency across changing cache hit rates and window sizes.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::core {

struct PcieBalancer {
    bool on = false;
    double frac = 0.35;
    double init_frac = 0.35;
    double min_frac = 0.15;
    double max_frac = 0.45;
    double step_size = 0.04;
    int eval_windows = 12;   // windows per evaluation epoch

    double prev_wait = 0.0;
    double prev_pool = 0.0;
    double epoch_total = 0.0;
    double epoch_wait = 0.0;
    double epoch_pool = 0.0;
    int epoch_n = 0;

    double best_avg = 1e9;
    double best_frac = 0.35;
    double prev_avg = 1e9;
    int dir = -1;            // start by probing slightly downward from initial frac
    bool have_prev = false;

    double min_seen = 1.0;
    double max_seen = 0.0;
    int samples = 0;
    int updates = 0;

    void init(double start_frac, double cur_wait, double cur_pool) {
        const char* ev = std::getenv("STRATA_PCIE_BALANCER");
        on = (ev == nullptr || std::atoi(ev) != 0);
        frac = std::clamp(start_frac, 0.0, 1.0);
        init_frac = frac;
        best_frac = frac;
        min_seen = frac;
        max_seen = frac;
        if (const char* v = std::getenv("STRATA_PCIE_BALANCER_MIN"); v && v[0])
            min_frac = std::clamp(std::atof(v), 0.0, 1.0);
        if (const char* v = std::getenv("STRATA_PCIE_BALANCER_MAX"); v && v[0])
            max_frac = std::clamp(std::atof(v), min_frac, 1.0);
        if (const char* v = std::getenv("STRATA_PCIE_BALANCER_STEP"); v && v[0])
            step_size = std::clamp(std::atof(v), 0.01, 0.15);
        if (const char* v = std::getenv("STRATA_PCIE_BALANCER_EVERY"); v && v[0])
            eval_windows = std::max(4, std::atoi(v));
        prev_wait = cur_wait;
        prev_pool = cur_pool;
        epoch_total = epoch_wait = epoch_pool = 0.0;
        epoch_n = 0;
        best_avg = prev_avg = 1e9;
        dir = -1;
        have_prev = false;
        samples = 0;
        updates = 0;
    }

    void reset_marks(double cur_wait, double cur_pool) {
        prev_wait = cur_wait;
        prev_pool = cur_pool;
    }

    // Returns updated pcie_num (0..256), or -1 if no change.
    int step(double cur_wait, double cur_pool) {
        const double dw = cur_wait - prev_wait;
        const double dp = cur_pool - prev_pool;
        prev_wait = cur_wait;
        prev_pool = cur_pool;
        if (!on) return -1;
        if (dw <= 0.1 || dp <= 0.1 || dw > 150.0 || dp > 150.0) return -1;
        epoch_wait += dw;
        epoch_pool += dp;
        epoch_total += (dw + dp);
        ++epoch_n;
        ++samples;
        if (epoch_n < eval_windows) return -1;

        const double avg = epoch_total / (double) epoch_n;
        epoch_total = epoch_wait = epoch_pool = 0.0;
        epoch_n = 0;

        if (avg < best_avg) {
            best_avg = avg;
            best_frac = frac;
        }
        if (have_prev && avg > prev_avg * 1.015) {
            // Last move made total round time worse -> reverse direction and damp step
            dir = -dir;
            step_size = std::max(0.02, step_size * 0.75);
        }
        prev_avg = avg;
        have_prev = true;

        double nf = std::clamp(frac + dir * step_size, min_frac, max_frac);
        if (nf == frac) {
            dir = -dir;
            nf = std::clamp(frac + dir * step_size, min_frac, max_frac);
        }
        const int old_num = std::clamp((int) std::lround(frac * 256.0), 0, 256);
        const int new_num = std::clamp((int) std::lround(nf * 256.0), 0, 256);
        frac = nf;
        min_seen = std::min(min_seen, frac);
        max_seen = std::max(max_seen, frac);
        if (new_num == old_num) return -1;
        ++updates;
        return new_num;
    }

    void print_stats() const {
        if (!on) return;
        std::printf("%-24s %d updates over %d windows, frac %.2f -> %.2f [%.2f..%.2f], best %.2f (%.2f ms/rnd)\n",
                    "pcie balancer", updates, samples, init_frac, frac, min_seen, max_seen, best_frac, best_avg);
    }
};

}  // namespace strata::core
