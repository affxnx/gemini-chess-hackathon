//! WASM-safe monotonic clock wrapper and Node-Fraction Time Manager.

#[cfg(not(target_arch = "wasm32"))]
#[derive(Copy, Clone)]
pub struct Clock {
    start: std::time::Instant,
}

#[cfg(not(target_arch = "wasm32"))]
impl Clock {
    #[inline(always)]
    pub fn now() -> Self {
        Self {
            start: std::time::Instant::now(),
        }
    }

    #[inline(always)]
    pub fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }
}

#[cfg(target_arch = "wasm32")]
#[derive(Copy, Clone)]
pub struct Clock;

#[cfg(target_arch = "wasm32")]
impl Clock {
    #[inline(always)]
    pub fn now() -> Self {
        Self
    }

    #[inline(always)]
    pub fn elapsed_ms(&self) -> u64 {
        0
    }
}

/// Soft/hard time allocation with root best-move node-fraction scaling and instability boost.
#[derive(Clone, Debug)]
pub struct TimeManager {
    pub active: bool,
    pub opt_time_ms: u64,
    pub max_time_ms: u64,
    prev_score: Option<i32>,
    prev_best: u16,
    stability: u32,
}

impl TimeManager {
    pub fn disabled() -> Self {
        Self {
            active: false,
            opt_time_ms: u64::MAX,
            max_time_ms: u64::MAX,
            prev_score: None,
            prev_best: 0,
            stability: 0,
        }
    }

    pub fn from_fixed_ms(ms: u64) -> Self {
        Self {
            active: true,
            opt_time_ms: ms,
            max_time_ms: ms,
            prev_score: None,
            prev_best: 0,
            stability: 0,
        }
    }

    pub fn from_soft_hard(opt_ms: u64, max_ms: u64) -> Self {
        let max_c = max_ms.max(1);
        let opt_c = opt_ms.max(1).min(max_c);
        Self {
            active: true,
            opt_time_ms: opt_c,
            max_time_ms: max_c,
            prev_score: None,
            prev_best: 0,
            stability: 0,
        }
    }

    /// Compute whether to stop cleanly after completing an iteration at `depth`.
    pub fn should_stop_after_depth(
        &mut self,
        elapsed_ms: u64,
        depth: u8,
        best_move_raw: u16,
        score: i32,
        best_move_nodes: u64,
        total_nodes: u64,
    ) -> bool {
        if !self.active {
            return false;
        }
        if elapsed_ms >= self.max_time_ms {
            return true;
        }
        if depth < 4 || self.opt_time_ms == self.max_time_ms {
            return elapsed_ms >= self.opt_time_ms;
        }

        if best_move_raw == self.prev_best {
            self.stability = (self.stability + 1).min(10);
        } else {
            self.stability = 0;
            self.prev_best = best_move_raw;
        }

        // Node-fraction factor: shrink time when one move dominates the tree (>85% nodes).
        let best_frac = if total_nodes > 0 {
            (best_move_nodes as f64) / (total_nodes as f64)
        } else {
            0.5
        };
        let mut factor: f64 = if best_frac > 0.85 {
            0.55
        } else if best_frac > 0.70 {
            0.78
        } else if best_frac > 0.50 {
            1.0
        } else {
            1.35
        };

        // Score-drop factor: extend up to ~1.8x when eval drops sharply.
        // Deliberately NOT depth/TC-specific: on a noise-dominated eval (pre-NNUE PST bootstrap)
        // a "60cp drop" is mostly search noise, and reacting to it burned the blitz clock
        // (measured 2026-01-01: -0.58 ply from move 30 onward, -61 Elo over 40 games).
        if let Some(prev) = self.prev_score {
            let drop = prev - score;
            if drop > 45 {
                factor *= 1.45;
            } else if drop > 20 {
                factor *= 1.20;
            }
        }
        self.prev_score = Some(score);

        // Mild best-move stability discount / fresh-best-move boost.
        if self.stability >= 5 {
            factor *= 0.88;
        } else if self.stability == 0 {
            factor *= 1.15;
        }

        let target = ((self.opt_time_ms as f64) * factor.clamp(0.45, 1.65)) as u64;
        let clamped_target = target.min(self.max_time_ms);
        if depth >= 5 && self.opt_time_ms < self.max_time_ms {
            let predictive = ((clamped_target * 65) / 100).max(1);
            elapsed_ms >= predictive
        } else {
            elapsed_ms >= clamped_target
        }
    }

    #[inline(always)]
    pub fn hard_expired(&self, elapsed_ms: u64) -> bool {
        self.active && elapsed_ms >= self.max_time_ms
    }
}
