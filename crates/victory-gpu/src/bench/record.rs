//! What a bench segment's frames add up to (pure: the bench module feeds
//! it present times, it gives numbers back).

/// Frame times over these bounds are counted (ms).
pub const OVER: [f32; 5] = [100.0, 125.0, 200.0, 500.0, 1000.0];
/// The longest frames kept per segment.
pub const HITCHES: usize = 5;

#[derive(Debug, Default, PartialEq)]
pub struct Summary {
    pub frames: usize,
    /// Frames per wall second over the counted frames.
    pub fps: f32,
    pub mean: f32,
    pub p50: f32,
    pub p90: f32,
    pub p95: f32,
    pub p99: f32,
    pub max: f32,
    pub over: [usize; OVER.len()],
    /// Milliseconds spent in frames over 125 ms.
    pub long_ms: f32,
}

/// Sorts `ms` and sums it up.
pub fn summary(ms: &mut [f32]) -> Summary {
    let n = ms.len();
    if n == 0 {
        return Summary::default();
    }
    let total: f32 = ms.iter().sum();
    ms.sort_by(f32::total_cmp);
    let at = |q: usize| ms[(n * q / 100).min(n - 1)];
    Summary {
        frames: n,
        fps: if total > 0.0 {
            n as f32 * 1000.0 / total
        } else {
            0.0
        },
        mean: total / n as f32,
        p50: ms[n / 2],
        p90: at(90),
        p95: at(95),
        p99: at(99),
        max: ms[n - 1],
        over: OVER.map(|o| ms.iter().filter(|f| **f > o).count()),
        long_ms: ms.iter().filter(|f| **f > 125.0).sum(),
    }
}

/// The `HITCHES` longest of `(seconds into the segment, ms)`, longest
/// first.
pub fn hitches(frames: &[(f32, f32)]) -> Vec<(f32, f32)> {
    let mut v = frames.to_vec();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v.truncate(HITCHES);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_segment_is_summed_up() {
        let mut f: Vec<f32> = (1..=100).map(|n| n as f32).collect();
        f.extend([150.0, 250.0, 600.0, 1200.0]);
        f.reverse();
        let s = summary(&mut f);
        assert_eq!(s.frames, 104);
        assert_eq!(s.p50, 53.0);
        assert_eq!(s.p95, 99.0);
        assert_eq!(s.max, 1200.0);
        assert_eq!(s.over, [4, 4, 3, 2, 1]);
        assert_eq!(s.long_ms, 2200.0);
        let total = 5050.0 + 2200.0;
        assert!((s.mean - total / 104.0).abs() < 1e-3);
        assert!((s.fps - 104.0 * 1000.0 / total).abs() < 1e-3);
        assert_eq!(summary(&mut []), Summary::default());
    }

    #[test]
    fn hitches_are_the_longest() {
        let f = [
            (0.1, 30.0),
            (1.0, 300.0),
            (2.0, 40.0),
            (3.0, 90.0),
            (4.0, 31.0),
            (5.0, 500.0),
            (6.0, 33.0),
        ];
        assert_eq!(
            hitches(&f),
            vec![
                (5.0, 500.0),
                (1.0, 300.0),
                (3.0, 90.0),
                (2.0, 40.0),
                (6.0, 33.0)
            ]
        );
    }
}
