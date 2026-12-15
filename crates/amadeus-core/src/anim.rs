//! Keyframed (animatable) values.
//!
//! An `Anim<T>` is either a constant or a list of keys. Key times are seconds
//! relative to the owner's start (clip-local time). The interpolation stored on
//! a key shapes the curve from that key to the next one.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Interp {
    #[default]
    Linear,
    Hold,
    Ease,
    EaseIn,
    EaseOut,
}

impl Interp {
    pub const ALL: [Interp; 5] = [Interp::Linear, Interp::Hold, Interp::Ease, Interp::EaseIn, Interp::EaseOut];

    pub fn shape(self, u: f64) -> f64 {
        let u = u.clamp(0.0, 1.0);
        match self {
            Interp::Linear => u,
            Interp::Hold => 0.0,
            Interp::Ease => u * u * (3.0 - 2.0 * u),
            Interp::EaseIn => u * u * u,
            Interp::EaseOut => 1.0 - (1.0 - u).powi(3),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Interp::Linear => "Linear",
            Interp::Hold => "Hold",
            Interp::Ease => "Suave",
            Interp::EaseIn => "Ease in",
            Interp::EaseOut => "Ease out",
        }
    }
}

/// Values that can be interpolated.
pub trait Lerp: Clone {
    fn lerp(&self, other: &Self, u: f64) -> Self;
}

impl Lerp for f64 {
    fn lerp(&self, o: &Self, u: f64) -> Self {
        self + (o - self) * u
    }
}

impl Lerp for f32 {
    fn lerp(&self, o: &Self, u: f64) -> Self {
        self + (o - self) * u as f32
    }
}

impl<const N: usize> Lerp for [f32; N] {
    fn lerp(&self, o: &Self, u: f64) -> Self {
        let mut r = *self;
        for i in 0..N {
            r[i] = self[i] + (o[i] - self[i]) * u as f32;
        }
        r
    }
}

impl<const N: usize> Lerp for [f64; N] {
    fn lerp(&self, o: &Self, u: f64) -> Self {
        let mut r = *self;
        for i in 0..N {
            r[i] = self[i] + (o[i] - self[i]) * u;
        }
        r
    }
}

impl Lerp for bool {
    fn lerp(&self, o: &Self, u: f64) -> Self {
        if u < 1.0 { *self } else { *o }
    }
}

impl Lerp for i64 {
    fn lerp(&self, o: &Self, u: f64) -> Self {
        if u < 1.0 { *self } else { *o }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Key<T> {
    pub t: f64,
    pub v: T,
    #[serde(default)]
    pub i: Interp,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Anim<T> {
    Const(T),
    Keys { kf: Vec<Key<T>> },
}

impl<T: Default> Default for Anim<T> {
    fn default() -> Self {
        Anim::Const(T::default())
    }
}

impl<T: Lerp> From<T> for Anim<T> {
    fn from(v: T) -> Self {
        Anim::Const(v)
    }
}

impl<T: Lerp> Anim<T> {
    pub fn is_animated(&self) -> bool {
        matches!(self, Anim::Keys { kf } if !kf.is_empty())
    }

    pub fn keys(&self) -> &[Key<T>] {
        match self {
            Anim::Keys { kf } => kf,
            Anim::Const(_) => &[],
        }
    }

    /// Value at local time `t`.
    pub fn at(&self, t: f64) -> T {
        match self {
            Anim::Const(v) => v.clone(),
            Anim::Keys { kf } => {
                debug_assert!(!kf.is_empty());
                if kf.len() == 1 || t <= kf[0].t {
                    return kf[0].v.clone();
                }
                let last = kf.last().unwrap();
                if t >= last.t {
                    return last.v.clone();
                }
                // binary search for the segment
                let idx = match kf.binary_search_by(|k| k.t.partial_cmp(&t).unwrap()) {
                    Ok(i) => return kf[i].v.clone(),
                    Err(i) => i - 1,
                };
                let (a, b) = (&kf[idx], &kf[idx + 1]);
                if b.t <= a.t {
                    return b.v.clone();
                }
                let u = a.i.shape((t - a.t) / (b.t - a.t));
                a.v.lerp(&b.v, u)
            }
        }
    }

    /// Insert or replace a key at `t`.
    pub fn set_key(&mut self, t: f64, v: T, i: Interp) {
        const EPS: f64 = 1e-6;
        match self {
            Anim::Const(_) => *self = Anim::Keys { kf: vec![Key { t, v, i }] },
            Anim::Keys { kf } => {
                if let Some(k) = kf.iter_mut().find(|k| (k.t - t).abs() < EPS) {
                    k.v = v;
                    k.i = i;
                } else {
                    kf.push(Key { t, v, i });
                    kf.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap());
                }
            }
        }
    }

    /// Set the value: edits the key at `t` when animated, else the constant.
    pub fn set(&mut self, t: f64, v: T) {
        if self.is_animated() {
            self.set_key(t, v, Interp::Linear);
        } else {
            *self = Anim::Const(v);
        }
    }

    pub fn remove_key(&mut self, t: f64) {
        if let Anim::Keys { kf } = self {
            let at = Anim::Keys { kf: kf.clone() }.at(t);
            kf.retain(|k| (k.t - t).abs() >= 1e-4);
            if kf.is_empty() {
                *self = Anim::Const(at);
            }
        }
    }

    pub fn has_key_at(&self, t: f64, tol: f64) -> bool {
        self.keys().iter().any(|k| (k.t - t).abs() <= tol)
    }

    /// Drop animation, keeping the value at `t`.
    pub fn flatten(&mut self, t: f64) {
        let v = self.at(t);
        *self = Anim::Const(v);
    }

    pub fn shift(&mut self, dt: f64) {
        if let Anim::Keys { kf } = self {
            for k in kf {
                k.t += dt;
            }
        }
    }

    /// Scale key times (used when a clip's speed changes).
    pub fn scale_time(&mut self, s: f64) {
        if let Anim::Keys { kf } = self {
            for k in kf {
                k.t *= s;
            }
        }
    }

    /// Keep keys in [t0, t1] (shifted by -t0), adding boundary keys so the
    /// curve inside the window is unchanged. Used by split/trim.
    pub fn window(&self, t0: f64, t1: f64) -> Anim<T> {
        match self {
            Anim::Const(v) => Anim::Const(v.clone()),
            Anim::Keys { kf } => {
                let mut out: Vec<Key<T>> = Vec::new();
                let first_i = kf.iter().rev().find(|k| k.t <= t0).map(|k| k.i).unwrap_or_default();
                out.push(Key { t: 0.0, v: self.at(t0), i: first_i });
                for k in kf.iter().filter(|k| k.t > t0 + 1e-9 && k.t < t1 - 1e-9) {
                    out.push(Key { t: k.t - t0, v: k.v.clone(), i: k.i });
                }
                out.push(Key { t: t1 - t0, v: self.at(t1), i: Interp::Linear });
                if out.len() == 2 && kf.len() == 1 {
                    return Anim::Const(kf[0].v.clone());
                }
                Anim::Keys { kf: out }
            }
        }
    }
}

impl Anim<f64> {
    /// Integral of the curve over [0, t]. Exact for constant/linear/hold
    /// segments, Simpson's rule for eased ones. Speed ramps use this to map
    /// clip time to source time.
    pub fn integrate(&self, t: f64) -> f64 {
        if t <= 0.0 {
            return 0.0;
        }
        match self {
            Anim::Const(v) => v * t,
            Anim::Keys { kf } => {
                let mut bounds = vec![0.0];
                bounds.extend(kf.iter().map(|k| k.t).filter(|&kt| kt > 0.0 && kt < t));
                bounds.push(t);
                let mut total = 0.0;
                for w in bounds.windows(2) {
                    let (a, b) = (w[0], w[1]);
                    if b <= a {
                        continue;
                    }
                    // interpolation of the segment containing (a,b)
                    let seg = kf.iter().rev().find(|k| k.t <= a + 1e-12);
                    let inside = seg.is_some() && a < kf.last().unwrap().t;
                    let interp = if inside { seg.unwrap().i } else { Interp::Linear };
                    match interp {
                        Interp::Hold => total += self.at(a) * (b - a),
                        Interp::Linear => total += (self.at(a) + self.at(b)) * 0.5 * (b - a),
                        _ => {
                            let mut n = (((b - a) * 240.0).ceil() as usize).max(2);
                            n += n % 2;
                            let h = (b - a) / n as f64;
                            let mut s = self.at(a) + self.at(b);
                            for j in 1..n {
                                s += if j % 2 == 1 { 4.0 } else { 2.0 } * self.at(a + j as f64 * h);
                            }
                            total += s * h / 3.0;
                        }
                    }
                }
                total
            }
        }
    }

    pub fn as_const(&self) -> f64 {
        self.at(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn const_and_keys() {
        let mut a: Anim<f64> = Anim::Const(2.0);
        assert_eq!(a.at(5.0), 2.0);
        a.set_key(0.0, 0.0, Interp::Linear);
        a.set_key(2.0, 10.0, Interp::Linear);
        assert!((a.at(1.0) - 5.0).abs() < 1e-9);
        assert_eq!(a.at(-1.0), 0.0);
        assert_eq!(a.at(3.0), 10.0);
        a.set_key(1.0, 1.0, Interp::Hold);
        assert_eq!(a.at(1.5), 1.0);
        a.remove_key(1.0);
        assert!((a.at(1.0) - 5.0).abs() < 1e-9);
    }

    #[test]
    fn integrate_linear_ramp() {
        let mut s: Anim<f64> = Anim::Const(1.0);
        assert!((s.integrate(3.0) - 3.0).abs() < 1e-9);
        s.set_key(0.0, 1.0, Interp::Linear);
        s.set_key(2.0, 3.0, Interp::Linear);
        // area of trapezoid 0..2 = 4, then constant 3 for 1s
        assert!((s.integrate(3.0) - 7.0).abs() < 1e-9);
        let mut e: Anim<f64> = Anim::Const(1.0);
        e.set_key(0.0, 0.0, Interp::Ease);
        e.set_key(1.0, 1.0, Interp::Linear);
        // smoothstep integrates to 0.5 on [0,1]
        assert!((e.integrate(1.0) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn window_keeps_curve() {
        let mut a: Anim<f64> = Anim::Const(0.0);
        a.set_key(0.0, 0.0, Interp::Linear);
        a.set_key(4.0, 4.0, Interp::Linear);
        let w = a.window(1.0, 3.0);
        assert!((w.at(0.0) - 1.0).abs() < 1e-9);
        assert!((w.at(1.0) - 2.0).abs() < 1e-9);
        assert!((w.at(2.0) - 3.0).abs() < 1e-9);
    }

    #[test]
    fn serde_roundtrip() {
        let c: Anim<f64> = Anim::Const(1.5);
        assert_eq!(serde_json::to_string(&c).unwrap(), "1.5");
        let mut k: Anim<[f32; 4]> = Anim::Const([1.0; 4]);
        k.set_key(0.5, [0.0, 0.5, 1.0, 1.0], Interp::Ease);
        let s = serde_json::to_string(&k).unwrap();
        let back: Anim<[f32; 4]> = serde_json::from_str(&s).unwrap();
        assert_eq!(back, k);
    }
}
