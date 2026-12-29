//! SEANet's and the trunk's activations, from arithmetic ops alone.
//!
//! The Neural Engine approximates `elu` and `silu`, and badly near zero: on speech what followed
//! them was off by 13% and 6%. Each is `max(x, 0)` minus a smooth tail of `|x|`, written here as a
//! ratio of polynomials without a negative coefficient. Nothing cancels in them, so they hold in
//! fp16, and the tail keeps its relative accuracy down to zero.

use crate::mil::{Builder, Var};

/// `t * p(u) / q(u)`, where `t` is at most `end` and `u = t / end`. Coefficients come in
/// increasing order.
struct Tail {
    end: f32,
    p: &'static [f32],
    q: &'static [f32],
    /// Raise `q` to the fourth power, for a tail that decays exponentially.
    fourth: bool,
}

/// `1 - exp(-t)`.
const ELU: Tail = Tail {
    end: 10.0,
    p: &[1.0, 1.44138, 3.78772],
    q: &[1.0, 6.46069, 18.7459, 36.0757],
    fourth: false,
};
/// `t / (1 + exp(t))`.
const SILU: Tail = Tail {
    end: 10.0,
    p: &[],
    q: &[1.189207, 1.466502, 5.125678, 1.689638, 0.0, 2.618814],
    fourth: true,
};

fn polynomial(b: &mut Builder, u: &Var, coefficients: &[f32]) -> Var {
    let sh = &u.shape;
    let (last, rest) = coefficients.split_last().expect("a polynomial without coefficients");
    let mut y = b.scalar_f32(*last);
    for &c in rest.iter().rev() {
        y = b.mul(u, &y, sh);
        if c != 0.0 {
            let c = b.scalar_f32(c);
            y = b.add(&y, &c, sh);
        }
    }
    y
}

/// `max(x, 0)` minus the tail of `t`, which is not negative.
fn less_tail(b: &mut Builder, x: &Var, t: &Var, tail: &Tail) -> Var {
    let sh = &x.shape;
    let end = b.scalar_f32(tail.end);
    let t = b.minimum(t, &end, sh);
    let scale = b.scalar_f32(1.0 / tail.end);
    let u = b.mul(&t, &scale, sh);
    let mut q = polynomial(b, &u, tail.q);
    if tail.fourth {
        q = b.mul(&q, &q, sh);
        q = b.mul(&q, &q, sh);
    }
    let mut t = t;
    if !tail.p.is_empty() {
        let p = polynomial(b, &u, tail.p);
        t = b.mul(&t, &p, sh);
    }
    let t = b.div(&t, &q, sh);
    let zero = b.scalar_f32(0.0);
    let x = b.maximum(x, &zero, sh);
    b.sub(&x, &t, sh)
}

/// ELU with an alpha of 1.
pub fn elu(b: &mut Builder, x: &Var) -> Var {
    let (zero, minus) = (b.scalar_f32(0.0), b.neg(x));
    let t = b.maximum(&minus, &zero, &x.shape);
    less_tail(b, x, &t, &ELU)
}

pub fn silu(b: &mut Builder, x: &Var) -> Var {
    let t = b.unary("abs", x);
    less_tail(b, x, &t, &SILU)
}
