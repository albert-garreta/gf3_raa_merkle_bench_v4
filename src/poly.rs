use bytemuck::{Pod, Zeroable};

/// Polynomials over F_3 with degree <= 32 (33 coefficients).
///
/// Representation: two bitmasks over the 33 coefficient positions.
/// - `ones` has bit i set iff coeff(X^i) == 1
/// - `twos` has bit i set iff coeff(X^i) == 2
/// - coeff is 0 iff neither bit is set.
///
/// This makes addition mod 3 a handful of bitwise ops over whole 64-bit masks.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable, Eq, PartialEq, Debug)]
pub struct Poly {
    pub ones: u64,
    pub twos: u64,
}

impl Poly {
    /// Mask for the 33 relevant coefficient bits (0..=32).
    pub const MASK: u64 = (1u64 << 33) - 1;

    #[inline(always)]
    pub const fn zero() -> Self {
        Self { ones: 0, twos: 0 }
    }

    /// Create a polynomial whose coefficients are in {0,1} by interpreting the low 33 bits of `bits`
    /// as the indicator of coefficient==1.
    #[inline(always)]
    pub const fn from_binary_bits(bits: u64) -> Self {
        Self {
            ones: bits & Self::MASK,
            twos: 0,
        }
    }

    /// Addition in F_3[X] (coefficient-wise mod 3).
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        // a0/a1/a2 are disjoint masks for coeffs equal to 0/1/2.
        let a1 = self.ones;
        let a2 = self.twos;
        let b1 = other.ones;
        let b2 = other.twos;

        let a0 = !(a1 | a2) & Self::MASK;
        let b0 = !(b1 | b2) & Self::MASK;

        // Truth-table derived bit-parallel mod-3 addition.
        let c1 = (a0 & b1) | (a1 & b0) | (a2 & b2); // sum == 1
        let c2 = (a0 & b2) | (a2 & b0) | (a1 & b1); // sum == 2

        Self { ones: c1, twos: c2 }
    }

    #[inline(always)]
    pub fn add_assign(&mut self, other: Self) {
        *self = self.add(other);
    }
}
