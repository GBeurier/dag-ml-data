//! SHA-256 of typed contents: names, sizes and numbers, each written in one way.
//!
//! The bytes do not depend on the machine: every number is little-endian. They cannot be read in
//! two ways: a text starts with its length, so `["ab", "c"]` is not `["a", "bc"]`. They go to the
//! hash by pieces, never as one copy of the content.
//!
//! Who hashes something chooses its domain and the order of its parts.

use sha2::{Digest, Sha256};

/// Small writes are joined up to this number of bytes before they go to SHA-256. It is a multiple
/// of 8 and does not change the result.
const SCRATCH_CAPACITY: usize = 8 * 1024;

/// Every NaN is hashed as this one.
const NAN: u64 = 0x7ff8_0000_0000_0000;

/// Receives the parts of a content, in order.
pub struct ContentHasher {
    hasher: Sha256,
    scratch: Vec<u8>,
}

/// The SHA-256 of a content. `domain` says what it is, so that two kinds of content never have the
/// same bytes.
pub fn digest(domain: &str, parts: impl FnOnce(&mut ContentHasher)) -> [u8; 32] {
    let mut hasher = ContentHasher::new(b"");
    hasher.text(domain);
    parts(&mut hasher);
    hasher.finish()
}

impl ContentHasher {
    /// `domain` is written as it is, without its length.
    pub(crate) fn new(domain: &[u8]) -> Self {
        let mut hasher = Self {
            hasher: Sha256::new(),
            scratch: Vec::with_capacity(SCRATCH_CAPACITY),
        };
        hasher.bytes(domain);
        hasher
    }

    /// Bytes as they are, without their length.
    pub fn bytes(&mut self, bytes: &[u8]) {
        if self.scratch.len() + bytes.len() > SCRATCH_CAPACITY {
            self.flush();
        }
        if bytes.len() >= SCRATCH_CAPACITY {
            self.hasher.update(bytes);
        } else {
            self.scratch.extend_from_slice(bytes);
        }
    }

    fn flush(&mut self) {
        self.hasher.update(&self.scratch);
        self.scratch.clear();
    }

    pub fn u64(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }

    pub fn u32(&mut self, value: u32) {
        self.bytes(&value.to_le_bytes());
    }

    /// A length, as a `u64`.
    pub fn count(&mut self, count: usize) {
        self.u64(count as u64);
    }

    /// A number: minus zero is zero, and there is one NaN.
    pub fn f64(&mut self, value: f64) {
        self.numbers(&[value]);
    }

    /// The same bytes as [`ContentHasher::f64`] of each number, without their count.
    pub fn numbers(&mut self, mut values: &[f64]) {
        while !values.is_empty() {
            let used = self.scratch.len();
            let room = (SCRATCH_CAPACITY - used) / 8;
            if room == 0 {
                self.flush();
                continue;
            }
            let (now, later) = values.split_at(room.min(values.len()));
            self.scratch.resize(used + now.len() * 8, 0);
            for (cell, value) in self.scratch[used..].chunks_exact_mut(8).zip(now) {
                let bits = match value.is_nan() {
                    true => NAN,
                    false => (value + 0.0).to_bits(),
                };
                cell.copy_from_slice(&bits.to_le_bytes());
            }
            values = later;
        }
    }

    /// The length of the text in bytes, then the text.
    pub fn text(&mut self, text: &str) {
        self.count(text.len());
        self.bytes(text.as_bytes());
    }

    /// The count of the texts, then each one.
    pub fn texts<'a>(&mut self, texts: impl ExactSizeIterator<Item = &'a str>) {
        self.count(texts.len());
        for text in texts {
            self.text(text);
        }
    }

    /// A byte 0 when there is no value. Else a byte 1, then what `write` says of the value.
    pub fn opt<T>(&mut self, value: Option<T>, write: impl FnOnce(&mut Self, T)) {
        self.bytes(&[u8::from(value.is_some())]);
        if let Some(value) = value {
            write(self, value);
        }
    }

    /// A cell of a feature buffer: a byte 1 and the bits of the number, or a byte 0 and 8 zeros.
    pub(crate) fn cell(&mut self, cell: Option<f64>) {
        let mut framed = [0; 9];
        if let Some(value) = cell {
            framed[0] = 1;
            framed[1..].copy_from_slice(&value.to_le_bytes());
        }
        self.bytes(&framed);
    }

    fn finish(mut self) -> [u8; 32] {
        self.flush();
        self.hasher.finalize().into()
    }

    /// The digest as 64 lowercase hexadecimal digits.
    pub(crate) fn finish_hex(self) -> String {
        let digits = self.finish().map(|byte| format!("{byte:02x}"));
        digits.concat()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_digest_is_64_lowercase_hex() {
        let hex = ContentHasher::new(b"domain\0").finish_hex();
        assert_eq!(hex.len(), 64);
        assert!(hex
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
    }

    #[test]
    fn streaming_matches_a_single_update_over_the_same_bytes() {
        // The scratch buffer must not change the digest vs. one contiguous
        // update over the identical preimage bytes. Build the preimage by hand.
        let mut expected = Vec::new();
        expected.extend_from_slice(b"domain\0");
        expected.extend_from_slice(&3u64.to_le_bytes()); // "abc".len()
        expected.extend_from_slice(b"abc");
        expected.extend_from_slice(&42u64.to_le_bytes());
        // present 1.5
        expected.push(1);
        expected.extend_from_slice(&1.5f64.to_le_bytes());
        // masked
        expected.push(0);
        expected.extend_from_slice(&0.0f64.to_le_bytes());
        let expected_hex = {
            let digest = Sha256::digest(&expected);
            let mut out = String::new();
            for byte in digest {
                use std::fmt::Write;
                write!(&mut out, "{byte:02x}").unwrap();
            }
            out
        };

        let mut hasher = ContentHasher::new(b"domain\0");
        hasher.text("abc");
        hasher.u64(42);
        hasher.cell(Some(1.5));
        hasher.cell(None);
        assert_eq!(hasher.finish_hex(), expected_hex);
    }

    #[test]
    fn large_bytes_bypass_scratch_without_changing_digest() {
        // A payload larger than the scratch capacity is fed straight through;
        // it must hash identically to the same bytes split across two writes.
        let big = vec![0xABu8; SCRATCH_CAPACITY * 2 + 7];
        let mut one = ContentHasher::new(b"d");
        one.bytes(&big);
        let mut two = ContentHasher::new(b"d");
        two.bytes(&big[..5]);
        two.bytes(&big[5..]);
        assert_eq!(one.finish_hex(), two.finish_hex());
    }

    #[test]
    fn masked_cell_differs_from_zero_cell() {
        let mut masked = ContentHasher::new(b"d");
        masked.cell(None);
        let mut zero = ContentHasher::new(b"d");
        zero.cell(Some(0.0));
        assert_ne!(masked.finish_hex(), zero.finish_hex());
    }

    #[test]
    fn string_framing_prevents_concatenation_collision() {
        let mut ab_c = ContentHasher::new(b"d");
        ab_c.text("ab");
        ab_c.text("c");
        let mut a_bc = ContentHasher::new(b"d");
        a_bc.text("a");
        a_bc.text("bc");
        assert_ne!(ab_c.finish_hex(), a_bc.finish_hex());
    }

    #[test]
    fn collection_count_prefix_prevents_boundary_collision() {
        // The element-count prefix means an element cannot migrate between two
        // adjacent collections without changing the digest: ["a"] then ["b"]
        // must differ from ["a","b"] then [].
        let mut split = ContentHasher::new(b"d");
        split.texts(["a"].into_iter());
        split.texts(["b"].into_iter());
        let mut merged = ContentHasher::new(b"d");
        merged.texts(["a", "b"].into_iter());
        merged.texts(std::iter::empty::<&str>());
        assert_ne!(split.finish_hex(), merged.finish_hex());
    }

    #[test]
    fn collection_order_changes_digest() {
        let mut forward = ContentHasher::new(b"d");
        forward.texts(["a", "b"].into_iter());
        let mut reversed = ContentHasher::new(b"d");
        reversed.texts(["b", "a"].into_iter());
        assert_ne!(forward.finish_hex(), reversed.finish_hex());
    }

    /// The pieces of a digest, as any language writes them.
    fn bytes_of(pieces: &[&[u8]]) -> [u8; 32] {
        Sha256::digest(pieces.concat()).into()
    }

    #[test]
    fn a_digest_has_the_bytes_of_its_pieces() {
        let found = digest("d.1", |hash| {
            hash.u64(2);
            hash.u32(u32::MAX);
            hash.f64(2.5);
            hash.text("Crête");
            hash.opt(None::<&str>, ContentHasher::text);
            hash.opt(Some("nm"), ContentHasher::text);
            hash.bytes(&[7]);
        });
        let expected = bytes_of(&[
            &3_u64.to_le_bytes(),
            b"d.1",
            &2_u64.to_le_bytes(),
            &[255; 4],
            &2.5_f64.to_le_bytes(),
            &6_u64.to_le_bytes(),
            "Crête".as_bytes(),
            &[0],
            &[1],
            &2_u64.to_le_bytes(),
            b"nm",
            &[7],
        ]);
        assert_eq!(found, expected);
    }

    #[test]
    fn a_block_of_numbers_has_the_digest_of_the_other_languages() {
        let found = digest("nirs4all.numbers.1", |hash| {
            hash.u64(2);
            hash.u64(2);
            hash.numbers(&[1.0, -0.0, -f64::NAN, 2.5]);
        });
        let found: String = found.map(|byte| format!("{byte:02x}")).concat();
        assert_eq!(
            found,
            "085c74d85dbf4d97131af080b86fd1fd7d3a31f7d99d1e8d4a9988dfb9389c3d"
        );
    }

    #[test]
    fn numbers_in_any_pieces_have_one_digest() {
        let values: Vec<f64> = (0..3 * SCRATCH_CAPACITY / 8 + 5)
            .map(|place| match place % 7 {
                0 => -0.0,
                1 => f64::from_bits(0x7ff0_0000_0000_0001),
                _ => place as f64 / 3.0,
            })
            .collect();
        let cells: Vec<u8> = values
            .iter()
            .flat_map(|value| match value {
                value if value.is_nan() => [0, 0, 0, 0, 0, 0, 0xf8, 0x7f],
                value if *value == 0.0 => [0; 8],
                value => value.to_le_bytes(),
            })
            .collect();
        // The byte before the numbers leaves room for a part of a cell in the scratch.
        let expected = bytes_of(&[&1_u64.to_le_bytes(), b"d", &[9], &cells]);
        for size in [1, 3, 1000, values.len()] {
            let found = digest("d", |hash| {
                hash.bytes(&[9]);
                for part in values.chunks(size) {
                    hash.numbers(part);
                }
            });
            assert_eq!(found, expected);
        }
    }
}
