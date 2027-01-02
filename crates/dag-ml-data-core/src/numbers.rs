//! Numbers that several owners read without a copy, wherever they are in memory.
use std::fmt;
use std::ops::{Deref, Range};
use std::slice;
use std::sync::Arc;

/// An owner that lends its numbers: an array of a host language, a mapped file.
///
/// # Safety
///
/// Until the lender is dropped, and as long as it is not moved, `numbers` gives the same slice, at
/// the same address, and nothing changes the numbers of this slice.
pub unsafe trait Lender: Send + Sync {
    fn numbers(&self) -> &[f64];
}

#[derive(Clone)]
enum Owner {
    Vec(Arc<Vec<f64>>),
    /// Nobody reads the lender again: it is there to live as long as its numbers.
    Lent(#[allow(dead_code)] Arc<dyn Lender>),
}

/// Shared numbers, or a part of them. They belong to Rust, or to a [`Lender`]. A clone and a slice
/// point to the same numbers, and a change makes a copy when they have another reader.
#[derive(Clone)]
pub struct Numbers {
    owner: Owner,
    /// The first of the `len` numbers, which are in the memory of `owner`. Reading a cell does not
    /// ask the owner. For a `Vec`, the pointer comes from `as_mut_ptr`, so that it can also write.
    start: *const f64,
    len: usize,
}

// SAFETY: `start` points into `owner`, which can go to another thread: a `Vec` of numbers, or a
// `Lender`, which is `Send` and `Sync`. Nothing writes through a shared `Numbers`.
unsafe impl Send for Numbers {}
// SAFETY: as above.
unsafe impl Sync for Numbers {}

impl Numbers {
    /// The numbers of a lender, which lives until the last of its readers is dropped.
    pub fn lent(owner: impl Lender + 'static) -> Self {
        // The lender does not move any more once it is in its `Arc`.
        let owner = Arc::new(owner);
        let numbers = owner.numbers();
        let (start, len) = (numbers.as_ptr(), numbers.len());
        Self {
            owner: Owner::Lent(owner),
            start,
            len,
        }
    }

    /// A part of the numbers, without a copy. It keeps all of them in memory.
    pub fn slice(&self, at: Range<usize>) -> Self {
        let len = self[at.clone()].len();
        Self {
            owner: self.owner.clone(),
            // SAFETY: the line above panics unless `at.start <= at.end <= self.len`, so the result
            // is in the numbers, or just after the last one.
            start: unsafe { self.start.add(at.start) },
            len,
        }
    }

    /// The numbers, to change them. They are copied first when they are lent, or when another
    /// `Numbers` has the same owner.
    pub fn to_mut(&mut self) -> &mut [f64] {
        let alone = match &mut self.owner {
            Owner::Vec(values) => Arc::get_mut(values).is_some(),
            Owner::Lent(_) => false,
        };
        if !alone {
            *self = Self::from(self.to_vec());
        }
        // SAFETY: the owner is a `Vec`, in place and alive, and `start` can write to it. `self` is
        // its only reader and is borrowed until the slice is given back.
        unsafe { slice::from_raw_parts_mut(self.start.cast_mut(), self.len) }
    }

    /// The numbers as a `Vec`. They are not copied when they are the whole of a `Vec` that has no
    /// other reader.
    pub fn into_vec(self) -> Vec<f64> {
        let len = self.len;
        match self.owner {
            Owner::Vec(values) if values.len() == len => Arc::unwrap_or_clone(values),
            _ => self.to_vec(),
        }
    }
}

impl Deref for Numbers {
    type Target = [f64];
    fn deref(&self) -> &[f64] {
        // SAFETY: `start` comes from a slice or from a `Vec`, so it is aligned and never null, even
        // without numbers. The `len` numbers live as long as `owner`, which does not move them, and
        // they change only through `to_mut`, which asks for the only reader.
        unsafe { slice::from_raw_parts(self.start, self.len) }
    }
}

impl FromIterator<f64> for Numbers {
    fn from_iter<I: IntoIterator<Item = f64>>(numbers: I) -> Self {
        Vec::from_iter(numbers).into()
    }
}

impl From<Vec<f64>> for Numbers {
    fn from(mut values: Vec<f64>) -> Self {
        Self {
            start: values.as_mut_ptr(),
            len: values.len(),
            owner: Owner::Vec(Arc::new(values)),
        }
    }
}

impl Default for Numbers {
    fn default() -> Self {
        Self::from(Vec::new())
    }
}

impl AsRef<[f64]> for Numbers {
    fn as_ref(&self) -> &[f64] {
        self
    }
}

impl<'a> IntoIterator for &'a Numbers {
    type Item = &'a f64;
    type IntoIter = slice::Iter<'a, f64>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<T: AsRef<[f64]> + ?Sized> PartialEq<T> for Numbers {
    fn eq(&self, other: &T) -> bool {
        **self == *other.as_ref()
    }
}

impl fmt::Debug for Numbers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    use super::*;

    /// A lender that counts how often it is dropped.
    struct Page {
        numbers: Box<[f64]>,
        dropped: Arc<AtomicUsize>,
    }

    // SAFETY: the box does not move and nothing changes it.
    unsafe impl Lender for Page {
        fn numbers(&self) -> &[f64] {
            &self.numbers
        }
    }

    impl Drop for Page {
        fn drop(&mut self) {
            self.numbers.fill(f64::NAN);
            self.dropped.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn lent(numbers: &[f64]) -> (Numbers, Arc<AtomicUsize>) {
        let dropped = Arc::new(AtomicUsize::new(0));
        let page = Page {
            numbers: numbers.into(),
            dropped: Arc::clone(&dropped),
        };
        (Numbers::lent(page), dropped)
    }

    #[test]
    fn lent_numbers_live_as_long_as_their_last_user() {
        let (all, dropped) = lent(&[1.0, 2.0, 3.0]);
        let part = all.slice(1..3);
        drop(all);
        assert_eq!(dropped.load(Ordering::SeqCst), 0);
        let part = thread::spawn(move || {
            assert_eq!(part, [2.0, 3.0]);
            part.slice(1..2)
        });
        let part = part.join().unwrap();
        assert_eq!((&part[..], dropped.load(Ordering::SeqCst)), (&[3.0][..], 0));
        drop(part);
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_slice_points_to_the_same_numbers() {
        for all in [Numbers::from(vec![1.0, 2.0, 3.0]), lent(&[1.0, 2.0, 3.0]).0] {
            let part = all.slice(1..3);
            assert_eq!(part.as_ptr(), all[1..].as_ptr());
            assert_eq!(part.slice(1..2).as_ptr(), all[2..].as_ptr());
            assert_eq!(all.clone().as_ptr(), all.as_ptr());
            assert!(part.slice(2..2).is_empty());
        }
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn a_slice_of_a_slice_stays_inside_it() {
        Numbers::from(vec![1.0, 2.0, 3.0]).slice(0..2).slice(0..3);
    }

    #[test]
    fn a_change_copies_only_shared_or_lent_numbers() {
        let mut alone = Numbers::from(vec![1.0, 2.0, 3.0]);
        let place = alone.as_ptr();
        alone.to_mut()[0] = 9.0;
        assert_eq!((alone.as_ptr(), &alone[..]), (place, &[9.0, 2.0, 3.0][..]));

        let mut part = alone.slice(1..3);
        part.to_mut()[0] = 7.0;
        assert_eq!(
            (&alone[..], &part[..]),
            (&[9.0, 2.0, 3.0][..], &[7.0, 3.0][..])
        );
        assert_ne!(part.as_ptr(), alone[1..].as_ptr());

        // The last reader of a part of a `Vec` changes it in place.
        let mut part = alone.slice(1..3);
        drop(alone);
        let place = part.as_ptr();
        part.to_mut()[1] = 8.0;
        assert_eq!((part.as_ptr(), &part[..]), (place, &[2.0, 8.0][..]));

        let (mut page, dropped) = lent(&[1.0, 2.0]);
        page.to_mut()[1] = 5.0;
        assert_eq!(
            (&page[..], dropped.load(Ordering::SeqCst)),
            (&[1.0, 5.0][..], 1)
        );
    }

    #[test]
    fn a_vec_comes_back_without_a_copy_when_it_is_whole_and_alone() {
        let numbers = Numbers::from(vec![1.0, 2.0, 3.0]);
        let (place, other) = (numbers.as_ptr(), numbers.clone());
        let copied = numbers.into_vec();
        assert_eq!(copied, [1.0, 2.0, 3.0]);
        assert_ne!(copied.as_ptr(), place);
        assert_eq!(other.slice(1..3).into_vec(), [2.0, 3.0]);
        let whole = other.into_vec();
        assert_eq!(whole.as_ptr(), place);
        assert_eq!(lent(&[4.0]).0.into_vec(), [4.0]);
    }

    #[test]
    fn there_can_be_no_number() {
        for mut none in [Numbers::default(), lent(&[]).0] {
            assert!(none.is_empty() && none.to_mut().is_empty());
            assert!(none.slice(0..0).into_vec().is_empty());
        }
    }
}
