//! Values that the steps of a run share without a copy: a checked object, a list of names and a
//! matrix. Their JSON is that of the plain value.
use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;
use std::ops::{Deref, DerefMut, Index, IndexMut, Range};
use std::sync::{Arc, OnceLock};

use serde::de::{DeserializeOwned, Error as _};
use serde::ser::SerializeSeq;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::numbers::Numbers;

/// A value that can check itself, and that has a fingerprint.
pub trait Check {
    type Error;
    fn check(&self) -> std::result::Result<(), Self::Error>;
    fn compute_fingerprint(&self) -> std::result::Result<String, Self::Error>;
}

#[derive(Debug, Default)]
struct Kept<T> {
    value: T,
    checked: OnceLock<()>,
    fingerprint: OnceLock<String>,
}

impl<T: Clone> Clone for Kept<T> {
    fn clone(&self) -> Self {
        Self::new(self.value.clone())
    }
}

impl<T> Kept<T> {
    fn new(value: T) -> Self {
        Self {
            value,
            checked: OnceLock::new(),
            fingerprint: OnceLock::new(),
        }
    }
}

/// A value that several owners read. It is checked once and signed once: a change makes a copy
/// when the value has another owner, and forgets both answers.
#[derive(Debug, Default)]
pub struct Shared<T>(Arc<Kept<T>>);

impl<T: Check> Shared<T> {
    pub fn validate(&self) -> std::result::Result<(), T::Error> {
        if self.0.checked.get().is_none() {
            self.0.value.check()?;
            let _ = self.0.checked.set(());
        }
        Ok(())
    }

    /// The fingerprint of the checked value.
    pub fn fingerprint(&self) -> std::result::Result<String, T::Error> {
        if let Some(known) = self.0.fingerprint.get() {
            return Ok(known.clone());
        }
        self.validate()?;
        let made = self.0.value.compute_fingerprint()?;
        Ok(self.0.fingerprint.get_or_init(|| made).clone())
    }
}

impl<T> Shared<T> {
    /// Whether both are the same object, and not only equal ones.
    pub fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl<T: Clone> Shared<T> {
    pub fn into_value(self) -> T {
        Arc::unwrap_or_clone(self.0).value
    }
}

impl<T> Clone for Shared<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T> From<T> for Shared<T> {
    fn from(value: T) -> Self {
        Self(Arc::new(Kept::new(value)))
    }
}

impl<T> Deref for Shared<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0.value
    }
}

impl<T: Clone> DerefMut for Shared<T> {
    fn deref_mut(&mut self) -> &mut T {
        let kept = Arc::make_mut(&mut self.0);
        kept.checked = OnceLock::new();
        kept.fingerprint = OnceLock::new();
        &mut kept.value
    }
}

impl<T: PartialEq> PartialEq for Shared<T> {
    fn eq(&self, other: &Self) -> bool {
        self.same(other) || **self == **other
    }
}

impl<T: Eq> Eq for Shared<T> {}

impl<T: PartialEq> PartialEq<T> for Shared<T> {
    fn eq(&self, other: &T) -> bool {
        **self == *other
    }
}

impl<T: Serialize> Serialize for Shared<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        (**self).serialize(serializer)
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Shared<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        T::deserialize(deserializer).map(Self::from)
    }
}

/// What a list of names holds.
pub trait Name: Clone + Eq + Hash + Ord + fmt::Debug {}
impl<T: Clone + Eq + Hash + Ord + fmt::Debug> Name for T {}

/// Names in a fixed order. The lists of a run point to the same table.
#[derive(Debug)]
pub struct NameTable<T> {
    names: Vec<T>,
    rows: OnceLock<HashMap<T, u32>>,
}

impl<T: Name> NameTable<T> {
    fn rows(&self) -> &HashMap<T, u32> {
        self.rows.get_or_init(|| {
            let mut rows = HashMap::with_capacity(self.names.len());
            for (row, name) in (0..).zip(&self.names) {
                rows.entry(name.clone()).or_insert(row);
            }
            rows
        })
    }

    /// The first row of `name`.
    pub fn row(&self, name: &T) -> Option<u32> {
        self.rows().get(name).copied()
    }

    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    fn is_unique(&self) -> bool {
        self.rows().len() == self.names.len()
    }
}

#[derive(Clone, Debug)]
enum Rows {
    Range(Range<u32>),
    At(Arc<[u32]>),
}

/// A list of names: rows of a table that it shares with other lists.
#[derive(Debug)]
pub struct NameList<T> {
    table: Arc<NameTable<T>>,
    rows: Rows,
}

impl<T> Clone for NameList<T> {
    fn clone(&self) -> Self {
        Self {
            table: Arc::clone(&self.table),
            rows: self.rows.clone(),
        }
    }
}

impl<T: Name> NameList<T> {
    pub fn len(&self) -> usize {
        match &self.rows {
            Rows::Range(rows) => rows.len(),
            Rows::At(rows) => rows.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn table(&self) -> &NameTable<T> {
        &self.table
    }

    /// The row in the table of the name at `place`.
    pub fn row(&self, place: usize) -> u32 {
        match &self.rows {
            Rows::Range(rows) => rows.start + place as u32,
            Rows::At(rows) => rows[place],
        }
    }

    /// The rows in the table, in the order of the list.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = u32> + DoubleEndedIterator + '_ {
        (0..self.len()).map(|place| self.row(place))
    }

    pub fn get(&self, place: usize) -> Option<&T> {
        (place < self.len()).then(|| &self[place])
    }

    pub fn first(&self) -> Option<&T> {
        self.get(0)
    }

    pub fn iter(&self) -> Names<'_, T> {
        Names {
            list: self,
            places: 0..self.len(),
        }
    }

    pub fn to_vec(&self) -> Vec<T> {
        self.iter().cloned().collect()
    }

    /// Whether both lists point to the same table, so that equal rows are equal names.
    pub fn same_table(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.table, &other.table)
    }

    /// The names at these places, on the same table.
    pub fn at(&self, places: impl IntoIterator<Item = usize>) -> Self {
        let rows = places.into_iter().map(|place| self.row(place));
        Self {
            rows: Rows::At(rows.collect()),
            table: Arc::clone(&self.table),
        }
    }

    /// The names that `keep` accepts, on the same table.
    pub fn filter(&self, mut keep: impl FnMut(&T) -> bool) -> Self {
        self.at((0..self.len()).filter(|place| keep(&self[*place])))
    }

    /// The same names on the table of `other`, or as they are when it lacks one of them.
    pub fn on_table_of(&self, other: &Self) -> Self {
        if self.same_table(other) || !other.table.is_unique() {
            return self.clone();
        }
        let rows = self.iter().map(|name| other.table.row(name));
        match rows.collect::<Option<Arc<[u32]>>>() {
            Some(rows) => Self {
                table: Arc::clone(&other.table),
                rows: Rows::At(rows),
            },
            None => self.clone(),
        }
    }

    /// The first name that the list holds twice.
    pub fn repeated(&self) -> Option<&T> {
        let whole = matches!(&self.rows, Rows::Range(_));
        if whole && self.table.is_unique() {
            return None;
        }
        let mut seen = NameSet::new(self);
        self.iter().zip(self.rows()).find_map(|(name, row)| {
            let fresh = match self.table.is_unique() {
                true => seen.insert_row(row),
                false => seen.insert(name),
            };
            (!fresh).then_some(name)
        })
    }

    /// The names of the list, to ask whether it has one.
    pub fn set(&self) -> NameSet<'_, T> {
        let mut set = NameSet::new(self);
        let unique = self.table.is_unique();
        for (name, row) in self.iter().zip(self.rows()) {
            match unique {
                true => set.insert_row(row),
                false => set.insert(name),
            };
        }
        set
    }
}

/// Some names of one table.
#[derive(Clone, Debug)]
pub struct NameSet<'a, T> {
    table: &'a Arc<NameTable<T>>,
    has: Vec<bool>,
    count: usize,
}

impl<'a, T: Name> NameSet<'a, T> {
    /// An empty set on the table of `list`.
    pub fn new(list: &'a NameList<T>) -> Self {
        Self {
            table: &list.table,
            has: vec![false; list.table.len()],
            count: 0,
        }
    }

    fn insert_row(&mut self, row: u32) -> bool {
        let fresh = !std::mem::replace(&mut self.has[row as usize], true);
        self.count += usize::from(fresh);
        fresh
    }

    /// False when the set has `name` already, or when the table does not know it.
    pub fn insert(&mut self, name: &T) -> bool {
        self.table.row(name).is_some_and(|row| self.insert_row(row))
    }

    pub fn contains(&self, name: &T) -> bool {
        self.table
            .row(name)
            .is_some_and(|row| self.has[row as usize])
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The first name of `list` that the set lacks.
    pub fn lacks<'b>(&self, list: &'b NameList<T>) -> Option<&'b T> {
        if Arc::ptr_eq(self.table, &list.table) && list.table.is_unique() {
            let place = list.rows().position(|row| !self.has[row as usize]);
            return place.map(|place| &list[place]);
        }
        list.iter().find(|name| !self.contains(name))
    }

    /// The first name of `list` that the set has.
    pub fn shares<'b>(&self, list: &'b NameList<T>) -> Option<&'b T> {
        if Arc::ptr_eq(self.table, &list.table) && list.table.is_unique() {
            let place = list.rows().position(|row| self.has[row as usize]);
            return place.map(|place| &list[place]);
        }
        list.iter().find(|name| self.contains(name))
    }
}

impl<T> Default for NameList<T> {
    fn default() -> Self {
        Self::from(Vec::new())
    }
}

impl<T> From<Vec<T>> for NameList<T> {
    fn from(names: Vec<T>) -> Self {
        let count = u32::try_from(names.len()).expect("a list of names has less than 2^32 rows");
        Self {
            table: Arc::new(NameTable {
                names,
                rows: OnceLock::new(),
            }),
            rows: Rows::Range(0..count),
        }
    }
}

impl<T> FromIterator<T> for NameList<T> {
    fn from_iter<I: IntoIterator<Item = T>>(names: I) -> Self {
        Self::from(names.into_iter().collect::<Vec<_>>())
    }
}

impl<T: Name> Index<usize> for NameList<T> {
    type Output = T;
    fn index(&self, place: usize) -> &T {
        &self.table.names[self.row(place) as usize]
    }
}

impl<T: Name> PartialEq for NameList<T> {
    fn eq(&self, other: &Self) -> bool {
        if self.len() != other.len() {
            return false;
        }
        let same = self.same_table(other) && self.rows().eq(other.rows());
        same || self.iter().eq(other.iter())
    }
}

impl<T: Name> Eq for NameList<T> {}

impl<T: Name> PartialEq<Vec<T>> for NameList<T> {
    fn eq(&self, other: &Vec<T>) -> bool {
        self.iter().eq(other)
    }
}

impl<T: Name> PartialEq<NameList<T>> for Vec<T> {
    fn eq(&self, other: &NameList<T>) -> bool {
        other == self
    }
}

/// The names of a list, in order.
#[derive(Clone, Debug)]
pub struct Names<'a, T> {
    list: &'a NameList<T>,
    places: Range<usize>,
}

impl<'a, T: Name> Iterator for Names<'a, T> {
    type Item = &'a T;
    fn next(&mut self) -> Option<&'a T> {
        self.places.next().map(|place| &self.list[place])
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.places.size_hint()
    }
}

impl<T: Name> DoubleEndedIterator for Names<'_, T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.places.next_back().map(|place| &self.list[place])
    }
}

impl<T: Name> ExactSizeIterator for Names<'_, T> {}

impl<'a, T: Name> IntoIterator for &'a NameList<T> {
    type Item = &'a T;
    type IntoIter = Names<'a, T>;
    fn into_iter(self) -> Names<'a, T> {
        self.iter()
    }
}

impl<T: Name + Serialize> Serialize for NameList<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_seq(self)
    }
}

impl<'de, T: DeserializeOwned> Deserialize<'de> for NameList<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        Vec::deserialize(deserializer).map(Self::from)
    }
}

/// Rows of numbers in one block, row after row. A copy shares the block.
#[derive(Clone, Default)]
pub struct Matrix {
    values: Numbers,
    rows: usize,
    width: usize,
}

impl Matrix {
    /// `values` holds `rows` rows of the same width, one after the other.
    pub fn new(values: Vec<f64>, rows: usize) -> Option<Self> {
        Self::from_numbers(values.into(), rows)
    }

    /// As [`Matrix::new`], with numbers that other owners can read too.
    pub fn from_numbers(values: Numbers, rows: usize) -> Option<Self> {
        let width = values.len().checked_div(rows).unwrap_or(0);
        (width * rows == values.len()).then_some(Self {
            values,
            rows,
            width,
        })
    }

    /// The rows one by one. None when they have other widths.
    pub fn from_rows<R: AsRef<[f64]>>(rows: impl IntoIterator<Item = R>) -> Option<Self> {
        let (mut values, mut count, mut width) = (Vec::new(), 0, 0);
        for row in rows {
            let row = row.as_ref();
            if count > 0 && row.len() != width {
                return None;
            }
            width = row.len();
            count += 1;
            values.extend_from_slice(row);
        }
        Some(Self {
            values: values.into(),
            rows: count,
            width,
        })
    }

    pub fn len(&self) -> usize {
        self.rows
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    pub fn width(&self) -> usize {
        self.width
    }

    /// All the numbers, row after row.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    pub fn values_mut(&mut self) -> &mut [f64] {
        self.values.to_mut()
    }

    pub fn row_mut(&mut self, row: usize) -> &mut [f64] {
        let start = row * self.width;
        let width = self.width;
        &mut self.values_mut()[start..start + width]
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &[f64]> + DoubleEndedIterator + Clone {
        (0..self.rows).map(|row| &self[row])
    }

    pub fn iter_mut(&mut self) -> impl ExactSizeIterator<Item = &mut [f64]> {
        let width = self.width.max(1);
        self.values_mut().chunks_exact_mut(width)
    }

    pub fn first(&self) -> Option<&[f64]> {
        (self.rows > 0).then(|| &self[0])
    }

    /// Add a row at the end. It has the width of the others.
    pub fn push(&mut self, row: impl AsRef<[f64]>) {
        let row = row.as_ref();
        assert!(self.rows == 0 || row.len() == self.width);
        let mut values = std::mem::take(&mut self.values).into_vec();
        values.extend_from_slice(row);
        self.values = values.into();
        self.width = row.len();
        self.rows += 1;
    }

    /// These rows, in this order.
    pub fn at(&self, rows: impl IntoIterator<Item = usize>) -> Self {
        let (mut values, mut count) = (Vec::new(), 0);
        for row in rows {
            values.extend_from_slice(&self[row]);
            count += 1;
        }
        Self {
            values: values.into(),
            rows: count,
            width: self.width,
        }
    }

    /// The rows of this range, without a copy.
    pub fn slice(&self, rows: Range<usize>) -> Self {
        assert!(rows.start <= rows.end && rows.end <= self.rows);
        Self {
            values: self
                .values
                .slice(rows.start * self.width..rows.end * self.width),
            rows: rows.len(),
            width: self.width,
        }
    }

    /// All the numbers, row after row, to share them without a copy.
    pub fn into_numbers(self) -> Numbers {
        self.values
    }

    /// All the numbers, row after row. See [`Numbers::into_vec`] for when they are not copied.
    pub fn into_vec(self) -> Vec<f64> {
        self.values.into_vec()
    }

    pub fn to_rows(&self) -> Vec<Vec<f64>> {
        self.iter().map(<[f64]>::to_vec).collect()
    }
}

impl Index<usize> for Matrix {
    type Output = [f64];
    fn index(&self, row: usize) -> &[f64] {
        &self.values[row * self.width..(row + 1) * self.width]
    }
}

impl IndexMut<usize> for Matrix {
    fn index_mut(&mut self, row: usize) -> &mut [f64] {
        self.row_mut(row)
    }
}

/// The rows of a matrix, one after the other.
pub struct MatrixRows<'a> {
    matrix: &'a Matrix,
    rows: Range<usize>,
}

impl<'a> Iterator for MatrixRows<'a> {
    type Item = &'a [f64];
    fn next(&mut self) -> Option<&'a [f64]> {
        self.rows.next().map(|row| &self.matrix[row])
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.rows.size_hint()
    }
}

impl ExactSizeIterator for MatrixRows<'_> {}

impl<'a> IntoIterator for &'a Matrix {
    type Item = &'a [f64];
    type IntoIter = MatrixRows<'a>;
    fn into_iter(self) -> MatrixRows<'a> {
        MatrixRows {
            matrix: self,
            rows: 0..self.rows,
        }
    }
}

/// For rows that are known to have one width. [`Matrix::from_rows`] tells whether they do.
impl<R: AsRef<[f64]>> FromIterator<R> for Matrix {
    fn from_iter<I: IntoIterator<Item = R>>(rows: I) -> Self {
        Self::from_rows(rows).expect("the rows of a matrix have one width")
    }
}

/// For rows that are known to have one width. [`Matrix::from_rows`] tells whether they do.
impl From<Vec<Vec<f64>>> for Matrix {
    fn from(rows: Vec<Vec<f64>>) -> Self {
        rows.iter().collect()
    }
}

impl fmt::Debug for Matrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl PartialEq for Matrix {
    fn eq(&self, other: &Self) -> bool {
        (self.rows, self.width) == (other.rows, other.width) && self.values == other.values
    }
}

impl<R: AsRef<[f64]>> PartialEq<Vec<R>> for Matrix {
    fn eq(&self, other: &Vec<R>) -> bool {
        self.iter().eq(other.iter().map(AsRef::as_ref))
    }
}

impl<R: AsRef<[f64]>, const N: usize> PartialEq<[R; N]> for Matrix {
    fn eq(&self, other: &[R; N]) -> bool {
        self.iter().eq(other.iter().map(AsRef::as_ref))
    }
}

impl Serialize for Matrix {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut rows = serializer.serialize_seq(Some(self.rows))?;
        for row in self.iter() {
            rows.serialize_element(row)?;
        }
        rows.end()
    }
}

impl<'de> Deserialize<'de> for Matrix {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct Rows;
        impl<'de> serde::de::Visitor<'de> for Rows {
            type Value = Matrix;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("rows of numbers with one width")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Matrix, A::Error> {
                let (mut values, mut rows, mut width) = (Vec::new(), 0, 0);
                while let Some(row) = seq.next_element::<Vec<f64>>()? {
                    if rows > 0 && row.len() != width {
                        return Err(A::Error::custom("rows of numbers have other widths"));
                    }
                    width = row.len();
                    rows += 1;
                    values.extend(row);
                }
                Ok(Matrix {
                    values: values.into(),
                    rows,
                    width,
                })
            }
        }
        deserializer.deserialize_seq(Rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(names: &[&str]) -> NameList<String> {
        names.iter().map(|name| name.to_string()).collect()
    }

    #[test]
    fn a_shared_value_is_checked_again_only_after_a_change() {
        thread_local!(static CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });
        #[derive(Clone, Debug, PartialEq)]
        struct Even {
            number: u32,
        }
        impl Check for Even {
            type Error = String;
            fn check(&self) -> std::result::Result<(), String> {
                CHECKS.set(CHECKS.get() + 1);
                self.number
                    .is_multiple_of(2)
                    .then_some(())
                    .ok_or("odd".into())
            }
            fn compute_fingerprint(&self) -> std::result::Result<String, String> {
                Ok(self.number.to_string())
            }
        }
        let first = Shared::from(Even { number: 2 });
        let mut other = first.clone();
        for value in [&first, &other, &first] {
            value.validate().unwrap();
            assert_eq!(value.fingerprint().unwrap(), "2");
        }
        assert_eq!(CHECKS.get(), 1);
        other.number = 3;
        assert_eq!((first.number, other.same(&first)), (2, false));
        assert_eq!(other.fingerprint(), Err("odd".into()));
        other.number = 4;
        assert_eq!(other.fingerprint().unwrap(), "4");
        assert_eq!(
            (first.fingerprint().unwrap().as_str(), CHECKS.get()),
            ("2", 3)
        );
    }

    #[test]
    fn lists_of_one_table_and_lists_with_their_own_give_the_same_answers() {
        let all = list(&["a", "b", "c", "d"]);
        let part = all.at([3, 1]);
        let alone = list(&["d", "b"]);
        assert!(part.same_table(&all) && !alone.same_table(&all));
        assert_eq!(part, alone);
        assert_eq!(part, vec!["d".to_string(), "b".into()]);
        assert!(alone.on_table_of(&all).same_table(&all));
        assert_eq!(alone.on_table_of(&all), alone);
        assert!(!list(&["d", "e"]).on_table_of(&all).same_table(&all));
        for one in [&part, &alone] {
            let set = one.set();
            assert_eq!((set.len(), set.contains(&"b".into())), (2, true));
            assert!(!set.contains(&"a".into()) && !set.contains(&"z".into()));
            for other in [all.clone(), list(&["a", "b", "c", "d"])] {
                assert_eq!(set.lacks(&other).unwrap(), "a");
                assert_eq!(set.shares(&other).unwrap(), "b");
            }
            assert_eq!(set.lacks(&part).or(set.lacks(&alone)), None);
        }
        let json = serde_json::to_string(&part).unwrap();
        assert_eq!(json, r#"["d","b"]"#);
        assert_eq!(
            serde_json::from_str::<NameList<String>>(&json).unwrap(),
            part
        );
        assert_eq!(all.filter(|name| name > &"b".into()), list(&["c", "d"]));
    }

    #[test]
    fn a_name_that_a_list_holds_twice_is_found_on_any_table() {
        let all = list(&["a", "b", "c"]);
        assert_eq!(all.repeated(), None);
        assert_eq!(all.at([0, 2, 0]).repeated().unwrap(), "a");
        let twice = list(&["a", "b", "a", "c"]);
        assert_eq!(twice.repeated().unwrap(), "a");
        assert_eq!(twice.at([1, 2, 3]).repeated(), None);
        assert_eq!(twice.at([2, 0]).repeated().unwrap(), "a");
        assert_eq!(twice.set().len(), 3);
    }

    #[test]
    fn a_matrix_keeps_the_json_of_its_rows() {
        let rows = vec![vec![1.0, 2.5], vec![3.0, -4.0], vec![0.0, 6.0]];
        let matrix = Matrix::from_rows(&rows).unwrap();
        assert_eq!((matrix.len(), matrix.width()), (3, 2));
        assert_eq!(
            (&matrix[1], &matrix),
            (&[3.0, -4.0][..], &matrix.at([0, 1, 2]))
        );
        assert_eq!((matrix.to_rows(), matrix == rows), (rows.clone(), true));
        let json = serde_json::to_string(&matrix).unwrap();
        assert_eq!(json, serde_json::to_string(&rows).unwrap());
        assert_eq!(serde_json::from_str::<Matrix>(&json).unwrap(), matrix);
        assert!(serde_json::from_str::<Matrix>("[[1.0],[1.0,2.0]]").is_err());
        assert!(Matrix::from_rows([vec![1.0], vec![]]).is_none());
        assert!(Matrix::new(vec![1.0; 5], 2).is_none());
        assert!(Matrix::new(Vec::new(), 0).unwrap().is_empty());
        let mut changed = matrix.clone();
        changed.row_mut(2)[0] = 9.0;
        assert_eq!((matrix[2][0], changed[2][0]), (0.0, 9.0));
    }

    #[test]
    fn a_part_of_a_matrix_shares_its_numbers() {
        let matrix = Matrix::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3).unwrap();
        let mut part = matrix.slice(1..3);
        assert_eq!(part, [[3.0, 4.0], [5.0, 6.0]]);
        assert_eq!(part.values().as_ptr(), matrix[1].as_ptr());
        let none = matrix.slice(1..1);
        assert_eq!((none.len(), none.width()), (0, 2));
        drop(none);
        part.push([7.0, 8.0]);
        part.row_mut(0)[0] = 0.0;
        assert_eq!(part, [[0.0, 4.0], [5.0, 6.0], [7.0, 8.0]]);
        assert_eq!(matrix, [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]);

        let start = matrix.values().as_ptr();
        let again = Matrix::from_numbers(matrix.into_numbers(), 2).unwrap();
        assert_eq!(again, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let cells = again.into_vec();
        assert_eq!(cells.as_ptr(), start);
        assert!(Matrix::from_numbers(vec![1.0; 5].into(), 2).is_none());
    }

    #[test]
    #[should_panic]
    fn a_part_of_a_matrix_without_columns_has_only_its_rows() {
        Matrix::from_rows([[0.0; 0]; 2]).unwrap().slice(0..3);
    }
}
