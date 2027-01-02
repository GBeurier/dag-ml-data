//! The layout `N4F1`, which every language reads and writes: a JSON header that says where the
//! blocks are, then the blocks.
//!
//! ```text
//! bytes 0-3   "N4F1"
//! bytes 4-7   u32: length of the header
//! header      JSON, with spaces at its end so that the blocks start at a multiple of 8
//! blocks      columns, arrays and files, each one at a multiple of 8
//! ```
//!
//! Numbers are little-endian. This file says where they are; their owner says what they mean.
use std::borrow::Cow;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{DataError, Result};

const START: &[u8; 4] = b"N4F1";

/// What a frame holds. It borrows its contents when it is written. When it is read, only the files
/// and the `bool` columns stay in the bytes of the frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Frame<'a> {
    pub record: Cow<'a, Value>,
    pub text: Option<Cow<'a, str>>,
    pub tables: Vec<Table<'a>>,
    pub arrays: Vec<Array<'a>>,
    /// Name and bytes.
    pub files: Vec<(Cow<'a, str>, Cow<'a, [u8]>)>,
}

/// Named columns with `rows` cells each.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Table<'a> {
    pub name: Cow<'a, str>,
    pub rows: usize,
    pub notes: Cow<'a, [String]>,
    pub columns: Vec<(Cow<'a, str>, Column<'a>)>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Column<'a> {
    /// NaN is an empty cell.
    F64(Cow<'a, [f64]>),
    /// Whole numbers. NaN is an empty cell.
    Int(Cow<'a, [f64]>),
    /// 0, 1, or [`NO_BOOL`] for an empty cell.
    Bool(Cow<'a, [u8]>),
    /// The place in `values` of the text of each row, or [`crate::NONE`] for an empty cell.
    Text {
        values: Vec<Cow<'a, str>>,
        codes: Cow<'a, [u32]>,
    },
}

/// An empty cell of [`Column::Bool`].
pub const NO_BOOL: u8 = 255;

/// Numbers with one or more axes. The first axis is the rows.
#[derive(Clone, Debug, PartialEq)]
pub struct Array<'a> {
    pub name: Cow<'a, str>,
    pub shape: Vec<usize>,
    /// The order of `numbers`. An array that was read is always in row order.
    pub order: Order,
    /// None when the numbers stay with who wrote the frame.
    pub numbers: Option<Cow<'a, [f64]>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Order {
    /// The last axis changes first, as in C and NumPy.
    Row,
    /// The first axis changes first, as in R and Octave.
    Column,
}

#[derive(Serialize, Deserialize)]
struct Header<'a> {
    #[serde(default)]
    record: Cow<'a, Value>,
    #[serde(default)]
    text: Option<Cow<'a, str>>,
    #[serde(default)]
    tables: Vec<TableHead<'a>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    arrays: Vec<ArrayHead<'a>>,
    #[serde(default)]
    files: Vec<FileHead<'a>>,
}

#[derive(Serialize, Deserialize)]
struct TableHead<'a> {
    name: Cow<'a, str>,
    rows: usize,
    #[serde(default)]
    notes: Cow<'a, [String]>,
    columns: Vec<ColumnHead<'a>>,
}

#[derive(Serialize, Deserialize)]
struct ColumnHead<'a> {
    name: Cow<'a, str>,
    #[serde(rename = "type")]
    kind: Kind,
    at: usize,
    size: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    values: Option<Cow<'a, [Cow<'a, str>]>>,
}

#[derive(Serialize, Deserialize)]
struct ArrayHead<'a> {
    name: Cow<'a, str>,
    shape: Cow<'a, [usize]>,
    order: Order,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    at: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    size: Option<usize>,
}

#[derive(Serialize, Deserialize)]
struct FileHead<'a> {
    name: Cow<'a, str>,
    at: usize,
    size: usize,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Kind {
    F64,
    Int,
    Bool,
    Text,
}

impl Kind {
    /// The bytes of a cell.
    fn size(self) -> usize {
        match self {
            Self::F64 | Self::Int => 8,
            Self::Bool => 1,
            Self::Text => 4,
        }
    }
}

/// Where the next block starts, after one that ends at `end`.
fn aligned(end: usize) -> usize {
    end.next_multiple_of(8)
}

enum Block<'a> {
    Numbers(&'a [f64]),
    Codes(&'a [u32]),
    Bytes(&'a [u8]),
}

/// The blocks of a frame in their order, and where the last one ends.
#[derive(Default)]
struct Blocks<'a> {
    list: Vec<Block<'a>>,
    end: usize,
}

impl<'a> Blocks<'a> {
    /// The place of the block and its size in bytes.
    fn add(&mut self, block: Block<'a>) -> (usize, usize) {
        let size = match block {
            Block::Numbers(cells) => size_of_val(cells),
            Block::Codes(cells) => size_of_val(cells),
            Block::Bytes(bytes) => bytes.len(),
        };
        let at = aligned(self.end);
        self.end = at + size;
        self.list.push(block);
        (at, size)
    }
}

impl<'a> Frame<'a> {
    /// The bytes of the frame. It panics when a column has not `rows` cells, or an array not the
    /// numbers of its shape.
    pub fn write(&self) -> Vec<u8> {
        let mut blocks = Blocks::default();
        let tables = self.tables.iter().map(|table| TableHead {
            name: Cow::Borrowed(&table.name),
            rows: table.rows,
            notes: Cow::Borrowed(&table.notes),
            columns: table
                .columns
                .iter()
                .map(|(name, column)| {
                    let (kind, block, values) = match column {
                        Column::F64(cells) => (Kind::F64, Block::Numbers(cells), None),
                        Column::Int(cells) => (Kind::Int, Block::Numbers(cells), None),
                        Column::Bool(cells) => (Kind::Bool, Block::Bytes(cells), None),
                        Column::Text { values, codes } => {
                            let values = Cow::Borrowed(&values[..]);
                            (Kind::Text, Block::Codes(codes), Some(values))
                        }
                    };
                    let (at, size) = blocks.add(block);
                    assert_eq!(size, table.rows * kind.size(), "the cells of `{name}`");
                    ColumnHead {
                        name: Cow::Borrowed(name),
                        kind,
                        at,
                        size,
                        values,
                    }
                })
                .collect(),
        });
        let tables = tables.collect();
        let arrays = self.arrays.iter().map(|array| {
            let place = array.numbers.as_ref().map(|numbers| {
                let count: usize = array.shape.iter().product();
                assert_eq!(numbers.len(), count, "the numbers of `{}`", array.name);
                blocks.add(Block::Numbers(numbers))
            });
            ArrayHead {
                name: Cow::Borrowed(&array.name),
                shape: Cow::Borrowed(&array.shape),
                order: array.order,
                at: place.map(|(at, _)| at),
                size: place.map(|(_, size)| size),
            }
        });
        let arrays = arrays.collect();
        let files = self.files.iter().map(|(name, bytes)| {
            let (at, size) = blocks.add(Block::Bytes(bytes));
            FileHead {
                name: Cow::Borrowed(name),
                at,
                size,
            }
        });
        let header = Header {
            record: Cow::Borrowed(&self.record),
            text: self.text.as_deref().map(Cow::Borrowed),
            tables,
            arrays,
            files: files.collect(),
        };
        let header = serde_json::to_vec(&header).expect("names and values have a JSON form");

        let length = aligned(header.len());
        let start = START.len() + 4 + length;
        let mut frame = Vec::with_capacity(start + blocks.end);
        frame.extend_from_slice(START);
        let announced = u32::try_from(length).expect("the header of a frame is below 4 GB");
        frame.extend_from_slice(&announced.to_le_bytes());
        frame.extend_from_slice(&header);
        frame.resize(start, b' ');
        for block in blocks.list {
            // `start` is a multiple of 8, so the places in the frame and in the data agree.
            frame.resize(aligned(frame.len()), 0);
            match block {
                Block::Numbers(cells) => {
                    for cell in cells {
                        frame.extend_from_slice(&cell.to_le_bytes());
                    }
                }
                Block::Codes(cells) => {
                    for cell in cells {
                        frame.extend_from_slice(&cell.to_le_bytes());
                    }
                }
                Block::Bytes(bytes) => frame.extend_from_slice(bytes),
            }
        }
        frame
    }

    /// Read a frame. It can come from a file of the user: a wrong one gives an error.
    pub fn read(bytes: &'a [u8]) -> Result<Self> {
        let (start, rest) = bytes
            .split_first_chunk::<4>()
            .ok_or_else(|| wrong("it is too short"))?;
        if start != START {
            return Err(wrong("it does not start with `N4F1`"));
        }
        let (length, rest) = rest
            .split_first_chunk::<4>()
            .ok_or_else(|| wrong("it is too short"))?;
        let length = u32::from_le_bytes(*length) as usize;
        let (header, data) = rest
            .split_at_checked(length)
            .ok_or_else(|| wrong("it ends inside its header"))?;
        let header: Header = serde_json::from_slice(header)
            .map_err(|error| wrong(format!("its header: {error}")))?;

        let tables = header.tables.into_iter().map(|table| {
            let columns = table.columns.into_iter().map(|head| {
                let column =
                    read_column(data, table.rows, head.kind, head.at, head.size, head.values);
                match column {
                    Ok(column) => Ok((head.name, column)),
                    Err(text) => Err(wrong(format!(
                        "the column `{}` of the table `{}` {text}",
                        head.name, table.name
                    ))),
                }
            });
            Ok(Table {
                columns: columns.collect::<Result<_>>()?,
                name: table.name,
                rows: table.rows,
                notes: table.notes,
            })
        });
        let arrays = header.arrays.into_iter().map(|head| {
            let numbers = read_array(data, &head)
                .map_err(|text| wrong(format!("the array `{}` {text}", head.name)))?;
            Ok(Array {
                name: head.name,
                shape: head.shape.into_owned(),
                order: Order::Row,
                numbers: numbers.map(Cow::Owned),
            })
        });
        let files = header.files.into_iter().map(|file| {
            let bytes = block(data, file.at, file.size);
            let bytes = bytes.ok_or_else(|| wrong(format!("the file `{}` is cut", file.name)))?;
            Ok((file.name, Cow::Borrowed(bytes)))
        });
        Ok(Self {
            record: header.record,
            text: header.text,
            tables: tables.collect::<Result<_>>()?,
            arrays: arrays.collect::<Result<_>>()?,
            files: files.collect::<Result<_>>()?,
        })
    }
}

fn wrong(text: impl std::fmt::Display) -> DataError {
    DataError::Frame(text.to_string())
}

fn block(data: &[u8], at: usize, size: usize) -> Option<&[u8]> {
    data.get(at..at.checked_add(size)?)
}

/// Reads one cell of 8 bytes.
fn number(cell: &[u8]) -> f64 {
    f64::from_le_bytes(cell.try_into().expect("a cell has 8 bytes"))
}

/// The error continues a sentence that names the column.
fn read_column<'a>(
    data: &'a [u8],
    rows: usize,
    kind: Kind,
    at: usize,
    size: usize,
    values: Option<Cow<'a, [Cow<'a, str>]>>,
) -> std::result::Result<Column<'a>, String> {
    if rows.checked_mul(kind.size()) != Some(size) {
        return Err(format!("has {size} bytes for {rows} rows"));
    }
    let bytes = block(data, at, size).ok_or("is cut")?;
    let numbers = bytes.chunks_exact(8).map(number);
    Ok(match kind {
        Kind::F64 => Column::F64(numbers.collect()),
        Kind::Int => {
            let cells: Vec<f64> = numbers.collect();
            let broken = |cell: &&f64| !cell.is_nan() && cell.fract() != 0.0;
            if let Some(cell) = cells.iter().find(broken) {
                return Err(format!("holds {cell}, which is not a whole number"));
            }
            Column::Int(cells.into())
        }
        Kind::Bool => {
            if let Some(cell) = bytes.iter().find(|cell| !matches!(**cell, 0 | 1 | NO_BOOL)) {
                return Err(format!("holds {cell}, and a `bool` is 0, 1 or 255"));
            }
            Column::Bool(bytes.into())
        }
        Kind::Text => {
            let values = values.ok_or("has no `values`")?.into_owned();
            let codes = bytes
                .chunks_exact(4)
                .map(|cell| u32::from_le_bytes(cell.try_into().expect("a cell has 4 bytes")));
            let codes: Vec<u32> = codes.collect();
            let unknown = |code: &&u32| **code != crate::NONE && **code as usize >= values.len();
            if let Some(code) = codes.iter().find(unknown) {
                return Err(format!("has no text number {code}"));
            }
            Column::Text {
                values,
                codes: codes.into(),
            }
        }
    })
}

/// The numbers in row order, when the frame has them. The error continues a sentence that names
/// the array.
fn read_array(data: &[u8], head: &ArrayHead) -> std::result::Result<Option<Vec<f64>>, String> {
    let (&rows, axes) = head.shape.split_first().ok_or("has no axis")?;
    let size = head
        .shape
        .iter()
        .try_fold(8_usize, |size, axis| size.checked_mul(*axis));
    let size = size.ok_or_else(|| format!("is too large, with the shape {:?}", head.shape))?;
    let Some(at) = head.at else { return Ok(None) };
    if head.size != Some(size) {
        let found = head.size.unwrap_or(0);
        return Err(format!("has {found} bytes for the shape {:?}", head.shape));
    }
    let bytes = block(data, at, size).ok_or("is cut")?;
    Ok(Some(match head.order {
        Order::Row => bytes.chunks_exact(8).map(number).collect(),
        Order::Column => in_row_order(bytes, rows, axes),
    }))
}

/// Numbers whose first axis changes first, put in the order where the last axis changes first.
fn in_row_order(bytes: &[u8], rows: usize, axes: &[usize]) -> Vec<f64> {
    /// The rows that are filled together, so that their places stay in the cache.
    const ROWS: usize = 32;
    let mut numbers = vec![0.0; bytes.len() / 8];
    if numbers.is_empty() {
        return numbers;
    }
    // The bytes hold one column of `rows` numbers for each cell of a row. This is the column of
    // each cell, the cells being in row order.
    let (mut columns, mut step) = (vec![0_usize], 1_usize);
    for size in axes {
        let next = columns
            .iter()
            .flat_map(|column| (0..*size).map(move |place| column + place * step));
        columns = next.collect();
        step *= size;
    }
    let width = columns.len();
    for (part, lines) in numbers.chunks_mut(ROWS * width).enumerate() {
        for (cell, column) in columns.iter().enumerate() {
            let first = column * rows + part * ROWS;
            let cells = lines[cell..].iter_mut().step_by(width);
            for (to, from) in cells.zip(bytes[first * 8..].chunks_exact(8)) {
                *to = number(from);
            }
        }
    }
    numbers
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn frame() -> Frame<'static> {
        let columns = vec![
            ("cv.rmse".into(), Column::F64(vec![0.25, -1e-300].into())),
            ("rank".into(), Column::Int(vec![1.0, -3.0].into())),
            ("refitted".into(), Column::Bool(vec![1, NO_BOOL].into())),
            (
                "name".into(),
                Column::Text {
                    values: vec!["PLS".into(), "Crête".into()],
                    codes: vec![1, crate::NONE].into(),
                },
            ),
        ];
        Frame {
            record: Cow::Owned(json!({"value": 0.1})),
            tables: vec![
                Table {
                    name: "models".into(),
                    rows: 2,
                    notes: vec!["ordered by the test score".to_string()].into(),
                    columns,
                },
                Table::default(),
            ],
            arrays: Vec::new(),
            files: vec![
                ("a.csv".into(), b"x,y".as_slice().into()),
                ("b".into(), Cow::default()),
            ],
            text: Some("two models".into()),
        }
    }

    fn array(shape: &[usize], order: Order, numbers: Option<Vec<f64>>) -> Array<'static> {
        Array {
            name: "nir".into(),
            shape: shape.to_vec(),
            order,
            numbers: numbers.map(Cow::Owned),
        }
    }

    /// The header and the data of a frame, as another language reads them.
    fn parts(frame: &[u8]) -> (&str, &[u8]) {
        let length = u32::from_le_bytes(frame[4..8].try_into().unwrap()) as usize;
        let header = std::str::from_utf8(&frame[8..8 + length]).unwrap();
        (header, &frame[8 + length..])
    }

    /// A frame with this header and this data.
    fn bytes(header: &Value, data: &[u8]) -> Vec<u8> {
        let header = serde_json::to_vec(header).unwrap();
        let length = (header.len() as u32).to_le_bytes();
        [&START[..], &length, &header, data].concat()
    }

    fn cells(numbers: &[f64]) -> Vec<u8> {
        numbers.iter().flat_map(|cell| cell.to_le_bytes()).collect()
    }

    #[test]
    fn a_frame_comes_back_from_its_bytes() {
        let bytes = frame().write();
        assert_eq!(Frame::read(&bytes).unwrap(), frame());
        assert_eq!(bytes.capacity(), bytes.len());
        let empty = Frame::default().write();
        assert_eq!(Frame::read(&empty).unwrap(), Frame::default());
    }

    #[test]
    fn the_bytes_are_those_of_the_interface() {
        let bytes = frame().write();
        assert_eq!(&bytes[..4], b"N4F1");
        let (header, data) = parts(&bytes);
        assert_eq!(header.len() % 8, 0);
        // `arrays` is not written when there is none.
        let expected = concat!(
            r#"{"record":{"value":0.1},"text":"two models","#,
            r#""tables":[{"name":"models","rows":2,"notes":["ordered by the test score"],"#,
            r#""columns":[{"name":"cv.rmse","type":"f64","at":0,"size":16},"#,
            r#"{"name":"rank","type":"int","at":16,"size":16},"#,
            r#"{"name":"refitted","type":"bool","at":32,"size":2},"#,
            r#"{"name":"name","type":"text","at":40,"size":8,"values":["PLS","Crête"]}]},"#,
            r#"{"name":"","rows":0,"notes":[],"columns":[]}],"#,
            r#""files":[{"name":"a.csv","at":48,"size":3},{"name":"b","at":56,"size":0}]}"#,
        );
        assert_eq!(header.trim_end(), expected);
        assert_eq!(data[..32], cells(&[0.25, -1e-300, 1.0, -3.0]));
        assert_eq!(data[32..40], [1, 255, 0, 0, 0, 0, 0, 0]);
        assert_eq!(data[40..48], [1, 0, 0, 0, 255, 255, 255, 255]);
        assert_eq!(&data[48..], b"x,y\0\0\0\0\0");
    }

    #[test]
    fn an_array_is_written_as_it_is_and_read_in_row_order() {
        let column = array(
            &[2, 3],
            Order::Column,
            Some(vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]),
        );
        let row = array(
            &[2, 3],
            Order::Row,
            Some(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        );
        let elsewhere = array(&[2, 3], Order::Row, None);
        let bytes = Frame {
            arrays: vec![column, row.clone(), elsewhere.clone()],
            ..frame()
        }
        .write();
        let (header, data) = parts(&bytes);
        let header: Value = serde_json::from_str(header).unwrap();
        assert_eq!(
            header["arrays"],
            json!([
                {"name": "nir", "shape": [2, 3], "order": "column", "at": 48, "size": 48},
                {"name": "nir", "shape": [2, 3], "order": "row", "at": 96, "size": 48},
                {"name": "nir", "shape": [2, 3], "order": "row"},
            ])
        );
        assert_eq!(data[48..96], cells(&[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]));
        let read = Frame::read(&bytes).unwrap();
        assert_eq!(read.arrays, [row.clone(), row, elsewhere]);
        assert_eq!((read.tables, read.files), (frame().tables, frame().files));
    }

    #[test]
    fn a_column_array_of_any_shape_gives_the_same_rows() {
        for shape in [
            &[1][..],
            &[100],
            &[31, 5],
            &[32, 1],
            &[33, 7],
            &[70, 2, 3],
            &[3, 4, 1, 5],
            &[1, 9],
            &[0, 3],
            &[3, 0],
        ] {
            let count: usize = shape.iter().product();
            // The number of each place in row order, at its place in column order.
            let mut column = vec![0.0; count];
            for place in 0..count {
                let (mut left, mut step, mut to) = (place, count, 0);
                for size in shape.iter().rev() {
                    step /= size;
                    to += left % size * step;
                    left /= size;
                }
                column[to] = place as f64;
            }
            let bytes = Frame {
                arrays: vec![array(shape, Order::Column, Some(column))],
                ..Frame::default()
            }
            .write();
            let read = Frame::read(&bytes).unwrap();
            let expected = (0..count).map(|place| place as f64).collect();
            assert_eq!(read.arrays, [array(shape, Order::Row, Some(expected))]);
        }
    }

    #[test]
    fn an_empty_number_stays_empty() {
        let table = Table {
            rows: 1,
            columns: vec![
                ("x".into(), Column::F64(vec![f64::NAN].into())),
                ("n".into(), Column::Int(vec![f64::NAN].into())),
            ],
            ..Table::default()
        };
        let bytes = Frame {
            tables: vec![table],
            arrays: vec![array(&[1], Order::Column, Some(vec![f64::NAN]))],
            ..Frame::default()
        }
        .write();
        let read = Frame::read(&bytes).unwrap();
        let [(_, Column::F64(x)), (_, Column::Int(n))] = &read.tables[0].columns[..] else {
            panic!("two columns of numbers")
        };
        let array = read.arrays[0].numbers.as_ref().unwrap();
        assert!(x[0].is_nan() && n[0].is_nan() && array[0].is_nan());
    }

    #[test]
    fn a_wrong_frame_says_what_is_wrong() {
        let whole = Frame {
            arrays: vec![array(&[2, 1], Order::Column, Some(vec![1.0, 2.0]))],
            files: Vec::new(),
            ..frame()
        }
        .write();
        for end in 0..whole.len() {
            assert!(Frame::read(&whole[..end]).is_err());
        }
        let error = |bytes: &[u8]| Frame::read(bytes).unwrap_err().to_string();
        assert_eq!(error(b"N4F"), "this is not a frame: it is too short");
        assert!(error(b"PAR1....").contains("N4F1"));
        assert!(error(b"N4F1\xff\xff\xff\xff{}").contains("inside its header"));
        let column = |kind: &str, rows: u64, at: u64, size: u64| {
            json!({"tables": [{"name": "t", "rows": rows, "columns": [
                {"name": "x", "type": kind, "at": at, "size": size, "values": ["a"]}]}]})
        };
        let array = |shape: Value, order: &str, at: u64, size: u64| {
            json!({"arrays": [
                {"name": "x", "shape": shape, "order": order, "at": at, "size": size}]})
        };
        let text = json!({"name": "x", "type": "text", "at": 0, "size": 4});
        let cases = [
            (
                column("f64", 1, 0, 4),
                "`x` of the table `t` has 4 bytes for 1 rows",
            ),
            (column("f64", u64::MAX, 0, 8), "bytes for"),
            (column("f64", 2, 0, 16), "is cut"),
            (column("f64", 1, u64::MAX, 8), "is cut"),
            (column("int", 1, 0, 8), "not a whole number"),
            (column("bool", 1, 0, 1), "0, 1 or 255"),
            (column("text", 1, 0, 4), "no text number"),
            (
                json!({"tables": [{"name": "t", "rows": 1, "columns": [text]}]}),
                "has no `values`",
            ),
            (column("date", 1, 0, 8), "its header"),
            (array(json!([1]), "row", 8, 8), "the array `x` is cut"),
            (array(json!([1]), "row", u64::MAX, 8), "is cut"),
            (
                array(json!([2]), "column", 0, 8),
                "has 8 bytes for the shape [2]",
            ),
            (array(json!([1_u64 << 60, 32]), "row", 0, 0), "is too large"),
            (array(json!([]), "row", 0, 8), "has no axis"),
            (array(json!([1]), "diagonal", 0, 8), "its header"),
            (
                json!({"files": [{"name": "f", "at": 4, "size": 5}]}),
                "the file `f` is cut",
            ),
        ];
        // As a number 0.3, as a `bool` 51, as a text number 858993459.
        let data = 0.3_f64.to_le_bytes();
        for (header, text) in cases {
            let found = error(&bytes(&header, &data));
            assert!(found.contains(text), "{found}");
        }
        for header in [column("f64", 1, 0, 8), array(json!([1]), "column", 0, 8)] {
            assert!(Frame::read(&bytes(&header, &data)).is_ok());
        }
    }
}
