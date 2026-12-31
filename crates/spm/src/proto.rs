//! The parts of `sentencepiece_model.proto` that encoding needs. The file is untrusted: every
//! length is checked.

use crate::{Algorithm, Charsmap, Error, Kind, Normalizer, Piece};

pub struct Model {
    pub pieces: Vec<Piece>,
    pub algorithm: Algorithm,
    pub normalizer: Normalizer,
}

enum Value<'a> {
    Number(u64),
    Fixed32(u32),
    Bytes(&'a [u8]),
}

struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    fn varint(&mut self) -> Result<u64, Error> {
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let (&b, rest) = self.0.split_first().ok_or_else(cut)?;
            self.0 = rest;
            value |= u64::from(b & 0x7f) << shift;
            if b < 0x80 {
                return Ok(value);
            }
        }
        Err(Error("number of more than 64 bits".into()))
    }

    fn take(&mut self, n: u64) -> Result<&'a [u8], Error> {
        let n = usize::try_from(n).map_err(|_| cut())?;
        let (head, rest) = self.0.split_at_checked(n).ok_or_else(cut)?;
        self.0 = rest;
        Ok(head)
    }

    /// The next field number and its value.
    fn field(&mut self) -> Result<Option<(u64, Value<'a>)>, Error> {
        if self.0.is_empty() {
            return Ok(None);
        }
        let tag = self.varint()?;
        let value = match tag & 7 {
            0 => Value::Number(self.varint()?),
            1 => Value::Bytes(self.take(8)?),
            2 => {
                let n = self.varint()?;
                Value::Bytes(self.take(n)?)
            }
            5 => Value::Fixed32(u32::from_le_bytes(self.take(4)?.try_into().unwrap())),
            t => return Err(Error(format!("wire type {t}"))),
        };
        Ok(Some((tag >> 3, value)))
    }
}

fn cut() -> Error {
    Error("the file ends too soon".into())
}

pub fn read(bytes: &[u8]) -> Result<Model, Error> {
    let mut pieces = Vec::new();
    let mut algorithm = Algorithm::Unigram;
    let mut normalizer = Normalizer::default();
    let mut suffix = false;
    let mut file = Fields(bytes);
    while let Some((number, value)) = file.field()? {
        match (number, value) {
            (1, Value::Bytes(b)) => pieces.push(piece(b)?),
            // TrainerSpec
            (2, Value::Bytes(b)) => {
                let mut spec = Fields(b);
                while let Some((number, value)) = spec.field()? {
                    match (number, value) {
                        (3, Value::Number(1)) => algorithm = Algorithm::Unigram,
                        (3, Value::Number(2)) => algorithm = Algorithm::Bpe,
                        (3, Value::Number(n)) => return Err(Error(format!("model type {n} is not supported"))),
                        (24, Value::Number(n)) => suffix = n != 0,
                        _ => {}
                    }
                }
            }
            // NormalizerSpec
            (3, Value::Bytes(b)) => {
                let mut spec = Fields(b);
                while let Some((number, value)) = spec.field()? {
                    match (number, value) {
                        (2, Value::Bytes(b)) if !b.is_empty() => normalizer.charsmap = Some(Charsmap::new(b)?),
                        (3, Value::Number(n)) => normalizer.add_first_space = n != 0,
                        (4, Value::Number(n)) => normalizer.remove_extra_spaces = n != 0,
                        (5, Value::Number(n)) => normalizer.escape_spaces = n != 0,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    if suffix {
        return Err(Error("spaces as suffixes are not supported".into()));
    }
    Ok(Model { pieces, algorithm, normalizer })
}

fn piece(bytes: &[u8]) -> Result<Piece, Error> {
    let mut p = Piece { text: String::new(), score: 0.0, kind: Kind::Normal };
    let mut fields = Fields(bytes);
    while let Some((number, value)) = fields.field()? {
        match (number, value) {
            (1, Value::Bytes(b)) => {
                p.text = String::from_utf8(b.to_vec()).map_err(|_| Error("a piece is not UTF-8".into()))?;
            }
            (2, Value::Fixed32(bits)) => p.score = f32::from_bits(bits),
            (3, Value::Number(n)) => {
                p.kind = Kind::from_number(n).ok_or_else(|| Error(format!("piece type {n}")))?;
            }
            _ => {}
        }
    }
    Ok(p)
}
