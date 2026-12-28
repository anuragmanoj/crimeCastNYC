use std::collections::BTreeMap;
use std::fmt;

use crate::domain::{validate_finite, DomainError, IncidentRecord, Priority};

const MAX_NESTING_DEPTH: usize = 64;
/// Maximum integer magnitude representable without precision loss in `f64`.
const MAX_EXACT_F64_INT: u64 = 1u64 << 53;

/// Minimal JSON value representation with lossless integer storage.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    UInt(u64),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

/// Errors produced while parsing or serializing JSON/NDJSON payloads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonError {
    UnexpectedEof,
    UnexpectedToken(String),
    InvalidNumber(String),
    InvalidEscape(String),
    InvalidUnicode(String),
    MaxDepthExceeded,
    TrailingCharacters,
    NonFiniteNumber,
    MissingField(&'static str),
    TypeMismatch(&'static str),
    Domain(DomainError),
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JsonError::UnexpectedEof => write!(f, "unexpected end of JSON input"),
            JsonError::UnexpectedToken(tok) => write!(f, "unexpected JSON token: {tok}"),
            JsonError::InvalidNumber(raw) => write!(f, "invalid JSON number: {raw}"),
            JsonError::InvalidEscape(esc) => write!(f, "invalid JSON escape: {esc}"),
            JsonError::InvalidUnicode(raw) => write!(f, "invalid unicode escape: {raw}"),
            JsonError::MaxDepthExceeded => write!(f, "JSON nesting exceeds {MAX_NESTING_DEPTH}"),
            JsonError::TrailingCharacters => write!(f, "trailing characters after JSON value"),
            JsonError::NonFiniteNumber => write!(f, "cannot serialize non-finite float"),
            JsonError::MissingField(name) => write!(f, "missing required field: {name}"),
            JsonError::TypeMismatch(name) => write!(f, "unexpected type for field: {name}"),
            JsonError::Domain(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for JsonError {}

impl From<DomainError> for JsonError {
    fn from(value: DomainError) -> Self {
        JsonError::Domain(value)
    }
}

impl JsonValue {
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(map) => map.get(key),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            JsonValue::UInt(v) => Some(*v),
            JsonValue::Int(v) if *v >= 0 => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonValue::Int(v) => Some(*v),
            JsonValue::UInt(v) => i64::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn as_u16(&self) -> Option<u16> {
        u16::try_from(self.as_u64()?).ok()
    }

    pub fn as_i32(&self) -> Option<i32> {
        i32::try_from(self.as_i64()?).ok()
    }

    /// Returns this numeric value as a finite `f64`.
    ///
    /// Integer variants (`UInt`/`Int`) use standard IEEE-754 conversion, which is
    /// exact up to `2^53` and rounds larger integers to the nearest representable `f64`.
    pub fn as_f64(&self) -> Option<f64> {
        let v = match self {
            JsonValue::Float(v) => *v,
            JsonValue::UInt(v) => *v as f64,
            JsonValue::Int(v) => *v as f64,
            _ => return None,
        };
        v.is_finite().then_some(v)
    }

    /// Returns this numeric value as a finite `f64`, rejecting integers outside `[-(2^53), 2^53]`.
    pub fn as_f64_exact(&self) -> Option<f64> {
        match self {
            JsonValue::Float(v) => v.is_finite().then_some(*v),
            JsonValue::UInt(v) if *v <= MAX_EXACT_F64_INT => Some(*v as f64),
            JsonValue::Int(v) if v.unsigned_abs() <= MAX_EXACT_F64_INT => Some(*v as f64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            JsonValue::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Serializes this value into deterministic compact JSON.
    pub fn to_json_string(&self) -> Result<String, JsonError> {
        let mut out = String::new();
        self.write_to(&mut out)?;
        Ok(out)
    }

    pub fn write_to(&self, out: &mut String) -> Result<(), JsonError> {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(v) => out.push_str(if *v { "true" } else { "false" }),
            JsonValue::UInt(v) => out.push_str(&v.to_string()),
            JsonValue::Int(v) => out.push_str(&v.to_string()),
            JsonValue::Float(v) => out.push_str(&format_f64(*v)?),
            JsonValue::Str(s) => escape_json_string(s, out),
            JsonValue::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_to(out)?;
                }
                out.push(']');
            }
            JsonValue::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    escape_json_string(k, out);
                    out.push(':');
                    v.write_to(out)?;
                }
                out.push('}');
            }
        }
        Ok(())
    }
}

/// Parses a single JSON value from `input`, rejecting trailing data.
pub fn parse_json(input: &str) -> Result<JsonValue, JsonError> {
    let mut parser = Parser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    parser.skip_ws();
    if parser.pos >= parser.bytes.len() {
        return Err(JsonError::UnexpectedEof);
    }
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(JsonError::TrailingCharacters);
    }
    Ok(val)
}

/// Parses one NDJSON line into a validated `IncidentRecord`.
/// Unknown extra fields (such as free-text descriptions) are ignored and never stored.
pub fn parse_incident_ndjson_line(line: &str) -> Result<IncidentRecord, JsonError> {
    let value = parse_json(line)?;
    parse_incident_json(&value)
}

/// Converts a parsed JSON object into a validated `IncidentRecord`.
pub fn parse_incident_json(value: &JsonValue) -> Result<IncidentRecord, JsonError> {
    if value.as_object().is_none() {
        return Err(JsonError::TypeMismatch("record"));
    }
    let id = req_field(value, "id")?
        .as_u64()
        .ok_or(JsonError::TypeMismatch("id"))?;
    let ts_epoch_s = req_field(value, "ts_epoch_s")?
        .as_i64()
        .ok_or(JsonError::TypeMismatch("ts_epoch_s"))?;
    let precinct = req_field(value, "precinct")?
        .as_u16()
        .ok_or(JsonError::TypeMismatch("precinct"))?;
    let lat_e5 = req_field(value, "lat_e5")?
        .as_i32()
        .ok_or(JsonError::TypeMismatch("lat_e5"))?;
    let lon_e5 = req_field(value, "lon_e5")?
        .as_i32()
        .ok_or(JsonError::TypeMismatch("lon_e5"))?;
    let category = req_field(value, "category")?
        .as_u16()
        .ok_or(JsonError::TypeMismatch("category"))?;
    let priority = match req_field(value, "priority")? {
        JsonValue::Str(label) => Priority::parse_label(label)?,
        val => {
            let code = val.as_u64().ok_or(JsonError::TypeMismatch("priority"))?;
            Priority::from_code(code)?
        }
    };
    let record = IncidentRecord {
        id,
        ts_epoch_s,
        precinct,
        lat_e5,
        lon_e5,
        category,
        priority,
    };
    record.validate()?;
    Ok(record)
}

/// Appends a validated `IncidentRecord` as a single canonical NDJSON line (without trailing newline).
pub fn write_incident_ndjson(record: &IncidentRecord, out: &mut String) -> Result<(), JsonError> {
    record.validate()?;
    use std::fmt::Write;
    let _ = write!(
        out,
        "{{\"category\":{},\"id\":{},\"lat_e5\":{},\"lon_e5\":{},\"precinct\":{},\"priority\":\"{}\",\"ts_epoch_s\":{}}}",
        record.category,
        record.id,
        record.lat_e5,
        record.lon_e5,
        record.precinct,
        record.priority.as_str(),
        record.ts_epoch_s
    );
    Ok(())
}

/// Formats a finite `f64` for JSON output, normalizing `-0.0` to `0`.
pub fn format_f64(value: f64) -> Result<String, JsonError> {
    validate_finite(value, "float").map_err(|_| JsonError::NonFiniteNumber)?;
    if value == 0.0 {
        return Ok("0".to_string());
    }
    Ok(format!("{value:.12}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_string())
}

/// Appends a properly escaped JSON string literal to `out`.
pub fn escape_json_string(raw: &str, out: &mut String) {
    use std::fmt::Write;
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn req_field<'a>(value: &'a JsonValue, name: &'static str) -> Result<&'a JsonValue, JsonError> {
    value.get(name).ok_or(JsonError::MissingField(name))
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn expect_literal(&mut self, literal: &[u8]) -> Result<(), JsonError> {
        if self.bytes[self.pos..].starts_with(literal) {
            self.pos += literal.len();
            Ok(())
        } else {
            Err(JsonError::UnexpectedToken(
                String::from_utf8_lossy(literal).into_owned(),
            ))
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth > MAX_NESTING_DEPTH {
            return Err(JsonError::MaxDepthExceeded);
        }
        self.skip_ws();
        match self.peek().ok_or(JsonError::UnexpectedEof)? {
            b'n' => {
                self.expect_literal(b"null")?;
                Ok(JsonValue::Null)
            }
            b't' => {
                self.expect_literal(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            b'f' => {
                self.expect_literal(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            b'"' => Ok(JsonValue::Str(self.parse_string()?)),
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_object(depth + 1),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(JsonError::UnexpectedToken(format!("byte 0x{other:02x}"))),
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth > MAX_NESTING_DEPTH {
            return Err(JsonError::MaxDepthExceeded);
        }
        self.bump();
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.bump();
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b']') => return Ok(JsonValue::Array(items)),
                Some(b) => return Err(JsonError::UnexpectedToken(format!("byte 0x{b:02x}"))),
                None => return Err(JsonError::UnexpectedEof),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth > MAX_NESTING_DEPTH {
            return Err(JsonError::MaxDepthExceeded);
        }
        self.bump();
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.bump();
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(JsonError::UnexpectedToken("expected object key".into()));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bump() != Some(b':') {
                return Err(JsonError::UnexpectedToken("expected ':'".into()));
            }
            let value = self.parse_value(depth)?;
            map.insert(key, value);
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b'}') => return Ok(JsonValue::Object(map)),
                Some(b) => return Err(JsonError::UnexpectedToken(format!("byte 0x{b:02x}"))),
                None => return Err(JsonError::UnexpectedEof),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.bump();
        let mut out = String::new();
        while let Some(b) = self.bump() {
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.bump().ok_or(JsonError::UnexpectedEof)?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                if self.bump() != Some(b'\\') || self.bump() != Some(b'u') {
                                    return Err(JsonError::InvalidUnicode(
                                        "missing low surrogate".into(),
                                    ));
                                }
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(JsonError::InvalidUnicode(
                                        "invalid low surrogate".into(),
                                    ));
                                }
                                let cp = 0x10000
                                    + ((u32::from(code) - 0xD800) << 10)
                                    + (u32::from(low) - 0xDC00);
                                char::from_u32(cp)
                                    .ok_or_else(|| JsonError::InvalidUnicode(format!("{cp:x}")))?
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(JsonError::InvalidUnicode(
                                    "unexpected low surrogate".into(),
                                ));
                            } else {
                                char::from_u32(u32::from(code))
                                    .ok_or_else(|| JsonError::InvalidUnicode(format!("{code:x}")))?
                            };
                            out.push(ch);
                        }
                        other => {
                            return Err(JsonError::InvalidEscape(format!("\\{}", other as char)))
                        }
                    }
                }
                0x00..=0x1F => {
                    return Err(JsonError::UnexpectedToken("unescaped control char".into()));
                }
                _ if b < 0x80 => out.push(b as char),
                _ => {
                    let start = self.pos - 1;
                    let width = utf8_width(b)
                        .ok_or_else(|| JsonError::UnexpectedToken("invalid utf-8 lead".into()))?;
                    let end = start + width;
                    if end > self.bytes.len() {
                        return Err(JsonError::UnexpectedEof);
                    }
                    let slice = std::str::from_utf8(&self.bytes[start..end])
                        .map_err(|_| JsonError::UnexpectedToken("invalid utf-8".into()))?;
                    out.push_str(slice);
                    self.pos = end;
                }
            }
        }
        Err(JsonError::UnexpectedEof)
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        let mut val: u16 = 0;
        for _ in 0..4 {
            let b = self.bump().ok_or(JsonError::UnexpectedEof)?;
            let digit = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => return Err(JsonError::InvalidUnicode("non-hex digit".into())),
            };
            val = (val << 4) | digit;
        }
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        let negative = if self.peek() == Some(b'-') {
            self.bump();
            true
        } else {
            false
        };
        match self.peek() {
            Some(b'0') => {
                self.bump();
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(JsonError::InvalidNumber("leading zero".into()));
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.bump();
                }
            }
            _ => return Err(JsonError::InvalidNumber("missing digits".into())),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.bump();
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::InvalidNumber("missing fraction digits".into()));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.bump();
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.bump();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.bump();
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::InvalidNumber("missing exponent digits".into()));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.bump();
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| JsonError::InvalidNumber("invalid utf-8".into()))?;
        if !is_float {
            if negative {
                if let Ok(v) = raw.parse::<i64>() {
                    return Ok(JsonValue::Int(v));
                }
            } else if let Ok(v) = raw.parse::<u64>() {
                return Ok(JsonValue::UInt(v));
            }
        }
        let v = raw
            .parse::<f64>()
            .map_err(|_| JsonError::InvalidNumber(raw.to_string()))?;
        if !v.is_finite() {
            return Err(JsonError::InvalidNumber(raw.to_string()));
        }
        Ok(JsonValue::Float(v))
    }
}

fn utf8_width(lead: u8) -> Option<usize> {
    if lead & 0b1110_0000 == 0b1100_0000 {
        Some(2)
    } else if lead & 0b1111_0000 == 0b1110_0000 {
        Some(3)
    } else if lead & 0b1111_1000 == 0b1111_0000 {
        Some(4)
    } else {
        None
    }
}
