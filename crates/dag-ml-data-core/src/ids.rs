use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize, Serializer};

use crate::error::{DataError, Result};

fn validate_identifier(value: &str) -> Result<()> {
    if value.is_empty() {
        return Err(DataError::InvalidIdentifier {
            value: value.to_string(),
            reason: "identifier is empty",
        });
    }
    if value.len() > 128 {
        return Err(DataError::InvalidIdentifier {
            value: value.to_string(),
            reason: "identifier is longer than 128 bytes",
        });
    }
    if !value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return Err(DataError::InvalidIdentifier {
            value: value.to_string(),
            reason: "identifier contains unsupported characters: use ASCII letters, digits, `_`, `-` or `.`",
        });
    }
    Ok(())
}

/// Check the name of a data item: any text of 1 to 128 characters without a
/// control character. Names are compared byte for byte and never changed.
pub(crate) fn validate_data_name(value: &str) -> Result<()> {
    let reason = if value.trim().is_empty() {
        "name is empty"
    } else if value.chars().count() > 128 {
        "name is longer than 128 characters"
    } else if value.chars().any(char::is_control) {
        "name contains a control character, such as a tab or a line break"
    } else {
        return Ok(());
    };
    Err(DataError::InvalidIdentifier {
        value: value.to_string(),
        reason,
    })
}

macro_rules! define_id {
    ($name:ident, $validate:ident) => {
        #[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Deserialize)]
        #[serde(try_from = "String")]
        pub struct $name(Arc<str>);

        impl $name {
            pub fn new(value: impl Into<String>) -> Result<Self> {
                let value = value.into();
                $validate(&value)?;
                Ok(Self(value.into()))
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, out: S) -> std::result::Result<S::Ok, S::Error> {
                out.serialize_str(&self.0)
            }
        }

        impl TryFrom<String> for $name {
            type Error = DataError;

            fn try_from(value: String) -> Result<Self> {
                Self::new(value)
            }
        }

        impl From<$name> for String {
            fn from(value: $name) -> Self {
                value.0.as_ref().into()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.fmt(f)
            }
        }
    };
}

define_id!(SampleId, validate_data_name);
define_id!(SourceId, validate_identifier);
define_id!(RepresentationId, validate_identifier);
define_id!(TypeId, validate_identifier);
define_id!(ObservationId, validate_data_name);
define_id!(TargetId, validate_data_name);
define_id!(GroupId, validate_data_name);
define_id!(OriginId, validate_data_name);
define_id!(RepetitionId, validate_data_name);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_data_ids() {
        assert!(SourceId::new("nir.source_1").is_ok());
    }

    #[test]
    fn rejects_graph_style_colon_for_data_ids() {
        assert!(SourceId::new("source:nir").is_err());
        assert!(SampleId::new("sample:1").is_ok());
    }
}
