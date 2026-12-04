//! Strongly typed entity identifiers for structural finite element models.

use std::fmt;

use serde::{Deserialize, Serialize};

macro_rules! define_id {
    ($name:ident, $doc:expr, $field_doc:expr) => {
        #[doc = $doc]
        #[derive(
            Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
        )]
        #[serde(transparent)]
        pub struct $name(#[doc = $field_doc] pub u32);

        impl $name {
            /// Creates a new identifier from a raw `u32` value.
            #[must_use]
            pub const fn new(id: u32) -> Self {
                Self(id)
            }
        }

        impl From<u32> for $name {
            fn from(value: u32) -> Self {
                Self(value)
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}", self.0)
            }
        }
    };
}

define_id!(
    NodeId,
    "Unique identifier for a structural node.",
    "Raw numeric node identifier."
);
define_id!(
    MaterialId,
    "Unique identifier for a structural material.",
    "Raw numeric material identifier."
);
define_id!(
    SectionId,
    "Unique identifier for a structural cross-section or shell thickness.",
    "Raw numeric section identifier."
);
define_id!(
    ElementId,
    "Unique identifier for a finite element.",
    "Raw numeric element identifier."
);
define_id!(
    LoadCaseId,
    "Unique identifier for a load case.",
    "Raw numeric load case identifier."
);

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{ElementId, LoadCaseId, MaterialId, NodeId, SectionId};

    #[test]
    fn ids_order_display_and_json_roundtrip() -> Result<(), serde_json::Error> {
        let n1 = NodeId(1);
        let n2 = NodeId::new(2);
        let n3 = NodeId::from(3_u32);
        assert!(n1 < n2);
        assert!(n2 < n3);
        assert_eq!(n1.to_string(), "1");
        assert_eq!(MaterialId(4).to_string(), "4");
        assert_eq!(SectionId(5).to_string(), "5");
        assert_eq!(ElementId(6).to_string(), "6");
        assert_eq!(LoadCaseId(7).to_string(), "7");

        let mut map = BTreeMap::new();
        map.insert(n2, "second");
        map.insert(n1, "first");
        let json = serde_json::to_string(&map)?;
        let decoded: BTreeMap<NodeId, String> = serde_json::from_str(&json)?;
        assert_eq!(decoded.get(&n1).map(String::as_str), Some("first"));
        assert_eq!(decoded.get(&n2).map(String::as_str), Some("second"));
        Ok(())
    }
}
