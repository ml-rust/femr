//! Config-driven structural design packs (JSON load and resistance factors for Eurocode, ACI,
//! AISC, and ISO), reinforced concrete and steel member checks, and parametric 3D rebar and Bar
//! Bending Schedule (BBS) generation.

pub mod concrete;
pub mod error;
pub mod pack;
pub mod rebar;
pub mod steel;

pub use concrete::{
    check_rc_column_pm, design_rc_beam, RcBeamDesignResult, RcBeamInput, RcColumnCheckResult,
    RcColumnInput,
};
pub use error::DesignError;
pub use pack::{builtin_ids, DesignCodePack};
pub use rebar::{
    generate_beam_rebar_cage, rebar_mass_kg, BarBendingSchedule, BarShapeCode, RebarEntry,
    STEEL_DENSITY_KG_M3,
};
pub use steel::{check_steel_member, SteelCheckResult, SteelMemberInput};
