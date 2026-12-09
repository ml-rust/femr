//! Config-driven structural design packs (JSON load and resistance factors for Eurocode, ACI,
//! AISC, and ISO), reinforced concrete and steel member checks, and parametric 3D rebar and Bar
//! Bending Schedule (BBS) generation.

pub mod concrete;
pub mod error;
pub mod foundation;
pub mod pack;
pub mod rebar;
pub mod steel;

pub use concrete::{
    RcBarLayer, RcBeamCapacity, RcBeamCapacityInput, RcBeamDesignResult, RcBeamInput,
    RcBeamSection, RcColumnCheckResult, RcColumnInput, RcFlexureCapacity, RcFlexureRegime,
    check_rc_column_pm, design_rc_beam, rc_beam_capacity,
};
pub use error::DesignError;
pub use foundation::{
    CONCRETE_UNIT_WEIGHT_KN_M3, PileCoordinate, PileGroupInput, PileGroupResult, PileReaction,
    PunchingShearCode, ShallowFootingInput, ShallowFootingResult, check_pile_group,
    check_shallow_footing,
};
pub use pack::{DesignCodePack, builtin_ids};
pub use rebar::{
    BarBendingSchedule, BarShapeCode, RebarEntry, STEEL_DENSITY_KG_M3, generate_beam_rebar_cage,
    rebar_mass_kg,
};
pub use steel::{SteelCheckResult, SteelMemberInput, check_steel_member};
