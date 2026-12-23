use core::fmt::Display;

use heapless::{index_map::FnvIndexMap, Vec};
use twizzler_abi::object::{ObjID, Protections, NULLPAGE_SIZE};

/// completely arbitrary amount of mask entries in a security context. Must be a power of two, and
/// enough for a program's own code, data, stack and heap (see [`SecCtxFlags::DENY_DEFAULTS`]).
pub const MASKS_MAX: usize = 64;
/// Number of distinct target objects a security context can hold capabilities for. Must be a
/// power of two (heapless `FnvIndexMap`). Raised from 16 so one per-task context can cover every
/// file a credential names; changing it changes the `SecCtxBase` layout, so context objects
/// created with a different value can't be read.
pub const SEC_CTX_MAP_LEN: usize = 64;
/// arbitrary number of map items per target object
pub const MAP_ITEMS_PER_OBJ: usize = 16;

#[derive(Debug)]
/// Used to store `Mask` data that will be applied to permissions granted by a `SecCtx` for
/// specific target object.
pub struct Mask {
    /// object whose permissions will be masked.
    pub target: ObjID,
    /// Specifies a mask on the permissions granted by capabilties and delegations in this security
    /// context.
    pub permmask: Protections,
    /// an override mask on the context's global mask.
    pub ovrmask: Protections,
    // not sure what these flags are for?
    // flags: BitField
}

impl Mask {
    /// Creates a new instance of `Mask`.
    pub fn new(target: ObjID, permmask: Protections, ovrmask: Protections) -> Self {
        Mask {
            target,
            permmask,
            ovrmask,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
/// The type of item stored inside the map inside the `SecCtx`.
pub enum CtxMapItemType {
    #[default]
    /// A capability is stored.
    Cap,
    /// A Delegation is stored.
    Del,
}

#[derive(Clone, Copy, Debug, Default)]

/// This type is stored inside the `CtxMap`. The map serves to store information about where
/// `Cap`s and `Del`s are stored inside the `SecCtx` object.
pub struct CtxMapItem {
    /// Type of the Map Item
    pub item_type: CtxMapItemType,
    /// The offset into the object
    pub offset: usize,
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    /// Flags for a `SecCtx`.
    pub struct SecCtxFlags: u16 {
        /// Makes this `SecCtx` undetachable, meaning once its active, its not possible to detach from.
        const UNDETACHABLE = 1;
        /// Makes this `SecCtx` gated: it cannot be entered by an explicit switch, only by a
        /// fault on an execute access that passes a capability's gate check.
        const GATED = 2;
        /// Marks this `SecCtx` as revoked. Set by whoever can write the context object (the
        /// credential broker, at the end of a task); the kernel reads it live. A revoked context
        /// grants nothing beyond default protections, can't be attached to or switched into, and
        /// is never picked up by the fault-time search. `sys_sctx_revoke` then makes it immediate
        /// by detaching it from every thread and unmapping what was mapped through it.
        const REVOKED = 4;
        /// Makes this `SecCtx` confining: objects' default protections grant nothing in it, so
        /// only its capabilities give access. The exception is an object with a [`Mask`], whose
        /// default protections apply as far as the mask allows: that is how a program keeps its
        /// own code and memory, which nobody can sign capabilities for.
        ///
        /// Entering it is one-way for the thread (and every thread it spawns): the kernel drops all of the thread's ordinary contexts, including
        /// the null context, and refuses to attach new ones. From then on the thread can only
        /// move between this context and the `GATED` or `DENY_DEFAULTS` ones it already has.
        const DENY_DEFAULTS = 8;
    }
}

/// The base of a Security Context, holding a map to the capabilities and delegations stored inside,
/// masks on targets
#[derive(Debug)]
pub struct SecCtxBase {
    /// A map that holds the mapping from an ObjID to the capabilities and delegations stored
    /// inside this context that apply to that target ObjID.
    pub map: FnvIndexMap<ObjID, Vec<CtxMapItem, MAP_ITEMS_PER_OBJ>, SEC_CTX_MAP_LEN>,
    /// A map holding masks that apply for a target ObjID.
    pub masks: FnvIndexMap<ObjID, Mask, MASKS_MAX>,
    /// The global mask that applies to all protections gratned by this Security Context.
    pub global_mask: Protections,
    /// The running offset into the object where a new entry can be inserted.
    pub offset: usize,
    /// Flags specific to this security context.
    pub flags: SecCtxFlags,
}

/// The root offset into the object, after the size of the base.
pub const OBJECT_ROOT_OFFSET: usize = size_of::<SecCtxBase>() + NULLPAGE_SIZE;

impl SecCtxBase {
    /// Creates a new `SecCtxBase`.
    pub fn new(global_mask: Protections, flags: SecCtxFlags) -> Self {
        Self {
            map: FnvIndexMap::<ObjID, Vec<CtxMapItem, MAP_ITEMS_PER_OBJ>, SEC_CTX_MAP_LEN>::new(),
            masks: FnvIndexMap::<ObjID, Mask, MASKS_MAX>::new(),
            global_mask,
            offset: 0,
            flags,
        }
    }
}

#[cfg(feature = "user")]
use twizzler::marker::BaseType;

#[cfg(feature = "user")]
impl BaseType for SecCtxBase {
    //NOTE: unsure if this is what the fingerprint "should" be, just chose a random number.
    fn fingerprint() -> u64 {
        16
    }
}

impl Display for CtxMapItem {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Item Type: {:?}\n", self.item_type)?;
        write!(f, "Offset: {:#X}\n", self.offset)?;
        Ok(())
    }
}

impl Default for SecCtxBase {
    fn default() -> Self {
        Self::new(Protections::all(), SecCtxFlags::empty())
    }
}
