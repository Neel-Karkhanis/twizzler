use alloc::{collections::BTreeMap, sync::Arc, vec::Vec};
use core::sync::atomic::{AtomicBool, Ordering};

use log::{error, trace};
use twizzler_abi::{
    device::CacheType,
    object::{ObjID, Protections},
    syscall::MapFlags,
};
use twizzler_rt_abi::error::{NamingError, ObjectError, SecurityError};
pub use twizzler_security::PermsInfo;
use twizzler_security::{Cap, CtxMapItemType, SecCtxBase, SecCtxFlags, VerifyingKey};

use crate::{
    memory::context::{
        KernelMemoryContext, KernelObject, KernelObjectHandle, ObjectContextInfo, UserContext,
        kernel_context,
    },
    mutex::Mutex,
    obj::{LookupFlags, LookupResult, lookup_object},
    once::Once,
    processor::sched::all_threads,
    spinlock::Spinlock,
    thread::current_memory_context,
    time::wall_clock_nanos,
};

#[derive(Clone)]
struct SecCtxMgrInner {
    active: SecurityContextRef,
    //ObjID here refers to the security contexts ID
    inactive: BTreeMap<ObjID, SecurityContextRef>,
    /// Set for good once the thread enters a `DENY_DEFAULTS` context, and inherited by threads it
    /// spawns. See [`SecCtxMgr::switch_context`].
    confined: bool,
}

/// Management of per-thread security context info.
pub struct SecCtxMgr {
    inner: Mutex<SecCtxMgrInner>,
    // Cache this here so we can access it quickly and without grabbing a mutex.
    active_id: Spinlock<ObjID>,
    // Whether the active context is a `DENY_DEFAULTS` one. Cached for the same reason: it is
    // checked on every syscall.
    restricted: AtomicBool,
}

/// A single security context.
pub struct SecurityContext {
    kobj: Option<KernelObject<SecCtxBase>>,
    /// Keyed by target object and, for an entry through a gate, the offset entered at.
    cache: Mutex<BTreeMap<(ObjID, Option<u64>), CachedPerms>>,
}

/// A cached lookup result, plus when it stops being valid: the earliest expiry
/// (`twizzler_security::Revoc`) among the capabilities that contributed to it.
#[derive(Clone, Copy)]
struct CachedPerms {
    perms: PermsInfo,
    expires: Option<u128>,
}

impl CachedPerms {
    fn is_valid(&self) -> bool {
        match self.expires {
            None => true,
            Some(expiry) => wall_clock_nanos().is_some_and(|now| now < expiry),
        }
    }
}

impl core::fmt::Debug for SecurityContext {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let id = self.kobj.as_ref().map(|ko| ko.id());
        f.debug_struct("SecurityContext")
            .field("id", &id)
            .finish_non_exhaustive()
    }
}

pub type SecurityContextRef = Arc<SecurityContext>;

/// The kernel gets a special, reserved sctx ID.
pub const KERNEL_SCTX: ObjID = ObjID::new(0);

/// Information about how we want to access an object for perms checking.
#[derive(Clone, Copy)]
pub struct AccessInfo {
    /// The target object we're accessing
    pub target_id: ObjID,
    /// The way we are accessing the object
    pub access_kind: Protections,
    /// The object we are executing in
    pub exec_id: Option<ObjID>,
    /// Offset into the exec object for the instruction pointer
    pub exec_off: usize,
}

impl SecurityContext {
    pub fn flags(&self) -> Option<SecCtxFlags> {
        let obj = self.kobj.as_ref()?;
        let base = obj.base();
        Some(base.flags.clone())
    }

    /// Whether the context object carries `SecCtxFlags::REVOKED`. Read live from the object, so
    /// it takes effect as soon as the flag is written, and survives this `SecurityContext` being
    /// dropped and recreated.
    pub fn is_revoked(&self) -> bool {
        self.flags()
            .is_some_and(|flags| flags.contains(SecCtxFlags::REVOKED))
    }

    /// Whether objects' default protections grant nothing in this context.
    pub fn denies_defaults(&self) -> bool {
        self.flags()
            .is_some_and(|flags| flags.contains(SecCtxFlags::DENY_DEFAULTS))
    }

    /// Whether a confined thread may be in this context: ordinary contexts (and the null context)
    /// carry ambient authority, so entering one would undo the confinement.
    fn allowed_when_confined(&self) -> bool {
        self.flags()
            .is_some_and(|flags| flags.intersects(SecCtxFlags::DENY_DEFAULTS | SecCtxFlags::GATED))
    }

    /// Drop every cached lookup result.
    pub fn clear_cache(&self) {
        self.cache.lock().clear();
    }

    /// Lookup the permission info for an object, and maybe cache it.
    ///
    /// `gate_off` is `Some` only when a GATED context is being evaluated for an execute access
    /// from outside it (see [`SecCtxMgr::search_access`]): each capability must then admit that
    /// offset through its gate. Those results are cached per offset, so that one token doesn't
    /// open another gate, and only when they grant the entry: the offsets that do are bounded by
    /// the capabilities, while a thread can try any number of others.
    pub fn lookup(
        &self,
        _id: ObjID,
        default_prots: Protections,
        gate_off: Option<u64>,
    ) -> PermsInfo {
        let flags = self.flags();

        // by default granted permissions are going to be the most restrictive
        let mut granted_perms =
            PermsInfo::new(self.id(), Protections::empty(), Protections::empty());

        // a gated context is entered only through a capability's gate, so ambient execute access
        // never applies to it -- otherwise a thread would linger in it on any executable mapping
        // the object's own default protections already allow.
        //
        // a confining context ignores them, except for the objects it has a mask for.
        let default_prots = match flags {
            Some(flags) if flags.contains(SecCtxFlags::DENY_DEFAULTS) => {
                if flags.contains(SecCtxFlags::REVOKED) {
                    Protections::empty()
                } else {
                    self.kobj
                        .as_ref()
                        .and_then(|obj| obj.base().masks.get(&_id))
                        .map_or(Protections::empty(), |mask| default_prots & mask.permmask)
                }
            }
            Some(flags) if flags.contains(SecCtxFlags::GATED) => default_prots & !Protections::EXEC,
            _ => default_prots,
        };

        // add default perms here
        granted_perms.provide = granted_perms.provide | default_prots;

        // a revoked context's capabilities grant nothing. Checked before the cache, and never
        // cached, so revocation takes effect on the very next lookup.
        if flags.is_some_and(|flags| flags.contains(SecCtxFlags::REVOKED)) {
            return granted_perms;
        }

        // check the cache to see if we already have something still valid
        if let Some(cache_entry) = self.cache.lock().get(&(_id, gate_off))
            && cache_entry.is_valid()
        {
            return cache_entry.perms;
        }

        let Some(ref obj) = self.kobj else {
            // if there is no object underneath the kobj, return nothing;
            return granted_perms;
        };

        let base = obj.base();

        // check for possible items
        let Some(results) = base.map.get(&_id) else {
            // if there arent any items inside this context, just return default perms
            return granted_perms;
        };

        // from now on, whenever we return granted_perms, it must be &'d with the sec_ctx global
        // mask, since there are some entries inside the base.map()

        let v_obj = {
            let target_obj = match lookup_object(_id, LookupFlags::empty()) {
                LookupResult::Found(obj) => obj,
                _ => {
                    granted_perms.provide &= base.global_mask;
                    return granted_perms;
                }
            };

            let Some(meta) = target_obj.read_meta(true) else {
                granted_perms.provide &= base.global_mask;
                return granted_perms;
            };

            // Only trust `kuid` if it is the one the object's ID was derived from. Otherwise
            // anyone able to write the object's metadata could point `kuid` at a verifying key
            // they hold, and every capability they signed with it would verify.
            if !target_obj.meta_matches_id(&meta) {
                granted_perms.provide &= base.global_mask;
                return granted_perms;
            }

            match lookup_object(meta.kuid, LookupFlags::empty()) {
                LookupResult::Found(v_obj) => {
                    let k_ctx = kernel_context();

                    let handle =
                        k_ctx.insert_kernel_object::<VerifyingKey>(ObjectContextInfo::new(
                            v_obj,
                            Protections::READ,
                            CacheType::WriteBack,
                            MapFlags::STABLE,
                        ));
                    handle
                }
                // verifying key wasnt found, return no perms
                _ => {
                    granted_perms.provide &= base.global_mask;
                    return granted_perms;
                }
            }
        };

        let v_key = v_obj.base();

        // Wall-clock time for capability expiry. `None` (no wall clock) fails closed: a
        // capability that carries an expiry grants nothing then.
        let now = wall_clock_nanos();
        // Earliest expiry among the capabilities that granted something, so the cached result
        // stops being used once any of them expires.
        let mut expires: Option<u128> = None;
        let self_id = self.id();

        for entry in results {
            match entry.item_type {
                CtxMapItemType::Del => {
                    todo!("Delegations not supported yet for lookup")
                }

                CtxMapItemType::Cap => {
                    let Some(cap) = obj.lea_raw(entry.offset as *const Cap) else {
                        error!("Failed to map capability from entry: {entry:#?}");
                        // something weird going on, entry offset not inside object bounds,
                        // return already granted perms to avoid panic
                        granted_perms.provide &= base.global_mask;
                        return granted_perms;
                    };

                    // Cheap checks first, the signature last:
                    // - accessor: a capability only works in the context it was minted for, so
                    //   copying a valid one into some other context grants nothing;
                    // - revocation: an expired capability grants nothing;
                    // - gate: for an execute entry into a gated context, the offset must pass.
                    if cap.accessor == self_id
                        && cap.revocation.is_valid_at(now)
                        && gate_off.map_or(true, |off| cap.check_gate(off).is_ok())
                        && cap.verify_sig(v_key).is_ok()
                    {
                        granted_perms.provide |= cap.protections;
                        if let Some(expiry) = cap.revocation.expires_at() {
                            expires = Some(expires.map_or(expiry, |e| e.min(expiry)));
                        }
                    };
                }
            }
        }

        // lookup mask for obj in base
        let Some(mask) = base.masks.get(&_id) else {
            // no mask for target object
            // final perms are granted_perms & global_mask
            granted_perms.provide &= base.global_mask;
            if gate_off.is_none() || granted_perms.provide.contains(Protections::EXEC) {
                self.cache.lock().insert(
                    (_id, gate_off),
                    CachedPerms {
                        perms: granted_perms,
                        expires,
                    },
                );
            }
            return granted_perms;
        };

        // final permissions will be:
        // granted_perms & permmask & (global_mask | override_mask)
        granted_perms.provide =
            granted_perms.provide & mask.permmask & (base.global_mask | mask.ovrmask);
        if gate_off.is_none() || granted_perms.provide.contains(Protections::EXEC) {
            self.cache.lock().insert(
                (_id, gate_off),
                CachedPerms {
                    perms: granted_perms,
                    expires,
                },
            );
        }
        granted_perms
    }

    pub fn new(kobj: Option<KernelObject<SecCtxBase>>) -> Self {
        Self {
            kobj,
            cache: Default::default(),
        }
    }

    pub fn id(&self) -> ObjID {
        self.kobj
            .as_ref()
            .map(|kobj| kobj.id())
            .unwrap_or(KERNEL_SCTX)
    }
}

impl SecCtxMgr {
    /// Lookup the permission info for an object in the active context, and maybe cache it.
    pub fn lookup(&self, id: ObjID, default_prots: Protections) -> PermsInfo {
        self.active().lookup(id, default_prots, None)
    }

    /// Get the active context.
    pub fn active(&self) -> SecurityContextRef {
        self.inner.lock().active.clone()
    }

    /// Get the active ID. This is faster than active().id() and doesn't allocate memory (and only
    /// uses a spinlock).
    pub fn active_id(&self) -> ObjID {
        *self.active_id.lock()
    }

    /// Check access rights in the active context.
    pub fn check_active_access(
        &self,
        _access_info: &AccessInfo,
        default_prots: Protections,
    ) -> PermsInfo {
        let perms = self.lookup(_access_info.target_id, default_prots);
        perms
    }

    /// Search all attached contexts for access.
    pub fn search_access(&self, access_info: &AccessInfo, default_prots: Protections) -> PermsInfo {
        let active_perms = self.lookup(access_info.target_id, default_prots);

        let perms_satisfy = |granting: &PermsInfo| -> bool {
            // this is the same boolean expr used by the fault handler to check perms
            access_info.access_kind & !granting.restrict & granting.provide
                == access_info.access_kind
        };

        // the active_perms satisfy the way we are accessing the object, just return
        if perms_satisfy(&active_perms) {
            return active_perms;
        };

        // if the active context has the undetachable bit set, we cant leave it, return what we
        // already have
        if let Some(flags) = self.active().flags()
            && flags.contains(SecCtxFlags::UNDETACHABLE)
        {
            trace!("UNDETACHABLE bit set, refusing to evaluate inactive security contexts.");
            return active_perms;
        };

        // Leaving a gated context must not mean landing in the kernel's null context, which
        // every user thread still has attached from before the runtime switched it away, and
        // which the fault handler treats as "all permissions, no checks" (see
        // `check_security`). It grants `default_prots` unconditionally, so once a gated active
        // context masks EXEC out of its own, the null context is the first thing in this map
        // that satisfies an execute access -- and taking it would switch enforcement off for
        // the rest of the thread's life.
        let active_gated = self
            .active()
            .flags()
            .is_some_and(|flags| flags.contains(SecCtxFlags::GATED));

        // look through the other attached contexts to see if any of them match
        let inner = self.inner.lock();
        for (_, ctx) in &inner.inactive {
            // flags are read live, so re-check rather than rely on what was kept at entry.
            if inner.confined && !ctx.allowed_when_confined() {
                trace!("thread is confined, refusing to fall into an ordinary context.");
                continue;
            }
            // a revoked context is never a candidate, for any access.
            if ctx.is_revoked() {
                trace!("REVOKED bit set, skipping context.");
                continue;
            }
            if active_gated && ctx.id() == KERNEL_SCTX {
                trace!("GATED bit set on the active context, refusing to fall into KERNEL_SCTX.");
                continue;
            }
            // a gated context is entered only by executing through one of its gates: its
            // capabilities cannot satisfy a data access from outside it, and an execute access
            // must land on an offset one of those gates admits.
            let gate_off = match ctx.flags() {
                Some(flags) if flags.contains(SecCtxFlags::GATED) => {
                    if !access_info.access_kind.contains(Protections::EXEC) {
                        trace!("GATED bit set, skipping context for non-execute access.");
                        continue;
                    }
                    Some(access_info.exec_off as u64)
                }
                _ => None,
            };

            let perms = ctx.lookup(access_info.target_id, default_prots, gate_off);

            // the perms granted by this ctx are equal to the way we are accessing the object, so
            // lets send it
            if perms_satisfy(&perms) {
                return perms;
            }
        }

        // we couldnt find an exact match to the access kind, return the (inadequate) active perms
        active_perms
    }

    /// Build a new SctxMgr for user threads.
    pub fn new(ctx: SecurityContextRef) -> Self {
        let id = ctx.id();
        let restricted = ctx.denies_defaults();
        Self {
            inner: Mutex::new(SecCtxMgrInner {
                active: ctx,
                inactive: Default::default(),
                confined: restricted,
            }),
            active_id: Spinlock::new(id),
            restricted: AtomicBool::new(restricted),
        }
    }

    /// Build a new SctxMgr for kernel threads.
    pub fn new_kernel() -> Self {
        Self {
            inner: Mutex::new(SecCtxMgrInner {
                active: Arc::new(SecurityContext::new(None)),
                inactive: Default::default(),
                confined: false,
            }),
            active_id: Spinlock::new(KERNEL_SCTX),
            restricted: AtomicBool::new(false),
        }
    }

    /// Whether this thread is currently in a `DENY_DEFAULTS` context, so that syscalls may do for
    /// it only what its capabilities allow.
    pub fn is_restricted(&self) -> bool {
        self.restricted.load(Ordering::SeqCst)
    }

    /// Whether the active context, which is a `DENY_DEFAULTS` one, gives at least `prots` on `id`.
    pub fn confined_access_ok(&self, id: ObjID, prots: Protections) -> bool {
        // Only as far as the context's mask for it allows (see `SecurityContext::lookup`).
        let default_prots = match lookup_object(id, LookupFlags::empty()) {
            LookupResult::Found(obj) => obj.check_id().1,
            _ => Protections::empty(),
        };
        let perms = self.lookup(id, default_prots);
        (perms.provide & !perms.restrict).contains(prots)
    }

    /// Whether this thread has entered a `DENY_DEFAULTS` context.
    pub fn is_confined(&self) -> bool {
        self.inner.lock().confined
    }

    /// Switch to the specified context.
    ///
    /// Entering a `DENY_DEFAULTS` context confines the thread for good: every ordinary context it
    /// had attached is dropped, the one it is leaving and the null context included. Otherwise it
    /// could just switch back, or the fault-time search could find the access in one of them.
    pub fn switch_context(&self, id: ObjID) -> SwitchResult {
        if *self.active_id.lock() == id {
            current_memory_context().map(|mc| mc.switch_to(id));
            return SwitchResult::NoSwitch;
        }

        let mut inner = self.inner.lock();

        // a revoked context can't be entered, by an explicit switch or a fault.
        if inner.inactive.get(&id).is_some_and(|ctx| ctx.is_revoked()) {
            return SwitchResult::NotAttached;
        }
        if inner.confined
            && inner
                .inactive
                .get(&id)
                .is_some_and(|ctx| !ctx.allowed_when_confined())
        {
            return SwitchResult::NotAttached;
        }

        if let Some(mut ctx) = inner.inactive.remove(&id) {
            core::mem::swap(&mut ctx, &mut inner.active);

            *self.active_id.lock() = id;
            // ctx now holds the old active context. If it was revoked while this thread ran in
            // it, it is dropped here rather than kept attached.
            if !ctx.is_revoked() {
                inner.inactive.insert(ctx.id(), ctx);
            }
            let restricted = inner.active.denies_defaults();
            self.restricted.store(restricted, Ordering::SeqCst);
            if restricted {
                inner.confined = true;
            }
            // Dropped only after the lock is released.
            let mut dropped = BTreeMap::new();
            if inner.confined {
                let (keep, ordinary) = core::mem::take(&mut inner.inactive)
                    .into_iter()
                    .partition(|(_, ctx)| ctx.allowed_when_confined());
                inner.inactive = keep;
                dropped = ordinary;
            }
            drop(inner);
            drop(dropped);
            current_memory_context().map(|mc| mc.switch_to(id));
            SwitchResult::Switched
        } else {
            SwitchResult::NotAttached
        }
    }

    /// Detach an inactive context. The active context can't be detached this way; revocation
    /// handles that case by emptying its page tables, so the next access faults it out (see
    /// [`revoke`]). Returns whether `id` was attached and inactive.
    pub fn detach(&self, id: ObjID) -> bool {
        self.inner.lock().inactive.remove(&id).is_some()
    }

    /// Attach a security context. The thread needs READ on the context object, `default_prots`
    /// being that object's default protections. In a `DENY_DEFAULTS` context those don't count, so
    /// a confined thread can attach only what it was given a capability for -- not a context it
    /// made itself -- and even then only one it may enter (see [`Self::switch_context`]).
    pub fn attach(
        &self,
        sctx: SecurityContextRef,
        default_prots: Protections,
    ) -> twizzler_rt_abi::Result<()> {
        let is_attached = |inner: &SecCtxMgrInner| {
            inner.active.id() == sctx.id() || inner.inactive.contains_key(&sctx.id())
        };
        if is_attached(&self.inner.lock()) {
            return Err(NamingError::AlreadyBound.into());
        }
        if self.active_id() != KERNEL_SCTX {
            let perms = self.lookup(sctx.id(), default_prots);
            if !(perms.provide & !perms.restrict).contains(Protections::READ) {
                return Err(SecurityError::GateDenied.into());
            }
        }
        let mut inner = self.inner.lock();
        if inner.confined && !sctx.allowed_when_confined() {
            return Err(SecurityError::GateDenied.into());
        }
        if is_attached(&inner) {
            return Err(NamingError::AlreadyBound.into());
        }
        inner.inactive.insert(sctx.id(), sctx);
        Ok(())
    }
}

#[derive(Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Debug)]
/// Possible results of switching.
pub enum SwitchResult {
    /// No switch was needed.
    NoSwitch,
    /// Switch successful.
    Switched,
    /// The specified ID was not attached.
    NotAttached,
}

impl Clone for SecCtxMgr {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().clone();
        let active_id = inner.active.id();
        Self {
            inner: Mutex::new(inner),
            active_id: Spinlock::new(active_id),
            restricted: AtomicBool::new(self.is_restricted()),
        }
    }
}

/// Make the revocation of `ctx` immediate. The caller has checked that the context object carries
/// `SecCtxFlags::REVOKED`, which already stops every new grant through it (see
/// [`SecurityContext::lookup`]). This removes what was granted before:
///
/// 1. drops the context's cached lookup results;
/// 2. detaches it from every thread that has it attached but not active;
/// 3. in every address space, unmaps everything from the page tables kept for this context, so
///    a thread that is currently running in it faults on its next access, and the fault-time
///    search (which skips revoked contexts) moves it to another context.
pub fn revoke(ctx: &SecurityContextRef) {
    let id = ctx.id();
    if id == KERNEL_SCTX {
        return;
    }
    ctx.clear_cache();

    let mut contexts: Vec<crate::memory::context::ContextRef> = Vec::new();
    for thread in all_threads() {
        thread.secctx.detach(id);
        if let Some(mc) = thread.memory_context()
            && !contexts.iter().any(|seen| Arc::ptr_eq(seen, mc))
        {
            contexts.push(mc.clone());
        }
    }
    for mc in contexts {
        mc.invalidate_sctx(id);
    }
    trace!("revoked security context {id}");
}

struct GlobalSecCtxMgr {
    contexts: Mutex<BTreeMap<ObjID, SecurityContextRef>>,
}

static GLOBAL_SECCTX_MGR: Once<GlobalSecCtxMgr> = Once::new();

fn global_secctx_mgr() -> &'static GlobalSecCtxMgr {
    GLOBAL_SECCTX_MGR.call_once(|| GlobalSecCtxMgr {
        contexts: Default::default(),
    })
}

/// Get a security contexts from the global cache.
pub fn get_sctx(id: ObjID) -> twizzler_rt_abi::Result<SecurityContextRef> {
    let obj =
        crate::obj::lookup_object(id, LookupFlags::empty()).ok_or(ObjectError::NoSuchObject)?;
    let mut global = global_secctx_mgr().contexts.lock();
    let entry = global.entry(id).or_insert_with(|| {
        // TODO: use control object cacher.
        let kobj =
            crate::memory::context::kernel_context().insert_kernel_object(ObjectContextInfo::new(
                obj,
                Protections::READ,
                twizzler_abi::device::CacheType::WriteBack,
                MapFlags::empty(),
            ));
        Arc::new(SecurityContext::new(Some(kobj)))
    });
    Ok(entry.clone())
}

impl Drop for SecCtxMgr {
    fn drop(&mut self) {
        let mut global = global_secctx_mgr().contexts.lock();
        let inner = self.inner.lock();
        // Check the contexts we have a reference to. If the value is 2, then it's only us and the
        // global mgr that have a ref. Since we hold the global mgr lock, this will not get
        // incremented if no one else holds a ref.
        for ctx in inner.inactive.values() {
            if ctx.id() != KERNEL_SCTX && Arc::strong_count(ctx) == 2 {
                global.remove(&ctx.id());
            }
        }
        if inner.active.id() != KERNEL_SCTX && Arc::strong_count(&inner.active) == 2 {
            global.remove(&inner.active.id());
        }
    }
}

mod tests {
    use core::hint::black_box;

    use twizzler_abi::object::Protections;
    use twizzler_kernel_macros::kernel_test;
    use twizzler_security::{Cap, MAX_KEY_SIZE, SigningKey, SigningScheme};

    use crate::{random::getrandom, utils::benchmark};
    #[kernel_test]
    fn bench_capability_verification() {
        let mut rand_bytes = [0; MAX_KEY_SIZE];

        getrandom(&mut rand_bytes, false);

        let (s_key, v_key) = SigningKey::new_kernel_keypair(&SigningScheme::Ecdsa, rand_bytes)
            .expect("shouldnt have errored");

        let cap = Cap::new(
            0x123.into(),
            0x100.into(),
            Protections::all(),
            &s_key,
            Default::default(),
            Default::default(),
            Default::default(),
        )
        .expect("capability creation shouldnt have errored");

        benchmark(|| {
            let _x = black_box(cap.verify_sig(&v_key).expect("should succeed"));
        });
    }

    //TODO: write a thorough security context test when that stuff is implemented
}
