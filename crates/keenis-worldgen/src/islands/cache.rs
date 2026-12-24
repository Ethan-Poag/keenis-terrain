//! Lock-light memo maps for the island caches: [`SHARDS`] independently locked shards, each a
//! bounded map with CLOCK (second-chance) eviction.
//!
//! Everything the island caches hold is a pure function of the world seed and the key, so an
//! evicted entry is simply recomputed later with the same value: eviction only ever costs time,
//! never changes a result.

use std::hash::Hash;
use std::sync::{Mutex, MutexGuard, PoisonError};

use rustc_hash::FxHashMap;

/// Number of shards (a power of two).
pub(super) const SHARDS: usize = 64;

/// Shard of a cell or tile key: a 64-bit mix of both coordinates, top bits.
#[inline]
pub(super) fn shard_of(key: (i32, i32)) -> usize {
    let k = (u64::from(key.0 as u32) << 32) | u64::from(key.1 as u32);
    let h = keenis_terrain::hash::mix64(k ^ 0x9e37_79b9_7f4a_7c15);
    (h >> (64 - SHARDS.trailing_zeros())) as usize
}

/// One slot of a shard: the key, its value and the CLOCK reference bit.
struct Slot<K, V> {
    key: K,
    value: V,
    referenced: bool,
}

/// One shard: an index from keys to slots, the slots and the CLOCK hand.
pub(super) struct Shard<K, V> {
    index: FxHashMap<K, u32>,
    slots: Vec<Slot<K, V>>,
    hand: usize,
    cap: usize,
}

impl<K: Copy + Eq + Hash, V> Shard<K, V> {
    /// The value of `key`, marked as recently used.
    pub(super) fn get(&mut self, key: &K) -> Option<&mut V> {
        let i = *self.index.get(key)? as usize;
        let slot = &mut self.slots[i];
        slot.referenced = true;
        Some(&mut slot.value)
    }

    /// The value of `key`, inserting `make()` if absent (evicting the first slot the CLOCK hand
    /// finds without its reference bit once the shard is full).
    pub(super) fn get_or_insert_with(&mut self, key: K, make: impl FnOnce() -> V) -> &mut V {
        if let Some(&i) = self.index.get(&key) {
            let slot = &mut self.slots[i as usize];
            slot.referenced = true;
            return &mut self.slots[i as usize].value;
        }
        let slot = Slot {
            key,
            value: make(),
            referenced: true,
        };
        let i = if self.slots.len() < self.cap {
            self.slots.push(slot);
            self.slots.len() - 1
        } else {
            while self.slots[self.hand].referenced {
                self.slots[self.hand].referenced = false;
                self.hand = (self.hand + 1) % self.cap;
            }
            let victim = self.hand;
            self.hand = (self.hand + 1) % self.cap;
            self.index.remove(&self.slots[victim].key);
            self.slots[victim] = slot;
            victim
        };
        self.index.insert(key, i as u32);
        &mut self.slots[i].value
    }

    /// Number of entries held.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.slots.len()
    }
}

/// A sharded, bounded memo map keyed by cell or tile coordinates.
pub(super) struct ShardedClock<V> {
    shards: Box<[Mutex<Shard<(i32, i32), V>>]>,
}

impl<V> ShardedClock<V> {
    /// A map holding at most `per_shard` entries in each of its [`SHARDS`] shards.
    pub(super) fn new(per_shard: usize) -> Self {
        let per_shard = per_shard.max(1);
        Self {
            shards: (0..SHARDS)
                .map(|_| {
                    Mutex::new(Shard {
                        index: FxHashMap::default(),
                        slots: Vec::new(),
                        hand: 0,
                        cap: per_shard,
                    })
                })
                .collect(),
        }
    }

    /// The locked shard of `key`.
    pub(super) fn lock(&self, key: (i32, i32)) -> MutexGuard<'_, Shard<(i32, i32), V>> {
        self.shards[shard_of(key)]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Total number of entries held.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.lock().unwrap_or_else(PoisonError::into_inner).len())
            .sum()
    }
}

/// A small direct-mapped per-thread cache in front of a [`ShardedClock`]: `N` slots, each
/// holding the owner's instance id, the key and a value.
pub(super) struct L1<V, const N: usize> {
    slots: [Option<(u64, (i32, i32), V)>; N],
}

impl<V, const N: usize> L1<V, N> {
    pub(super) const fn new() -> Self {
        Self {
            slots: [const { None }; N],
        }
    }

    #[inline]
    fn slot(key: (i32, i32)) -> usize {
        let h = (key.0 as u32).wrapping_mul(0x9e37_79b1) ^ (key.1 as u32).wrapping_mul(0x85eb_ca77);
        (h.rotate_left(13).wrapping_mul(0xc2b2_ae35) >> 16) as usize % N
    }

    /// The value of `key` for instance `id`, if this slot holds it.
    #[inline]
    pub(super) fn get(&self, id: u64, key: (i32, i32)) -> Option<&V> {
        match &self.slots[Self::slot(key)] {
            Some((i, k, v)) if *i == id && *k == key => Some(v),
            _ => None,
        }
    }

    /// Stores `value` for `key` of instance `id`, replacing whatever the slot held.
    #[inline]
    pub(super) fn put(&mut self, id: u64, key: (i32, i32), value: V) {
        self.slots[Self::slot(key)] = Some((id, key, value));
    }
}
