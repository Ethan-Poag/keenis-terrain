//! Shared test harness for `keenis-worldgen` integration tests:
//! `MockPalette`, `MockChunk` (lifted from `islands::tests`), a deterministic `Noise3` stub,
//! and an FNV-1a 64-bit hasher.

#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

use keenis_terrain::blocks::{Biome, Block};
use keenis_terrain::hash::{hash3, mix64, unit};
use keenis_worldgen::SEA_TOP;
use keenis_worldgen::host::{BlockPalette, ChunkWriter, Noise3, OreKind, StateId, VineSide};

/// Lowest block Y of a [`MockChunk`].
pub const MIN_Y: i32 = -64;
/// Total vertical height of a [`MockChunk`] in blocks.
pub const HEIGHT: i32 = 2096;
/// Stone sea floor Y of a freshly initialised [`MockChunk`].
pub const FLOOR: i32 = 30;
/// Base state id for water levels (`WATER0 + level`).
pub const WATER0: StateId = 200;

/// Mock state ids for weathering blocks, plants, ores and sugar cane.
pub const COBBLE: StateId = 150;
pub const MOSSY_COBBLE: StateId = 151;
pub const ROOTED: StateId = 152;
pub const ROOTS: StateId = 153;
/// Cave vines are `CAVE + 2 * berries + tip`.
pub const CAVE: StateId = 160;
/// Vines are `VINE + side` (`N, S, E, W`).
pub const VINE: StateId = 170;
pub const CANE: StateId = 180;
/// Ores are `ORE + 2 * (kind as u16) + deepslate`.
pub const ORE: StateId = 300;

fn is_plant(id: StateId) -> bool {
    id == ROOTS || id == CANE || (CAVE..CAVE + 4).contains(&id) || (VINE..VINE + 4).contains(&id)
}

/// Minimal deterministic [`BlockPalette`]: air is 0, Keenis blocks are `1 + index`, water levels
/// are `WATER0 + level`, and weathering blocks, plants, ores and sugar cane have distinct ids.
#[derive(Clone, Copy, Debug, Default)]
pub struct MockPalette;

impl BlockPalette for MockPalette {
    fn state(&self, block: Block) -> StateId {
        if block == Block::Air {
            0
        } else {
            1 + StateId::from(block as u8)
        }
    }

    fn water(&self, level: u8) -> StateId {
        WATER0 + StateId::from(level)
    }

    fn is_solid(&self, id: StateId) -> bool {
        id != 0 && !self.is_water(id) && !is_plant(id)
    }

    fn is_water(&self, id: StateId) -> bool {
        id == self.state(Block::Water) || (WATER0..=WATER0 + 8).contains(&id)
    }

    fn default_state_of(&self, id: StateId) -> StateId {
        id
    }

    fn is_stone(&self, id: StateId) -> bool {
        id == self.state(Block::Stone)
    }

    fn cobblestone(&self) -> StateId {
        COBBLE
    }

    fn mossy_cobblestone(&self) -> StateId {
        MOSSY_COBBLE
    }

    fn rooted_dirt(&self) -> StateId {
        ROOTED
    }

    fn hanging_roots(&self) -> Option<StateId> {
        Some(ROOTS)
    }

    fn cave_vines(&self, berries: bool, tip: bool) -> Option<StateId> {
        Some(CAVE + 2 * StateId::from(berries) + StateId::from(tip))
    }

    fn vine(&self, support: VineSide) -> Option<StateId> {
        Some(
            VINE + match support {
                VineSide::North => 0,
                VineSide::South => 1,
                VineSide::East => 2,
                VineSide::West => 3,
            },
        )
    }

    fn is_terracotta_or_red_sandstone(&self, id: StateId) -> bool {
        matches!(
            id,
            x if x == self.state(Block::Terracotta)
                || x == self.state(Block::OrangeTerracotta)
                || x == self.state(Block::YellowTerracotta)
                || x == self.state(Block::BrownTerracotta)
                || x == self.state(Block::RedTerracotta)
                || x == self.state(Block::WhiteTerracotta)
                || x == self.state(Block::LightGrayTerracotta)
                || x == self.state(Block::RedSandstone)
        )
    }

    fn is_cliff_rock(&self, id: StateId) -> bool {
        matches!(
            id,
            x if x == self.state(Block::Stone)
                || x == self.state(Block::Deepslate)
                || x == self.state(Block::Tuff)
                || x == self.state(Block::Andesite)
                || x == self.state(Block::Diorite)
                || x == self.state(Block::Granite)
                || x == self.state(Block::Calcite)
                || x == self.state(Block::DripstoneBlock)
                || x == COBBLE
        )
    }

    fn is_soil(&self, id: StateId) -> bool {
        matches!(
            id,
            x if x == self.state(Block::Dirt)
                || x == self.state(Block::CoarseDirt)
                || x == self.state(Block::GrassBlock)
                || x == self.state(Block::Podzol)
                || x == self.state(Block::Mycelium)
                || x == ROOTED
        )
    }

    fn is_red_sandstone(&self, id: StateId) -> bool {
        id == self.state(Block::RedSandstone)
    }

    fn ore(&self, kind: OreKind, deepslate: bool) -> Option<StateId> {
        Some(ORE + 2 * (kind as StateId) + StateId::from(deepslate))
    }

    fn sugar_cane(&self) -> Option<StateId> {
        Some(CANE)
    }
}

/// The mock world before islands: stone sea floor, sea water up to `SEA_TOP`, air above.
fn initial(y: i32) -> StateId {
    if y <= FLOOR {
        MockPalette.state(Block::Stone)
    } else if y <= SEA_TOP {
        MockPalette.water(0)
    } else {
        0
    }
}

/// Dense mock chunk, indexed `[(lz * 16 + lx) * HEIGHT + (y - MIN_Y)]`.
pub struct MockChunk {
    cx: i32,
    cz: i32,
    data: Vec<StateId>,
}

impl MockChunk {
    /// Allocates a mock chunk at `(cx, cz)` filled with the default sea-floor + ocean + air column.
    #[must_use]
    pub fn new(cx: i32, cz: i32) -> Self {
        let column: Vec<StateId> = (MIN_Y..MIN_Y + HEIGHT).map(initial).collect();
        Self {
            cx,
            cz,
            data: column.repeat(256),
        }
    }

    /// Reuses this chunk's backing buffer for a new `(cx, cz)` coordinate, resetting all blocks.
    pub fn reset(&mut self, cx: i32, cz: i32) {
        self.cx = cx;
        self.cz = cz;
        let col_len = HEIGHT as usize;
        for ly in 0..col_len {
            self.data[ly] = initial(MIN_Y + ly as i32);
        }
        for c in 1..256 {
            let dst = c * col_len;
            self.data.copy_within(0..col_len, dst);
        }
    }

    #[must_use]
    pub fn column(&self, lx: i32, lz: i32) -> &[StateId] {
        let k = ((lz * 16 + lx) * HEIGHT) as usize;
        &self.data[k..k + HEIGHT as usize]
    }

    #[must_use]
    pub fn at(&self, lx: i32, y: i32, lz: i32) -> StateId {
        self.column(lx, lz)[(y - MIN_Y) as usize]
    }

    #[must_use]
    pub fn data(&self) -> &[StateId] {
        &self.data
    }

    #[must_use]
    pub fn digest(&self) -> u64 {
        self.data.iter().enumerate().fold(0, |h, (k, &v)| {
            mix64(h ^ ((k as u64) << 16 | u64::from(v)))
        })
    }
}

impl ChunkWriter for MockChunk {
    fn chunk_x(&self) -> i32 {
        self.cx
    }

    fn chunk_z(&self) -> i32 {
        self.cz
    }

    fn biome(&self, _: i32, _: i32, _: i32) -> Biome {
        Biome::Plains
    }

    fn min_y(&self) -> i32 {
        MIN_Y
    }

    fn height(&self) -> i32 {
        HEIGHT
    }

    fn get(&self, x: i32, y: i32, z: i32) -> StateId {
        debug_assert!((0..16).contains(&x) && (0..16).contains(&z) && (0..HEIGHT).contains(&y));
        self.data[((z * 16 + x) * HEIGHT + y) as usize]
    }

    fn set(&mut self, x: i32, y: i32, z: i32, id: StateId) {
        let ly = y - MIN_Y;
        if (0..HEIGHT).contains(&ly) {
            self.data[(((z & 15) * 16 + (x & 15)) * HEIGHT + ly) as usize] = id;
        }
    }
}

/// Deterministic, platform-independent `Noise3` stub for `keenis:roughness`.
#[derive(Clone, Copy, Debug)]
pub struct StubNoise3 {
    seed: u64,
}

impl StubNoise3 {
    const SALT: u64 = 0x524f_5547_4833_5354;

    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { seed }
    }
}

impl Noise3 for StubNoise3 {
    fn sample(&self, x: f64, y: f64, z: f64) -> f32 {
        let h = hash3(
            self.seed,
            Self::SALT,
            x.floor() as i32,
            y.floor() as i32,
            z.floor() as i32,
        );
        unit(h) * 2.0 - 1.0
    }
}

/// FNV-1a 64-bit streaming digest hasher.
#[derive(Clone, Copy, Debug)]
pub struct Fnv64(u64);

impl Fnv64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    #[must_use]
    pub const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    #[inline]
    pub fn byte(&mut self, b: u8) {
        self.0 = (self.0 ^ u64::from(b)).wrapping_mul(Self::PRIME);
    }

    #[inline]
    pub fn bytes(&mut self, bs: &[u8]) {
        for &b in bs {
            self.byte(b);
        }
    }

    #[inline]
    pub fn u8(&mut self, v: u8) {
        self.byte(v);
    }

    #[inline]
    pub fn bool(&mut self, v: bool) {
        self.byte(u8::from(v));
    }

    #[inline]
    pub fn u16(&mut self, v: u16) {
        self.bytes(&v.to_le_bytes());
    }

    #[inline]
    pub fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }

    #[inline]
    pub fn i32(&mut self, v: i32) {
        self.bytes(&v.to_le_bytes());
    }

    #[inline]
    pub fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }

    #[inline]
    pub fn u128(&mut self, v: u128) {
        self.bytes(&v.to_le_bytes());
    }

    #[inline]
    pub fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }

    #[must_use]
    pub const fn finish(self) -> u64 {
        self.0
    }
}

impl Default for Fnv64 {
    fn default() -> Self {
        Self::new()
    }
}
