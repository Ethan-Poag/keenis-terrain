//! The seam between Keenis worldgen and its host (block palette and chunk storage).

/// A host block state id.
pub type StateId = u16;

/// Maps Keenis blocks and water levels to host state ids.
pub trait BlockPalette {
    /// The default state of a Keenis block.
    fn state(&self, block: keenis_terrain::blocks::Block) -> StateId;
    /// Water with block `level` (`0` source, `1..=7` flowing, `8` falling).
    fn water(&self, level: u8) -> StateId;
    /// Whether the state is solid ground (not air, water, lava or a bubble column).
    fn is_solid(&self, id: StateId) -> bool;
    /// Whether the state is water.
    fn is_water(&self, id: StateId) -> bool;
    /// The default state of the block that owns the state.
    fn default_state_of(&self, id: StateId) -> StateId;
    /// Whether the state belongs to `minecraft:stone`.
    fn is_stone(&self, id: StateId) -> bool;
    /// The default state of cobblestone.
    fn cobblestone(&self) -> StateId;
    /// Whether the state is the default state of terracotta, orange, yellow, brown, red, white or
    /// light gray terracotta, or of red sandstone.
    fn is_terracotta_or_red_sandstone(&self, id: StateId) -> bool;
    /// Whether the state is the default state of stone, deepslate, tuff, andesite, diorite,
    /// granite, calcite, blackstone, dripstone block, cobblestone, smooth basalt or basalt.
    fn is_cliff_rock(&self, id: StateId) -> bool;
    /// Whether the state is the default state of dirt, coarse dirt, grass block, podzol, mycelium
    /// or rooted dirt.
    fn is_soil(&self, id: StateId) -> bool;
    /// Whether the state is the default state of red sandstone.
    fn is_red_sandstone(&self, id: StateId) -> bool;

    // Weathered floating-island blocks that are not Keenis `Block`s. The default bodies are
    // fallbacks so hosts keep compiling before they wire real states: the stone-like ones fall
    // back to the nearest Keenis block, and the plants return `None` ("this host has no such
    // block"), which makes the island writer skip that decoration.

    /// The default state of mossy cobblestone. Fallback: [`Self::cobblestone`].
    fn mossy_cobblestone(&self) -> StateId {
        self.cobblestone()
    }
    /// The default state of rooted dirt. Fallback: dirt.
    fn rooted_dirt(&self) -> StateId {
        self.state(keenis_terrain::blocks::Block::Dirt)
    }
    /// Hanging roots (not waterlogged), if the host has them. Fallback: `None`.
    fn hanging_roots(&self) -> Option<StateId> {
        None
    }
    /// Cave vines: the tip block (`minecraft:cave_vines`) if `tip`, else the body
    /// (`minecraft:cave_vines_plant`), with glow berries if `berries`. Fallback: `None`.
    fn cave_vines(&self, berries: bool, tip: bool) -> Option<StateId> {
        let _ = (berries, tip);
        None
    }
    /// A vine attached only on its `support` side (the side its solid support, or the vine it
    /// hangs from, is on). Fallback: `None`.
    fn vine(&self, support: VineSide) -> Option<StateId> {
        let _ = support;
        None
    }

    // Floating-island ore veins and pond-shore sugar cane. Fallback: `None`, which leaves the
    // rock as is and skips the sugar cane (and the shore notch it stands in).

    /// Default state of the ore of `kind`, or its deepslate variant if `deepslate`.
    /// Fallback: `None` (leave the rock as is).
    fn ore(&self, kind: OreKind, deepslate: bool) -> Option<StateId> {
        let _ = (kind, deepslate);
        None
    }
    /// Default state of sugar cane. Fallback: `None` (skip sugar cane).
    fn sugar_cane(&self) -> Option<StateId> {
        None
    }
}

/// An ore the floating islands place in their rock.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OreKind {
    Coal,
    Copper,
    Iron,
    Gold,
    Redstone,
    Lapis,
    Diamond,
}

/// The side of a vine block its support is on (`north` is `-z`, `east` is `+x`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VineSide {
    North,
    South,
    East,
    West,
}

/// A chunk column store the generator reads and writes.
pub trait ChunkWriter {
    /// The chunk x position.
    fn chunk_x(&self) -> i32;
    /// The chunk z position.
    fn chunk_z(&self) -> i32;
    /// The biome at a world position (`y` is clamped to the chunk).
    fn biome(&self, wx: i32, y: i32, wz: i32) -> keenis_terrain::blocks::Biome;
    /// The lowest block y of the chunk.
    fn min_y(&self) -> i32;
    /// The chunk height in blocks.
    fn height(&self) -> i32;
    /// Reads a state. `x` and `z` are chunk local and `y` is `0..height` (offset from `min_y`).
    fn get(&self, x: i32, y: i32, z: i32) -> StateId;
    /// Writes a state. `x` and `z` are masked to the chunk, `y` is an absolute block y and
    /// writes outside `min_y..min_y + height` are ignored.
    fn set(&mut self, x: i32, y: i32, z: i32, id: StateId);
    /// Whether the 16-block vertical section `section` (0-indexed from `min_y`, covering local
    /// `y` offsets `section * 16..(section + 1) * 16`) is uniformly air across the entire chunk.
    ///
    /// Defaults to `false` (conservative: callers scan block by block). Hosts with paletted
    /// section storage can override this in O(1) so top-down column scans skip air sections.
    fn section_is_uniform_air(&self, section: usize) -> bool {
        let _ = section;
        false
    }
}

/// A 3D noise field (the `keenis:roughness` noise).
pub trait Noise3: Send + Sync {
    /// The noise value at a world position.
    fn sample(&self, x: f64, y: f64, z: f64) -> f32;
}
