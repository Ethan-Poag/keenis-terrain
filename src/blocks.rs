// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ethan Poag.
//! The blocks and biomes the parity rules ([`crate::surface_rules`], [`crate::trees`],
//! [`crate::seaweed`]) can name.

macro_rules! named_enum {
    (
        $(#[$meta:meta])*
        $name:ident { $($variant:ident => $text:literal,)* }
        $(extra { $($xvariant:ident => $xtext:literal,)* })?
    ) => {
        $(#[$meta])*
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum $name {
            $($variant,)*
            $($($xvariant,)*)?
        }

        impl $name {
            /// Every variant, in declaration order.
            pub const ALL: [$name; Self::COUNT] = [$(Self::$variant,)* $($(Self::$xvariant,)*)?];

            const COUNT: usize = [$(Self::$variant,)* $($(Self::$xvariant,)*)?].len();

            /// The namespaced name, e.g. `minecraft:grass_block`.
            #[must_use]
            #[inline]
            pub const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => concat!("minecraft:", $text),)*
                    $($(Self::$xvariant => concat!("minecraft:", $xtext),)*)?
                }
            }
        }
    };
}

named_enum! {
    /// A block the surface rules can return.
    Block {
        Air => "air",
        Water => "water",
        GrassBlock => "grass_block",
        Dirt => "dirt",
        CoarseDirt => "coarse_dirt",
        Podzol => "podzol",
        Mycelium => "mycelium",
        Mud => "mud",
        MossBlock => "moss_block",
        Sand => "sand",
        RedSand => "red_sand",
        Gravel => "gravel",
        Clay => "clay",
        Stone => "stone",
        Andesite => "andesite",
        Diorite => "diorite",
        Granite => "granite",
        Tuff => "tuff",
        Deepslate => "deepslate",
        Calcite => "calcite",
        DripstoneBlock => "dripstone_block",
        SnowBlock => "snow_block",
        PowderSnow => "powder_snow",
        PackedIce => "packed_ice",
        Ice => "ice",
        Terracotta => "terracotta",
        WhiteTerracotta => "white_terracotta",
        OrangeTerracotta => "orange_terracotta",
        YellowTerracotta => "yellow_terracotta",
        BrownTerracotta => "brown_terracotta",
        RedTerracotta => "red_terracotta",
        LightGrayTerracotta => "light_gray_terracotta",
        Sandstone => "sandstone",
        RedSandstone => "red_sandstone",
        CoalOre => "coal_ore",
    }
}

impl Block {
    /// Parses a block name, with or without the `minecraft:` prefix.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Block> {
        let bare = name.strip_prefix("minecraft:").unwrap_or(name);
        Self::ALL
            .into_iter()
            .find(|b| b.name().strip_prefix("minecraft:") == Some(bare))
    }

    /// Stone-like blocks (what [`crate::surface_rules`] stone veins may replace).
    #[must_use]
    #[inline]
    pub const fn is_rock(self) -> bool {
        matches!(
            self,
            Self::Stone
                | Self::Andesite
                | Self::Diorite
                | Self::Granite
                | Self::Tuff
                | Self::Deepslate
                | Self::Calcite
                | Self::DripstoneBlock
                | Self::Gravel
                | Self::CoalOre
        )
    }

    /// Blocks a tree can root in.
    #[must_use]
    #[inline]
    pub const fn is_soil(self) -> bool {
        matches!(
            self,
            Self::GrassBlock
                | Self::Dirt
                | Self::CoarseDirt
                | Self::Podzol
                | Self::MossBlock
                | Self::Mud
                | Self::Mycelium
        )
    }
}

named_enum! {
    /// An overworld biome of the current vanilla data.
    Biome {
        Badlands => "badlands",
        BambooJungle => "bamboo_jungle",
        Beach => "beach",
        BirchForest => "birch_forest",
        CherryGrove => "cherry_grove",
        ColdOcean => "cold_ocean",
        DappledForest => "dappled_forest",
        DarkForest => "dark_forest",
        DeepColdOcean => "deep_cold_ocean",
        DeepDark => "deep_dark",
        DeepFrozenOcean => "deep_frozen_ocean",
        DeepLukewarmOcean => "deep_lukewarm_ocean",
        DeepOcean => "deep_ocean",
        Desert => "desert",
        DripstoneCaves => "dripstone_caves",
        ErodedBadlands => "eroded_badlands",
        FlowerForest => "flower_forest",
        Forest => "forest",
        FrozenOcean => "frozen_ocean",
        FrozenPeaks => "frozen_peaks",
        FrozenRiver => "frozen_river",
        Grove => "grove",
        IceSpikes => "ice_spikes",
        JaggedPeaks => "jagged_peaks",
        Jungle => "jungle",
        LukewarmOcean => "lukewarm_ocean",
        LushCaves => "lush_caves",
        MangroveSwamp => "mangrove_swamp",
        Meadow => "meadow",
        MushroomFields => "mushroom_fields",
        Ocean => "ocean",
        OldGrowthBirchForest => "old_growth_birch_forest",
        OldGrowthPineTaiga => "old_growth_pine_taiga",
        OldGrowthSpruceTaiga => "old_growth_spruce_taiga",
        PaleGarden => "pale_garden",
        Plains => "plains",
        River => "river",
        Savanna => "savanna",
        SavannaPlateau => "savanna_plateau",
        SnowyBeach => "snowy_beach",
        SnowyPlains => "snowy_plains",
        SnowySlopes => "snowy_slopes",
        SnowyTaiga => "snowy_taiga",
        SparseJungle => "sparse_jungle",
        StonyPeaks => "stony_peaks",
        StonyShore => "stony_shore",
        SulfurCaves => "sulfur_caves",
        SunflowerPlains => "sunflower_plains",
        Swamp => "swamp",
        Taiga => "taiga",
        WarmOcean => "warm_ocean",
        WindsweptForest => "windswept_forest",
        WindsweptGravellyHills => "windswept_gravelly_hills",
        WindsweptHills => "windswept_hills",
        WindsweptSavanna => "windswept_savanna",
        WoodedBadlands => "wooded_badlands",
    }
    extra {
        Other => "other",
    }
}

impl Biome {
    /// Parses a biome name, with or without the `minecraft:` prefix. Unknown names are
    /// [`Biome::Other`].
    #[must_use]
    pub fn from_name(name: &str) -> Biome {
        let bare = name.strip_prefix("minecraft:").unwrap_or(name);
        Self::ALL
            .into_iter()
            .find(|b| b.name().strip_prefix("minecraft:") == Some(bare))
            .unwrap_or(Biome::Other)
    }

    /// Any of the ocean biomes.
    #[must_use]
    #[inline]
    pub const fn is_ocean(self) -> bool {
        matches!(
            self,
            Self::Ocean
                | Self::DeepOcean
                | Self::ColdOcean
                | Self::DeepColdOcean
                | Self::FrozenOcean
                | Self::DeepFrozenOcean
                | Self::LukewarmOcean
                | Self::DeepLukewarmOcean
                | Self::WarmOcean
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        assert_eq!(Block::ALL.len(), 35);
        assert_eq!(Biome::ALL.len(), 57);
        for b in Block::ALL {
            assert_eq!(Block::from_name(b.name()), Some(b));
            assert_eq!(Block::from_name(&b.name()["minecraft:".len()..]), Some(b));
        }
        for b in Biome::ALL {
            assert_eq!(Biome::from_name(b.name()), b);
        }
        assert_eq!(Block::GrassBlock.name(), "minecraft:grass_block");
        assert_eq!(Biome::from_name("minecraft:made_up"), Biome::Other);
        assert_eq!(Block::from_name("made_up"), None);
        assert_eq!(Biome::from_name("swamp"), Biome::Swamp);
    }

    #[test]
    fn discriminants_are_dense_and_classes_are_disjoint() {
        for (i, b) in Block::ALL.into_iter().enumerate() {
            assert_eq!(b as usize, i);
            assert!(!(b.is_rock() && b.is_soil()));
        }
        for (i, b) in Biome::ALL.into_iter().enumerate() {
            assert_eq!(b as usize, i);
        }
        assert!(Block::Stone.is_rock() && Block::Gravel.is_rock() && Block::Podzol.is_soil());
        assert!(Biome::DeepFrozenOcean.is_ocean() && !Biome::River.is_ocean());
    }
}
