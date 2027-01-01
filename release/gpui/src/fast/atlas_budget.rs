// Modified by Longbridge for gpui-fast.
//! LRU/generation eviction for glyph and SVG tiles in [`AtlasState`], plus a cap
//! on `TextSystem::raster_bounds`.
//!
//! Images are already budgeted by [`crate::fast::image_budget`] and explicit
//! `Window::drop_image` calls. Glyphs and SVGs previously stayed in `AtlasState`
//! forever — switching outputs or fractional scales permanently pinned every old
//! scale's 1024×1024 atlas pages in VRAM.

use collections::{FxHashMap, FxHashSet};

use crate::{AtlasBackend, AtlasKey, AtlasState, AtlasTextureKind, Bounds, DevicePixels, RenderGlyphParams};

/// An atlas tile uniquely identified by its texture kind, page index, and tile id.
pub type FastTileRef = (AtlasTextureKind, u32, u32);

/// Maximum number of cached glyph raster bounds in `TextSystem::raster_bounds`.
pub(crate) const MAX_RASTER_BOUNDS: usize = 16_384;

/// Per-atlas LRU timestamps for evictable keys (`AtlasKey::Glyph` and `AtlasKey::Svg`).
#[derive(Default)]
pub(crate) struct AtlasLru {
    tick: u64,
    last_use: FxHashMap<AtlasKey, u64>,
}

fn is_evictable(key: &AtlasKey) -> bool {
    matches!(key, AtlasKey::Glyph(_) | AtlasKey::Svg(_))
}

impl AtlasLru {
    pub(crate) fn note(&mut self, key: &AtlasKey) {
        if !is_evictable(key) {
            return;
        }
        self.tick = self.tick.wrapping_add(1);
        if let Some(slot) = self.last_use.get_mut(key) {
            *slot = self.tick;
        } else {
            self.last_use.insert(key.clone(), self.tick);
        }
    }

    pub(crate) fn remove(&mut self, key: &AtlasKey) {
        self.last_use.remove(key);
    }

    pub(crate) fn clear(&mut self) {
        self.last_use.clear();
        self.tick = 0;
    }

    pub(crate) fn len(&self) -> usize {
        self.last_use.len()
    }
}

impl<Backend> AtlasState<Backend> {
    /// Number of currently cached glyph and SVG tiles in this atlas.
    #[doc(hidden)]
    pub fn fast_glyph_svg_count(&self) -> usize {
        self.fast_lru.len()
    }

    /// Total number of cached tiles of all kinds in this atlas.
    #[doc(hidden)]
    pub fn fast_total_tile_count(&self) -> usize {
        self.tiles_by_key.len()
    }
}

impl<Backend: AtlasBackend> AtlasState<Backend> {
    /// Evicts least-recently-used `Glyph` and `Svg` tiles that are NOT referenced in `in_use`
    /// until at most `keep_limit` glyph/SVG tiles remain (or all remaining tiles are in use).
    #[doc(hidden)]
    pub fn fast_evict_lru_glyphs_and_svgs(
        &mut self,
        in_use: &FxHashSet<FastTileRef>,
        keep_limit: usize,
    ) -> usize {
        let count = self.fast_lru.len();
        if count <= keep_limit {
            return 0;
        }
        let target_remove = count - keep_limit;

        let mut candidates: Vec<(u64, AtlasKey)> = self
            .fast_lru
            .last_use
            .iter()
            .filter(|(key, _)| {
                self.tiles_by_key.get(*key).is_some_and(|tile| {
                    !in_use.contains(&(tile.texture_id.kind, tile.texture_id.index, tile.tile_id.0))
                })
            })
            .map(|(key, &ts)| (ts, key.clone()))
            .collect();

        if candidates.is_empty() {
            return 0;
        }
        candidates.sort_unstable_by_key(|(ts, _)| *ts);

        let mut evicted = 0;
        for (_, key) in candidates.into_iter().take(target_remove) {
            self.fast_lru.remove(&key);
            if let Some(tile) = self.tiles_by_key.remove(&key) {
                self.backend.remove(tile);
                evicted += 1;
            }
        }
        evicted
    }

    /// When all in-use glyph tiles in the last rendered frame share a single `scale_factor`,
    /// evicts every unused `AtlasKey::Glyph` cached for a *different* `scale_factor`.
    /// This immediately reclaims old-scale VRAM pages after a display scale switch.
    #[doc(hidden)]
    pub fn fast_evict_other_scale_glyphs(&mut self, in_use: &FxHashSet<FastTileRef>) -> usize {
        let mut active_scale: Option<u32> = None;
        for (key, tile) in &self.tiles_by_key {
            let AtlasKey::Glyph(params) = key else {
                continue;
            };
            if !in_use.contains(&(tile.texture_id.kind, tile.texture_id.index, tile.tile_id.0)) {
                continue;
            }
            let bits = params.scale_factor.to_bits();
            match active_scale {
                None => active_scale = Some(bits),
                Some(prev) if prev == bits => {}
                // Multiple scales actively drawn in the same frame — do not evict by scale.
                Some(_) => return 0,
            }
        }
        let Some(active_scale) = active_scale else {
            return 0;
        };

        let stale: Vec<AtlasKey> = self
            .tiles_by_key
            .iter()
            .filter_map(|(key, tile)| {
                let AtlasKey::Glyph(params) = key else {
                    return None;
                };
                if params.scale_factor.to_bits() == active_scale {
                    return None;
                }
                if in_use.contains(&(tile.texture_id.kind, tile.texture_id.index, tile.tile_id.0)) {
                    return None;
                }
                Some(key.clone())
            })
            .collect();

        let mut evicted = 0;
        for key in stale {
            self.fast_lru.remove(&key);
            if let Some(tile) = self.tiles_by_key.remove(&key) {
                self.backend.remove(tile);
                evicted += 1;
            }
        }
        evicted
    }
}

/// Inserts into `TextSystem::raster_bounds` while keeping the map bounded at [`MAX_RASTER_BOUNDS`].
pub(crate) fn insert_raster_bounds(
    map: &mut FxHashMap<RenderGlyphParams, Bounds<DevicePixels>>,
    params: RenderGlyphParams,
    bounds: Bounds<DevicePixels>,
) {
    if map.len() >= MAX_RASTER_BOUNDS {
        map.clear();
    }
    map.insert(params, bounds);
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use anyhow::Result;
    use collections::FxHashSet;

    use super::{MAX_RASTER_BOUNDS, insert_raster_bounds};
    use crate::{
        AtlasBackend, AtlasKey, AtlasState, AtlasTextureId, AtlasTextureKind, AtlasTile, Bounds,
        DevicePixels, FontId, GlyphId, ImageId, Point, RenderGlyphParams, RenderImageParams,
        RenderSvgParams, SharedString, Size, TileId, point, size,
    };

    #[derive(Default)]
    struct CountingBackend {
        next_id: u32,
        live: FxHashSet<(AtlasTextureKind, u32, u32)>,
        removed: usize,
    }

    impl AtlasBackend for CountingBackend {
        fn insert(
            &mut self,
            kind: AtlasTextureKind,
            tile_size: Size<DevicePixels>,
            _bytes: &[u8],
        ) -> Result<AtlasTile> {
            let id = self.next_id;
            self.next_id += 1;
            let tile = AtlasTile {
                texture_id: AtlasTextureId { index: 0, kind },
                tile_id: TileId(id),
                padding: 0,
                bounds: Bounds {
                    origin: Point::default(),
                    size: tile_size,
                },
            };
            self.live.insert((kind, 0, id));
            Ok(tile)
        }

        fn remove(&mut self, tile: AtlasTile) {
            self.live
                .remove(&(tile.texture_id.kind, tile.texture_id.index, tile.tile_id.0));
            self.removed += 1;
        }
    }

    fn glyph_key(glyph: u32, scale_factor: f32) -> AtlasKey {
        AtlasKey::Glyph(RenderGlyphParams {
            font_id: FontId(0),
            glyph_id: GlyphId(glyph),
            font_size: crate::px(14.0),
            subpixel_variant: Point::default(),
            scale_factor,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        })
    }

    fn svg_key(name: &str) -> AtlasKey {
        AtlasKey::Svg(RenderSvgParams {
            path: SharedString::from(name.to_string()),
            size: size(DevicePixels(16), DevicePixels(16)),
        })
    }

    fn image_key(id: usize) -> AtlasKey {
        AtlasKey::Image(RenderImageParams {
            image_id: ImageId(id),
            frame_index: 0,
        })
    }

    fn insert(state: &mut AtlasState<CountingBackend>, key: AtlasKey) -> AtlasTile {
        state
            .get_or_insert_with(key, &mut || {
                Ok(Some((
                    size(DevicePixels(8), DevicePixels(8)),
                    Cow::Borrowed(&[1u8; 64]),
                )))
            })
            .unwrap()
            .unwrap()
    }

    #[test]
    fn evicts_lru_glyphs_and_svgs_while_preserving_in_use_and_images() {
        let mut state = AtlasState::new(CountingBackend::default());

        let g1 = insert(&mut state, glyph_key(1, 1.0));
        let _g2 = insert(&mut state, glyph_key(2, 1.0));
        let _s1 = insert(&mut state, svg_key("a.svg"));
        let _img = insert(&mut state, image_key(99));

        // Touch g1 so it is the newest, and mark it in use too.
        let _ = insert(&mut state, glyph_key(1, 1.0));
        let mut in_use = FxHashSet::default();
        in_use.insert((g1.texture_id.kind, g1.texture_id.index, g1.tile_id.0));

        assert_eq!(state.fast_glyph_svg_count(), 3);
        let evicted = state.fast_evict_lru_glyphs_and_svgs(&in_use, 1);
        assert_eq!(evicted, 2);
        assert_eq!(state.fast_glyph_svg_count(), 1);
        assert!(state.contains(&glyph_key(1, 1.0)));
        assert!(!state.contains(&glyph_key(2, 1.0)));
        assert!(!state.contains(&svg_key("a.svg")));
        // Images must never be touched by glyph/SVG eviction.
        assert!(state.contains(&image_key(99)));
        assert_eq!(state.backend.removed, 2);
    }

    #[test]
    fn evicts_stale_scale_glyphs_on_scale_switch() {
        let mut state = AtlasState::new(CountingBackend::default());

        let _old_a = insert(&mut state, glyph_key(1, 1.0));
        let _old_b = insert(&mut state, glyph_key(2, 1.0));
        let new_a = insert(&mut state, glyph_key(1, 2.0));

        let mut in_use = FxHashSet::default();
        in_use.insert((new_a.texture_id.kind, new_a.texture_id.index, new_a.tile_id.0));

        let evicted = state.fast_evict_other_scale_glyphs(&in_use);
        assert_eq!(evicted, 2);
        assert!(!state.contains(&glyph_key(1, 1.0)));
        assert!(!state.contains(&glyph_key(2, 1.0)));
        assert!(state.contains(&glyph_key(1, 2.0)));
        assert_eq!(state.backend.live.len(), 1);
    }

    #[test]
    fn raster_bounds_cache_stays_bounded() {
        let mut map = collections::FxHashMap::default();
        let bounds = Bounds {
            origin: point(DevicePixels(0), DevicePixels(0)),
            size: size(DevicePixels(8), DevicePixels(12)),
        };
        for i in 0..(MAX_RASTER_BOUNDS + 10) {
            let AtlasKey::Glyph(params) = glyph_key(i as u32, 1.0) else {
                unreachable!();
            };
            insert_raster_bounds(&mut map, params, bounds);
        }
        assert!(map.len() <= MAX_RASTER_BOUNDS);
    }
}
