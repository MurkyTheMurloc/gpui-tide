// Modified by Longbridge for gpui-fast.
//! Atlas size guards, LRU/scale eviction for glyph & SVG tiles, and pending glyph image cap.
//!
//! - [`fits`] prevents upstream's 1 GiB/frame OOM loop on oversized tiles.
//! - [`AtlasEvictor`] collects the tiles actually drawn by each frame and evicts
//!   unused glyph/SVG tiles when scale changes, when active caches exceed
//!   [`ACTIVE_SOFT_CAP`], or when the window goes idle (`release_idle_targets`).
//! - [`insert_pending_glyph_image`] caps `CosmicTextSystem::pending_glyph_images`
//!   and avoids inserting degenerate zero-width/zero-height images.

use collections::{FxHashMap, FxHashSet};
use gpui::{AtlasTextureKind, Bounds, DevicePixels, RenderGlyphParams, Scene, Size};

use crate::WgpuAtlas;

type TileRef = (AtlasTextureKind, u32, u32);

/// Maximum glyph/SVG tiles retained during active rendering before LRU eviction runs.
pub(crate) const ACTIVE_SOFT_CAP: usize = 4_096;
/// Target glyph/SVG tile count after an active LRU eviction pass.
pub(crate) const ACTIVE_TARGET: usize = 3_072;
/// Target glyph/SVG tile count retained on idle (in-use tiles are always preserved).
pub(crate) const IDLE_KEEP_TILES: usize = 1_024;
/// Maximum pending rasterized glyph images waiting between `raster_bounds` and `rasterize_glyph`.
pub(crate) const MAX_PENDING_GLYPH_IMAGES: usize = 1_024;

/// Whether a tile of `size` can fit in a texture no bigger than
/// `max_texture_size` on each side.
pub(crate) fn fits(size: Size<DevicePixels>, max_texture_size: u32) -> bool {
    let max = i64::from(max_texture_size);
    i64::from(size.width.0) <= max && i64::from(size.height.0) <= max
}

/// Inserts a freshly rasterized glyph image into `pending_glyph_images` only when
/// both dimensions are non-zero, capping the map to avoid leaks on unpaired calls.
pub(crate) fn insert_pending_glyph_image<V>(
    pending: &mut FxHashMap<RenderGlyphParams, V>,
    params: RenderGlyphParams,
    bounds: Bounds<DevicePixels>,
    image: V,
) {
    if bounds.size.width.0 <= 0 || bounds.size.height.0 <= 0 {
        return;
    }
    if pending.len() >= MAX_PENDING_GLYPH_IMAGES {
        pending.clear();
    }
    pending.insert(params, image);
}

/// Tracks which atlas tiles were drawn by the most recent frame so stale glyph/SVG
/// tiles (especially from previous display scales) can be evicted safely.
#[derive(Default)]
pub(crate) struct AtlasEvictor {
    in_use: FxHashSet<TileRef>,
}

fn collect_scene_tiles(scene: &Scene, out: &mut FxHashSet<TileRef>) {
    for sprite in &scene.monochrome_sprites {
        out.insert((
            sprite.tile.texture_id.kind,
            sprite.tile.texture_id.index,
            sprite.tile.tile_id.0,
        ));
    }
    for sprite in &scene.subpixel_sprites {
        out.insert((
            sprite.tile.texture_id.kind,
            sprite.tile.texture_id.index,
            sprite.tile.tile_id.0,
        ));
    }
    for sprite in &scene.polychrome_sprites {
        out.insert((
            sprite.tile.texture_id.kind,
            sprite.tile.texture_id.index,
            sprite.tile.tile_id.0,
        ));
    }
    for frame in &scene.layers.frames {
        if let Some(child) = frame.content.scene() {
            collect_scene_tiles(child, out);
        }
    }
}

fn record_atlas_stats(atlas: &WgpuAtlas, globals_capacity: usize) {
    let lock = atlas.0.lock();
    let pages = [
        AtlasTextureKind::Monochrome,
        AtlasTextureKind::Subpixel,
        AtlasTextureKind::Polychrome,
    ]
    .into_iter()
    .map(|kind| {
        lock.backend.storage[kind]
            .textures
            .iter()
            .filter(|t| t.is_some())
            .count()
    })
    .sum();
    let tiles = lock.fast_total_tile_count();
    drop(lock);
    gpui::frame_stats::record_renderer_stats(pages, tiles, globals_capacity);
}

impl AtlasEvictor {
    /// Records tiles referenced by `scene`, evicts stale glyph/SVG tiles when safe,
    /// and reports atlas/globals gauges when `GPUI_FRAME_STATS` is enabled.
    pub(crate) fn after_render(&mut self, atlas: &WgpuAtlas, scene: &Scene, globals_capacity: usize) {
        self.in_use.clear();
        collect_scene_tiles(scene, &mut self.in_use);

        let stats_enabled = gpui::frame_stats::enabled();

        // When scroll layers are active, off-screen layer records in GPUI may still
        // reference tiles not present in this frame's `scene`. Wait until idle (when
        // `TileCache::clear` has dropped scroll layers) or a layer-free frame (e.g.
        // immediately after a scale switch, which invalidates all scroll layers).
        if !scene.layers.frames.is_empty() {
            if stats_enabled {
                record_atlas_stats(atlas, globals_capacity);
            }
            return;
        }

        let mut lock = atlas.0.lock();
        lock.fast_evict_other_scale_glyphs(&self.in_use);
        if lock.fast_glyph_svg_count() > ACTIVE_SOFT_CAP {
            lock.fast_evict_lru_glyphs_and_svgs(&self.in_use, ACTIVE_TARGET);
        }
        if stats_enabled {
            let pages = [
                AtlasTextureKind::Monochrome,
                AtlasTextureKind::Subpixel,
                AtlasTextureKind::Polychrome,
            ]
            .into_iter()
            .map(|kind| {
                lock.backend.storage[kind]
                    .textures
                    .iter()
                    .filter(|t| t.is_some())
                    .count()
            })
            .sum();
            let tiles = lock.fast_total_tile_count();
            drop(lock);
            gpui::frame_stats::record_renderer_stats(pages, tiles, globals_capacity);
        }
    }

    /// Reclaims stale glyph/SVG tiles once the window has gone idle and scroll-layer
    /// tiles have been cleared.
    pub(crate) fn on_idle(&mut self, atlas: &WgpuAtlas) {
        let mut lock = atlas.0.lock();
        lock.fast_evict_other_scale_glyphs(&self.in_use);
        lock.fast_evict_lru_glyphs_and_svgs(&self.in_use, IDLE_KEEP_TILES);
    }
}

#[cfg(test)]
mod tests {
    use collections::FxHashMap;
    use gpui::{Bounds, DevicePixels, FontId, GlyphId, Point, RenderGlyphParams, Size, point, size};

    use super::{MAX_PENDING_GLYPH_IMAGES, fits, insert_pending_glyph_image};

    fn tile(width: i32, height: i32) -> Size<DevicePixels> {
        gpui::size(DevicePixels(width), DevicePixels(height))
    }

    fn glyph_params(id: u32) -> RenderGlyphParams {
        RenderGlyphParams {
            font_id: FontId(0),
            glyph_id: GlyphId(id),
            font_size: gpui::px(14.0),
            subpixel_variant: Point::default(),
            scale_factor: 1.0,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        }
    }

    #[test]
    fn a_tile_over_the_limit_on_either_side_never_fits() {
        assert!(!fits(tile(32768, 16384), 16384));
        assert!(!fits(tile(16385, 1), 16384));
        assert!(!fits(tile(1, 8193), 8192));
    }

    #[test]
    fn a_tile_up_to_the_limit_fits() {
        assert!(fits(tile(16384, 16384), 16384));
        assert!(fits(tile(1920, 1080), 8192));
        assert!(fits(tile(1, 1), 2048));
    }

    #[test]
    fn pending_glyph_images_skips_degenerate_bounds_and_caps_growth() {
        let mut pending = FxHashMap::default();
        // Non-zero origin with zero width is `!bounds.is_zero()` but cannot be rasterized.
        let degenerate = Bounds {
            origin: point(DevicePixels(4), DevicePixels(0)),
            size: size(DevicePixels(0), DevicePixels(10)),
        };
        insert_pending_glyph_image(&mut pending, glyph_params(0), degenerate, 1u8);
        assert!(pending.is_empty());

        let valid = Bounds {
            origin: point(DevicePixels(0), DevicePixels(0)),
            size: size(DevicePixels(8), DevicePixels(10)),
        };
        for i in 0..(MAX_PENDING_GLYPH_IMAGES + 5) {
            insert_pending_glyph_image(&mut pending, glyph_params(i as u32), valid, 1u8);
        }
        assert!(pending.len() <= MAX_PENDING_GLYPH_IMAGES);
    }
}
