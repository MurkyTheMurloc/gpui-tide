// Modified by Longbridge for gpui-fast.
//! O(1) index from `(cosmic_text::fontdb::ID, Weight)` to the first matching
//! `LoadedFont` in `CosmicTextSystemState::loaded_fonts`.
//!
//! Upstream scans `loaded_fonts` linearly in `font_id_for_cosmic_id` on every
//! fallback glyph in `layout_line`. Syncing lazily from `indexed_len` preserves
//! exact first-match ordering (so upright faces always beat synthetic italic
//! twins appended later) without needing hooks at every `loaded_fonts.push`.

use collections::HashMap;
use cosmic_text::Weight as CosmicWeight;
use gpui::FontId;

use crate::cosmic_text_system::{CosmicTextSystemState, LoadedFont};

#[derive(Default)]
pub(crate) struct CosmicFontIndex {
    indexed_len: usize,
    static_by_id: HashMap<cosmic_text::fontdb::ID, FontId>,
    variable_by_id_weight: HashMap<(cosmic_text::fontdb::ID, CosmicWeight), FontId>,
}

impl CosmicFontIndex {
    fn sync(&mut self, loaded_fonts: &[LoadedFont]) {
        if loaded_fonts.len() < self.indexed_len {
            self.static_by_id.clear();
            self.variable_by_id_weight.clear();
            self.indexed_len = 0;
        }
        for (ix, loaded) in loaded_fonts.iter().enumerate().skip(self.indexed_len) {
            let id = loaded.font.id();
            if loaded.wght_coords.is_empty() {
                self.static_by_id.entry(id).or_insert(FontId(ix));
            } else {
                self.variable_by_id_weight
                    .entry((id, loaded.instantiated_weight))
                    .or_insert(FontId(ix));
            }
        }
        self.indexed_len = loaded_fonts.len();
    }

    fn find(
        &mut self,
        loaded_fonts: &[LoadedFont],
        id: cosmic_text::fontdb::ID,
        weight: CosmicWeight,
    ) -> Option<FontId> {
        self.sync(loaded_fonts);
        match (
            self.static_by_id.get(&id).copied(),
            self.variable_by_id_weight.get(&(id, weight)).copied(),
        ) {
            (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }
}

pub(crate) fn lookup(
    state: &mut CosmicTextSystemState,
    id: cosmic_text::fontdb::ID,
    weight: CosmicWeight,
) -> Option<FontId> {
    state.font_index.find(&state.loaded_fonts, id, weight)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CosmicTextSystem;
    use gpui::{Font, FontStyle, FontWeight, PlatformTextSystem as _};

    #[test]
    fn fallback_index_matches_linear_scan_and_prefers_upright_over_synthetic_twin() {
        let system = CosmicTextSystem::new("sans-serif");
        let names = system.all_font_names();
        let Some(family) = names.first().cloned() else {
            return;
        };

        let upright_id = system
            .font_id(&Font {
                family: family.clone().into(),
                weight: FontWeight::NORMAL,
                style: FontStyle::Normal,
                ..Default::default()
            })
            .expect("upright font");
        let _italic_id = system.font_id(&Font {
            family: family.into(),
            weight: FontWeight::NORMAL,
            style: FontStyle::Italic,
            ..Default::default()
        });

        let mut state = system.0.write();
        let db_id = state.loaded_fonts[upright_id.0].font.id();
        let weight = state.loaded_fonts[upright_id.0].instantiated_weight;

        let linear = state
            .loaded_fonts
            .iter()
            .position(|lf| {
                lf.font.id() == db_id
                    && (lf.wght_coords.is_empty() || lf.instantiated_weight == weight)
            })
            .map(FontId);
        let indexed = lookup(&mut state, db_id, weight);
        assert_eq!(indexed, linear);
        assert_eq!(indexed, Some(upright_id));
    }
}
