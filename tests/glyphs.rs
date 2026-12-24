//! Every symbol the UI uses must be drawable: SF Pro / SF Mono first, then macOS's own fallback
//! fonts through eframe's `system_fonts` provider.

use std::sync::Arc;

use eframe::egui;
use egui_system_font_provider::SystemFontProvider;

/// Every non-ASCII character in the UI's strings (playback icons are drawn, not typed).
const UI_SYMBOLS: &str = "²·éεπ–→⇄−≈≥☉⟲₀|";

#[test]
fn ui_symbols_have_glyphs() {
    let ctx = egui::Context::default();
    gravity_engine::app::install_system_fonts(&ctx);
    let body = egui::FontId::proportional(13.0);
    let mut bundled_missing = String::new();
    let mut out = ctx.run_ui(Default::default(), |ui| {
        ui.fonts_mut(|f| {
            bundled_missing = UI_SYMBOLS
                .chars()
                .filter(|&c| !f.has_glyph(&body, c))
                .collect()
        });
    });
    out.textures_delta.clear();
    eprintln!("not in the installed fonts: {bundled_missing:?}");
    ctx.add_font_provider(Arc::new(SystemFontProvider::new()));
    let mut missing = Vec::new();
    for family in [
        egui::FontId::proportional(13.0),
        egui::FontId::monospace(12.0),
    ] {
        let mut out = ctx.run_ui(Default::default(), |ui| {
            ui.fonts_mut(|fonts| {
                for c in UI_SYMBOLS.chars() {
                    if !fonts.has_glyph(&family, c) {
                        missing.push((c, family.family.clone()));
                    }
                }
            });
        });
        out.textures_delta.clear();
    }
    let mut discovered = Vec::new();
    let mut out = ctx.run_ui(Default::default(), |ui| {
        ui.fonts(|f| {
            discovered = f
                .discovered_fonts()
                .iter()
                .map(|d| d.name.clone())
                .collect()
        });
    });
    out.textures_delta.clear();
    eprintln!("fallback fonts pulled in: {discovered:?}");
    assert!(missing.is_empty(), "no glyph for {missing:?}");
    // Colour emoji in a toolbar look out of place next to SF Pro: symbols must be monochrome.
    assert!(
        !discovered.iter().any(|name| name.contains("Emoji")),
        "a UI symbol fell back to an emoji font: {discovered:?}"
    );
}
