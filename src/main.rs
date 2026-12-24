use std::sync::Arc;

use eframe::{egui, egui_wgpu, wgpu};
use gravity_engine::app::{GravityApp, LaunchOptions};
use gravity_engine::headless;
use gravity_engine::sim::presets::Preset;

fn usage() -> String {
    let names: Vec<String> = Preset::ALL.iter().map(|p| p.cli_name()).collect();
    format!(
        "usage: gravity-engine [--preset NAME] [-n BODIES] [--seed SEED] [--chaos COPIES]\n       \
         gravity-engine --bench\n\npresets: {}",
        names.join(", ")
    )
}

fn parse_args() -> Result<Option<LaunchOptions>, String> {
    let mut launch = LaunchOptions {
        preset: Preset::GalaxyCollision,
        n: None,
        seed: 1,
        chaos: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--bench" => return Ok(None),
            "--preset" | "-p" => {
                let v = value()?;
                launch.preset = Preset::from_name(&v).ok_or(format!("unknown preset {v:?}"))?;
            }
            "-n" => launch.n = Some(value()?.parse().map_err(|e| format!("-n: {e}"))?),
            "--seed" => launch.seed = value()?.parse().map_err(|e| format!("--seed: {e}"))?,
            "--chaos" => {
                let copies: usize = value()?.parse().map_err(|e| format!("--chaos: {e}"))?;
                launch.chaos = Some(copies.clamp(8, 1000));
            }
            "-h" | "--help" => return Err(String::new()),
            other => return Err(format!("unexpected argument {other:?}")),
        }
    }
    Ok(Some(launch))
}

fn main() -> eframe::Result {
    let launch = match parse_args() {
        Ok(Some(launch)) => launch,
        Ok(None) => {
            gravity_engine::bench::main();
            return Ok(());
        }
        Err(msg) => {
            if !msg.is_empty() {
                eprintln!("{msg}\n");
            }
            eprintln!("{}", usage());
            std::process::exit(2);
        }
    };

    let mut wgpu_options = egui_wgpu::WgpuConfiguration::default();
    if let egui_wgpu::WgpuSetup::CreateNew(create) = &mut wgpu_options.wgpu_setup {
        create.power_preference = wgpu::PowerPreference::HighPerformance;
        // Ask for the adapter's storage-buffer limits so N can reach the millions.
        create.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
            label: Some("gravity-engine"),
            required_limits: headless::limits_for(adapter),
            required_features: headless::features_for(adapter),
            ..Default::default()
        });
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1500.0, 950.0])
            .with_title("Gravity Engine"),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options,
        ..Default::default()
    };
    eframe::run_native(
        "Gravity Engine",
        options,
        Box::new(|cc| Ok(Box::new(GravityApp::new(cc, launch)))),
    )
}
