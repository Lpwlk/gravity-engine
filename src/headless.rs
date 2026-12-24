//! A window-less wgpu device, for tests and benchmarks.

use eframe::wgpu;

/// Limits that let the storage buffers grow to millions of bodies (within what the adapter offers).
pub fn limits_for(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let supported = adapter.limits();
    wgpu::Limits {
        max_storage_buffer_binding_size: supported.max_storage_buffer_binding_size,
        max_buffer_size: supported.max_buffer_size,
        max_texture_dimension_2d: 8192.min(supported.max_texture_dimension_2d),
        ..wgpu::Limits::default()
    }
}

/// Optional features worth having: GPU timestamps measure physics time precisely.
pub fn features_for(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features() & wgpu::Features::TIMESTAMP_QUERY
}

/// `None` when no GPU adapter is available.
pub fn device() -> Option<(wgpu::Device, wgpu::Queue, wgpu::AdapterInfo)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()?;
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("headless"),
        required_limits: limits_for(&adapter),
        required_features: features_for(&adapter),
        ..Default::default()
    }))
    .ok()?;
    Some((device, queue, info))
}
