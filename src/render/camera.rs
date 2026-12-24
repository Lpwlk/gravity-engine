use glam::{DVec3, Mat4, Vec3, Vec4};

use crate::sim::Body;

/// Orbit camera around `origin = follow body position + offset`, Z up.
///
/// Following is resolved on the GPU from the live position buffer, so a followed body never
/// jitters even when the CPU-side copy of the state lags behind.
#[derive(Clone, Debug)]
pub struct Camera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub offset: Vec3,
    pub follow: Option<usize>,
    pub fov_y: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            yaw: -1.2,
            pitch: 0.5,
            distance: 5.0,
            offset: Vec3::ZERO,
            follow: None,
            fov_y: 45f32.to_radians(),
        }
    }
}

impl Camera {
    /// Unit vector from the target towards the eye.
    pub fn eye_dir(&self) -> Vec3 {
        let (sp, cp) = self.pitch.sin_cos();
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(cp * cy, cp * sy, sp)
    }

    /// View-projection for positions already expressed relative to the camera target.
    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let view = look_at_rh(self.eye_dir() * self.distance, Vec3::ZERO, Vec3::Z);
        let proj = perspective_infinite_rh(self.fov_y, aspect.max(1e-3), self.distance * 1e-4);
        proj * view
    }

    /// Pixels per unit length at unit distance, for a viewport `height_px` tall.
    pub fn focal_px(&self, height_px: f32) -> f32 {
        height_px / (2.0 * (0.5 * self.fov_y).tan())
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.008;
        self.pitch = (self.pitch + dy * 0.008).clamp(-1.55, 1.55);
    }

    pub fn zoom(&mut self, factor: f32) {
        self.distance = (self.distance * factor).clamp(1e-6, 1e7);
    }

    /// Drag the scene by a screen-space delta.
    pub fn pan(&mut self, dx: f32, dy: f32, height_px: f32) {
        let forward = -self.eye_dir();
        let right = forward.cross(Vec3::Z).try_normalize().unwrap_or(Vec3::X);
        let up = right.cross(forward);
        let units_per_px = self.distance / self.focal_px(height_px);
        self.offset += (-right * dx + up * dy) * units_per_px;
    }

    /// World-space camera target, from the CPU-side copy of the state.
    pub fn origin(&self, bodies: &[Body]) -> DVec3 {
        let base = self
            .follow
            .and_then(|i| bodies.get(i))
            .map_or(DVec3::ZERO, |b| b.pos);
        base + self.offset.as_dvec3()
    }

    /// Start following `index` (or stop), keeping the view where it is.
    pub fn set_follow(&mut self, index: Option<usize>, bodies: &[Body]) {
        let here = self.origin(bodies);
        self.follow = index;
        let base = index
            .and_then(|i| bodies.get(i))
            .map_or(DVec3::ZERO, |b| b.pos);
        self.offset = (here - base).as_vec3();
    }

    /// Centre on `index` and follow it.
    pub fn focus(&mut self, index: usize) {
        self.follow = Some(index);
        self.offset = Vec3::ZERO;
    }

    /// Screen position (pixels from the viewport's top-left) of a world point.
    pub fn project(&self, world: DVec3, origin: DVec3, size: [f32; 2]) -> Option<[f32; 2]> {
        let c = self.view_proj(size[0] / size[1]) * (world - origin).as_vec3().extend(1.0);
        if c.w <= 0.0 {
            return None;
        }
        Some([
            (c.x / c.w * 0.5 + 0.5) * size[0],
            (0.5 - c.y / c.w * 0.5) * size[1],
        ])
    }

    /// Closest live body within `radius_px` of a screen position.
    pub fn pick(
        &self,
        bodies: &[Body],
        screen: [f32; 2],
        size: [f32; 2],
        radius_px: f32,
    ) -> Option<usize> {
        let origin = self.origin(bodies);
        let mut best = None;
        let mut best_d2 = radius_px * radius_px;
        for (i, b) in bodies.iter().enumerate().filter(|(_, b)| b.alive) {
            if let Some(p) = self.project(b.pos, origin, size) {
                let d2 = (p[0] - screen[0]).powi(2) + (p[1] - screen[1]).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = Some(i);
                }
            }
        }
        best
    }
}

/// Right-handed view matrix.
fn look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Mat4 {
    let f = (target - eye).normalize();
    let s = f.cross(up).normalize();
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    )
}

/// Right-handed perspective with an infinite far plane, depth in [0, 1) (wgpu convention).
fn perspective_infinite_rh(fov_y: f32, aspect: f32, near: f32) -> Mat4 {
    let f = 1.0 / (0.5 * fov_y).tan();
    Mat4::from_cols(
        Vec4::new(f / aspect, 0.0, 0.0, 0.0),
        Vec4::new(0.0, f, 0.0, 0.0),
        Vec4::new(0.0, 0.0, -1.0, -1.0),
        Vec4::new(0.0, 0.0, -near, 0.0),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_maps_target_to_centre_and_picks_it() {
        let cam = Camera {
            distance: 10.0,
            ..Default::default()
        };
        let size = [800.0, 600.0];
        let p = cam.project(DVec3::ZERO, DVec3::ZERO, size).unwrap();
        assert!((p[0] - 400.0).abs() < 1e-3 && (p[1] - 300.0).abs() < 1e-3);
        // Depth of the target lies in [0, 1).
        let c = cam.view_proj(size[0] / size[1]) * Vec4::new(0.0, 0.0, 0.0, 1.0);
        assert!(c.z / c.w > 0.0 && c.z / c.w < 1.0);
        // +Z (up) projects above the centre.
        let up = cam.project(DVec3::Z, DVec3::ZERO, size).unwrap();
        assert!(up[1] < 300.0);
        let bodies = vec![
            crate::sim::Body::new("a", 1.0, DVec3::new(3.0, 0.0, 0.0), DVec3::ZERO),
            crate::sim::Body::new("b", 1.0, DVec3::ZERO, DVec3::ZERO),
        ];
        assert_eq!(cam.pick(&bodies, [401.0, 299.0], size, 10.0), Some(1));
    }
}
