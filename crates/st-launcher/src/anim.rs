use egui::{Color32, Mesh, Painter, Pos2, Rect, Shape, Stroke, epaint::Vertex, pos2};

use crate::manifest::{Palette, blend, scale_rgb, with_alpha};

fn paint_vertical_gradient(painter: &Painter, rect: Rect, top: Color32, bottom: Color32) {
    let mut mesh = Mesh::default();
    let uv = Pos2::ZERO;
    mesh.vertices.push(Vertex {
        pos: rect.left_top(),
        uv,
        color: top,
    });
    mesh.vertices.push(Vertex {
        pos: rect.right_top(),
        uv,
        color: top,
    });
    mesh.vertices.push(Vertex {
        pos: rect.right_bottom(),
        uv,
        color: bottom,
    });
    mesh.vertices.push(Vertex {
        pos: rect.left_bottom(),
        uv,
        color: bottom,
    });
    mesh.indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);
    painter.add(Shape::mesh(mesh));
}

fn draw_four_point_star(painter: &Painter, center: Pos2, radius: f32, color: Color32) {
    let mut pts = Vec::with_capacity(8);
    for k in 0..8 {
        let ang = (k as f32) * std::f32::consts::FRAC_PI_4;
        let r = if k % 2 == 0 { radius } else { radius * 0.28 };
        pts.push(pos2(center.x + ang.cos() * r, center.y + ang.sin() * r));
    }
    painter.add(Shape::convex_polygon(pts, color, Stroke::NONE));
}

/// Paints subtle ambient background motion behind the main content area.
pub fn paint_backdrop(painter: &Painter, rect: Rect, style: &str, pal: &Palette, t: f64) {
    let top = pal.bg;
    let bot = pal.bg_deep;
    paint_vertical_gradient(painter, rect, top, bot);

    let time = t as f32;
    let w = rect.width().max(1.0);
    let h = rect.height().max(1.0);

    match style {
        "storybook" => {
            // Soft floating golden/emerald meadow motes
            for i in 0..16 {
                let fi = i as f32;
                let seed = fi * 1.618_034;
                let x = rect.left() + ((seed * 197.0 + time * (6.0 + (i % 4) as f32 * 2.5)) % w);
                let phase = (seed * 91.0 - time * (9.0 + (i % 3) as f32 * 3.0)).rem_euclid(h);
                let y = rect.top() + phase;
                let pulse = 0.55 + 0.45 * (time * 1.8 + fi * 1.3).sin();
                let col = if i % 2 == 0 {
                    pal.accent_secondary
                } else {
                    pal.accent
                };
                painter.circle_filled(pos2(x, y), 6.0 * pulse, with_alpha(col, (14.0 * pulse) as u8));
                painter.circle_filled(pos2(x, y), 1.8, with_alpha(col, (60.0 * pulse) as u8));
            }
        }
        "starfield" => {
            // Subtle drifting orbital stars + corner tactical glow
            for i in 0..24 {
                let fi = i as f32;
                let speed = 5.0 + (i % 5) as f32 * 3.5;
                let x = rect.left() + ((fi * 173.7 - time * speed).rem_euclid(w));
                let y = rect.top() + ((fi * 89.3 + (time * 0.4 + fi).sin() * 4.0).rem_euclid(h));
                let tw = 0.5 + 0.5 * (time * 2.4 + fi * 2.1).sin();
                let col = match i % 3 {
                    0 => Color32::from_rgb(190, 238, 255),
                    1 => pal.accent,
                    _ => pal.accent_secondary,
                };
                painter.circle_filled(pos2(x, y), 1.4 + (i % 2) as f32 * 0.6, with_alpha(col, (55.0 * tw) as u8));
            }
        }
        "bananza" => {
            // Warm rising Banandium gold & crimson crystalline embers
            for i in 0..18 {
                let fi = i as f32;
                let seed = fi * 1.618_034;
                let x = rect.left() + ((seed * 183.0 + (time * 0.7 + fi).sin() * 14.0).rem_euclid(w));
                let y = rect.top() + ((seed * 127.0 - time * (10.0 + (i % 4) as f32 * 4.0)).rem_euclid(h));
                let pulse = 0.5 + 0.5 * (time * 2.2 + fi * 1.4).sin();
                let col = if i % 4 == 0 { pal.accent_secondary } else { pal.accent };
                painter.circle_filled(pos2(x, y), 4.5 * pulse, with_alpha(col, (18.0 * pulse) as u8));
                painter.circle_filled(pos2(x, y), 1.6, with_alpha(col, (70.0 * pulse) as u8));
            }
        }
        "wildwinds" => {
            // Drifting Hyrule meadow emerald-cyan wind motes & warm Sheikah amber shrine sparks
            for i in 0..24 {
                let fi = i as f32;
                let seed = fi * 1.618_034;
                let x = rect.left() + ((seed * 211.0 + time * (9.5 + (i % 4) as f32 * 3.5)).rem_euclid(w));
                let y = rect.top()
                    + ((seed * 107.0 - time * (4.0 + (i % 3) as f32 * 2.0) + (time * 0.9 + fi).sin() * 11.0)
                        .rem_euclid(h));
                let pulse = 0.5 + 0.5 * (time * 2.0 + fi * 1.5).sin();
                let col = match i % 4 {
                    0 => pal.accent_secondary,
                    1 => Color32::from_rgb(54, 210, 158),
                    _ => pal.accent,
                };
                painter.circle_filled(pos2(x, y), 4.6 * pulse, with_alpha(col, (14.0 * pulse) as u8));
                painter.circle_filled(pos2(x, y), 1.6, with_alpha(col, (76.0 * pulse) as u8));
            }
        }
        "celestial" => {
            // Rising Switch 2 Celestial azure starlight motes & sacred-gold constellation sparks
            for i in 0..22 {
                let fi = i as f32;
                let seed = fi * 1.618_034;
                let x = rect.left() + ((seed * 193.0 + (time * 0.45 + fi).sin() * 14.0).rem_euclid(w));
                let y = rect.top() + ((seed * 119.0 - time * (6.5 + (i % 4) as f32 * 2.8)).rem_euclid(h));
                let pulse = 0.5 + 0.5 * (time * 2.1 + fi * 1.4).sin();
                let col = match i % 3 {
                    0 => pal.accent_secondary,
                    1 => pal.accent,
                    _ => Color32::from_rgb(210, 236, 255),
                };
                if i % 5 == 0 {
                    draw_four_point_star(painter, pos2(x, y), 4.2 * pulse, with_alpha(col, (85.0 * pulse) as u8));
                } else {
                    painter.circle_filled(pos2(x, y), 4.5 * pulse, with_alpha(col, (15.0 * pulse) as u8));
                    painter.circle_filled(pos2(x, y), 1.5, with_alpha(col, (75.0 * pulse) as u8));
                }
            }
        }
        "zonai" => {
            // Rising luminous Zonai teal spirit motes & warm golden Hylian sparks
            for i in 0..20 {
                let fi = i as f32;
                let seed = fi * 1.618_034;
                let x = rect.left() + ((seed * 187.0 + (time * 0.55 + fi).sin() * 12.0).rem_euclid(w));
                let y = rect.top() + ((seed * 113.0 - time * (8.0 + (i % 4) as f32 * 3.5)).rem_euclid(h));
                let pulse = 0.5 + 0.5 * (time * 2.0 + fi * 1.5).sin();
                let col = if i % 3 == 0 {
                    pal.accent_secondary
                } else {
                    pal.accent
                };
                painter.circle_filled(pos2(x, y), 5.0 * pulse, with_alpha(col, (16.0 * pulse) as u8));
                painter.circle_filled(pos2(x, y), 1.6, with_alpha(col, (72.0 * pulse) as u8));
            }
        }
        "orbitals" => {
            // Subtle twin-starfield drift in deep station indigo
            for i in 0..22 {
                let fi = i as f32;
                let speed = 4.0 + (i % 4) as f32 * 3.0;
                let x = rect.left() + ((fi * 191.3 + time * speed).rem_euclid(w));
                let y = rect.top() + ((fi * 97.7 + (time * 0.35 + fi).cos() * 5.0).rem_euclid(h));
                let tw = 0.45 + 0.55 * (time * 2.0 + fi * 1.7).sin();
                let col = if i % 3 == 0 {
                    pal.accent_secondary
                } else if i % 2 == 0 {
                    pal.accent
                } else {
                    Color32::from_rgb(220, 240, 255)
                };
                painter.circle_filled(pos2(x, y), 1.5 + (i % 2) as f32 * 0.5, with_alpha(col, (60.0 * tw) as u8));
            }
        }
        "court" => {
            // Championship Tennis Court: subtle baseline energy streaks & rising lime/emerald sparks
            for i in 0..14 {
                let fi = i as f32;
                let phase = (time * (0.28 + (i % 3) as f32 * 0.11) + fi * 0.73).fract();
                let x = rect.left() + ((fi * 97.3).rem_euclid(w)) + (time * 0.9 + fi).sin() * 14.0;
                let y = rect.bottom() - phase * (h + 24.0) + 12.0;
                let r = 1.6 + (i % 3) as f32 * 0.9;
                let alpha = (phase * std::f32::consts::PI).sin().clamp(0.0, 1.0);
                let col = if i % 2 == 0 { pal.accent } else { pal.accent_secondary };
                painter.circle_filled(pos2(x, y), r, with_alpha(col, (alpha * 55.0) as u8));
            }
        }
        "fusion" => {
            // Anti-gravity neon slipstream streaks (cyan & plasma-orange speed lanes)
            for i in 0..16 {
                let fi = i as f32;
                let speed = 75.0 + (i % 4) as f32 * 35.0;
                let len = 48.0 + (i % 3) as f32 * 28.0;
                let x = rect.left() + ((fi * 173.0 + time * speed).rem_euclid(w + len)) - len;
                let y = rect.top() + ((fi * 67.3).rem_euclid(h));
                let col = if i % 3 == 0 {
                    pal.accent_secondary
                } else {
                    pal.accent
                };
                painter.line_segment(
                    [pos2(x, y), pos2(x + len, y)],
                    Stroke::new(1.5_f32, with_alpha(col, 24)),
                );
            }
        }
        _ => {
            // SteelTemple subtle diagonal metallic sheen
            let sweep_x = rect.left() + ((time * 55.0).rem_euclid(w + 300.0)) - 150.0;
            painter.line_segment(
                [pos2(sweep_x, rect.top()), pos2(sweep_x - 160.0, rect.bottom())],
                Stroke::new(36.0_f32, with_alpha(pal.accent, 10)),
            );
        }
    }
}

/// Paints the rich animated hero banner canvas at 60 FPS.
pub fn paint_hero_banner(painter: &Painter, rect: Rect, style: &str, pal: &Palette, t: f64) {
    let time = t as f32;
    let w = rect.width().max(1.0);
    let h = rect.height().max(1.0);

    let top = blend(pal.panel, pal.accent, 0.14);
    let bot = scale_rgb(pal.bg_deep, 0.85);
    paint_vertical_gradient(painter, rect, top, bot);

    match style {
        "storybook" => {
            // Soft multi-ring aurora halo behind the storybook emblem (no hard disc edge)
            let glow_cx = rect.right() - 115.0 + (time * 0.7).sin() * 10.0;
            let glow_cy = rect.top() + h * 0.46;
            for (r, a) in [(112.0_f32, 4u8), (88.0, 6), (66.0, 9), (46.0, 12), (28.0, 14)] {
                painter.circle_filled(pos2(glow_cx, glow_cy), r, with_alpha(pal.accent, a));
            }
            for (r, a) in [(90.0_f32, 3u8), (64.0, 6), (40.0, 9)] {
                painter.circle_filled(
                    pos2(glow_cx - 46.0, glow_cy - 10.0),
                    r,
                    with_alpha(pal.accent_secondary, a),
                );
            }

            // Rolling meadow hills with gentle sway
            let hill_col_1 = blend(pal.panel, pal.accent, 0.12);
            let hill_col_2 = blend(pal.panel, pal.accent, 0.22);
            let sway1 = (time * 0.65).sin() * 4.0;
            let sway2 = (time * 0.85 + 1.2).cos() * 3.5;

            let mut h1 = Vec::with_capacity(28);
            let mut h2 = Vec::with_capacity(28);
            h1.push(pos2(rect.left() + w * 0.42, rect.bottom()));
            h2.push(pos2(rect.left() + w * 0.56, rect.bottom()));
            for i in 0..=24 {
                let u = i as f32 / 24.0;
                let x1 = rect.left() + w * (0.42 + u * 0.58);
                let y1 = rect.bottom() - 10.0 - (u * std::f32::consts::PI).sin() * (28.0 + sway1);
                h1.push(pos2(x1, y1));

                let x2 = rect.left() + w * (0.56 + u * 0.44);
                let y2 = rect.bottom() - 6.0 - (u * std::f32::consts::PI).sin() * (22.0 + sway2);
                h2.push(pos2(x2, y2));
            }
            h1.push(pos2(rect.right(), rect.bottom()));
            h2.push(pos2(rect.right(), rect.bottom()));
            painter.add(Shape::convex_polygon(h1, with_alpha(hill_col_1, 185), Stroke::NONE));
            painter.add(Shape::convex_polygon(h2, with_alpha(hill_col_2, 210), Stroke::NONE));

            // Twinkling 4-point storybook stars
            let stars = [
                (w - 310.0, 26.0, 7.5, pal.accent_secondary, 0.0_f32),
                (w - 245.0, 72.0, 5.2, pal.accent, 1.4),
                (w - 196.0, 24.0, 5.8, pal.accent_secondary, 2.6),
                (w - 44.0, 28.0, 6.4, pal.accent_secondary, 0.8),
                (w - 34.0, 80.0, 4.4, pal.accent, 2.0),
                (w - 365.0, 60.0, 4.6, pal.accent, 3.3),
            ];
            for (sx, sy, sr, scol, ph) in stars {
                let pulse = 0.65 + 0.35 * (time * 2.5 + ph).sin();
                let cy = rect.top() + sy + (time * 1.1 + ph).sin() * 2.5;
                let cx = rect.left() + sx;
                painter.circle_filled(pos2(cx, cy), sr * 1.9 * pulse, with_alpha(scol, (35.0 * pulse) as u8));
                draw_four_point_star(painter, pos2(cx, cy), sr * pulse, with_alpha(scol, (220.0 * pulse) as u8));
            }

            // Drifting fireflies across the banner
            for i in 0..12 {
                let fi = i as f32;
                let fx = rect.left() + ((fi * 117.0 + time * (14.0 + (i % 3) as f32 * 6.0)) % w);
                let fy = rect.top() + 18.0 + ((fi * 37.0 + (time * 1.5 + fi).sin() * 14.0).rem_euclid(h - 30.0));
                let glow = 0.5 + 0.5 * (time * 3.1 + fi * 1.7).sin();
                let col = if i % 2 == 0 { pal.accent_secondary } else { pal.accent };
                painter.circle_filled(pos2(fx, fy), 5.5, with_alpha(col, (38.0 * glow) as u8));
                painter.circle_filled(pos2(fx, fy), 2.0, with_alpha(Color32::WHITE, (180.0 * glow) as u8));
            }
        }
        "starfield" => {
            // Animated perspective Corneria tactical flight grid on the right half
            let hor_y = rect.top() + h * 0.60;
            let vp_x = rect.right() - 120.0;
            let grid_col = with_alpha(pal.accent, 52);
            let grid_bright = with_alpha(pal.accent, 110);

            painter.line_segment(
                [pos2(rect.left() + w * 0.40, hor_y), pos2(rect.right(), hor_y)],
                Stroke::new(1.2_f32, grid_bright),
            );
            // Scrolling horizontal perspective depth lines
            let scroll = (time * 0.85).fract();
            for i in 0..5 {
                let depth = ((i as f32 + scroll) / 5.0).powf(1.75);
                let gy = hor_y + depth * (rect.bottom() - hor_y);
                let gx0 = rect.left() + w * (0.43 - depth * 0.06);
                painter.line_segment(
                    [pos2(gx0, gy), pos2(rect.right(), gy)],
                    Stroke::new(1.0_f32, with_alpha(pal.accent, (35.0 + depth * 60.0) as u8)),
                );
            }
            for step in -6..=6 {
                let s = step as f32;
                painter.line_segment(
                    [pos2(vp_x + s * 14.0, hor_y), pos2(vp_x + s * 64.0, rect.bottom())],
                    Stroke::new(1.0_f32, grid_col),
                );
            }

            // Pulsing tactical radar rings around the emblem position
            let radar_c = pos2(rect.right() - 104.0, rect.top() + h * 0.48);
            let pulse_r = 22.0 + ((time * 28.0) % 52.0);
            let pulse_a = ((1.0 - (pulse_r - 22.0) / 52.0) * 95.0) as u8;
            painter.circle_stroke(radar_c, 42.0, Stroke::new(1.0_f32, with_alpha(pal.accent, 45)));
            painter.circle_stroke(radar_c, pulse_r, Stroke::new(1.4_f32, with_alpha(pal.accent, pulse_a)));
            // Rotating radar sweep vector
            let ang = time * 1.4;
            painter.line_segment(
                [radar_c, pos2(radar_c.x + ang.cos() * 44.0, radar_c.y + ang.sin() * 44.0)],
                Stroke::new(1.5_f32, with_alpha(pal.accent_secondary, 130)),
            );

            // Multi-layer drifting orbital starfield
            for i in 0..28 {
                let fi = i as f32;
                let speed = 10.0 + (i % 4) as f32 * 9.0;
                let sx = rect.left() + w * 0.35 + ((fi * 93.1 - time * speed).rem_euclid(w * 0.65));
                let sy = rect.top() + 8.0 + ((fi * 41.7).rem_euclid(h * 0.52));
                let tw = 0.55 + 0.45 * (time * 3.0 + fi * 1.9).sin();
                let col = match i % 4 {
                    0 => Color32::from_rgb(200, 240, 255),
                    1 => pal.accent,
                    2 => pal.accent_secondary,
                    _ => Color32::WHITE,
                };
                let r = if i % 5 == 0 { 2.3 } else { 1.4 };
                painter.circle_filled(pos2(sx, sy), r, with_alpha(col, (210.0 * tw) as u8));
            }
        }
        "bananza" => {
            // Golden Banandium crystal halo + diagonal cavern light shafts + rotating crystal lattice
            let cx = rect.right() - 104.0;
            let cy = rect.top() + h * 0.50;
            for (r, a) in [(112.0_f32, 6u8), (82.0, 10), (56.0, 15), (34.0, 20)] {
                painter.circle_filled(pos2(cx, cy), r, with_alpha(pal.accent, a));
            }
            for (r, a) in [(78.0_f32, 5u8), (48.0, 9)] {
                painter.circle_filled(
                    pos2(cx - 48.0, cy + 12.0),
                    r,
                    with_alpha(pal.accent_secondary, a),
                );
            }
            for ring in [
                (44.0_f32, 8usize, 0.25_f32, pal.accent, 115u8),
                (34.0, 6, -0.40, pal.accent_secondary, 125),
            ] {
                let mut pts = Vec::with_capacity(ring.1);
                for k in 0..ring.1 {
                    let ang = time * ring.2 + (k as f32) * (std::f32::consts::TAU / ring.1 as f32);
                    pts.push(pos2(cx + ang.cos() * ring.0, cy + ang.sin() * ring.0));
                }
                painter.add(Shape::closed_line(pts, Stroke::new(1.3_f32, with_alpha(ring.3, ring.4))));
            }
            for i in 0..6 {
                let fi = i as f32;
                let base_x = rect.left() + w * (0.44 + fi * 0.09) + (time * 0.6 + fi).sin() * 8.0;
                painter.line_segment(
                    [pos2(base_x, rect.top()), pos2(base_x - 36.0, rect.bottom())],
                    Stroke::new(12.0_f32, with_alpha(pal.accent, 11)),
                );
            }
            for i in 0..14 {
                let fi = i as f32;
                let fx = rect.left()
                    + w * 0.34
                    + ((fi * 83.0 + time * (12.0 + (i % 3) as f32 * 5.0)).rem_euclid(w * 0.66));
                let fy = rect.top() + 14.0 + ((fi * 31.0 - time * 14.0).rem_euclid(h - 24.0));
                let pulse = 0.55 + 0.45 * (time * 2.8 + fi * 1.5).sin();
                let col = if i % 4 == 0 { pal.accent_secondary } else { pal.accent };
                if i % 3 == 0 {
                    draw_four_point_star(
                        painter,
                        pos2(fx, fy),
                        5.0 * pulse,
                        with_alpha(col, (210.0 * pulse) as u8),
                    );
                } else {
                    painter.circle_filled(pos2(fx, fy), 2.1, with_alpha(col, (185.0 * pulse) as u8));
                }
            }
        }
        "wildwinds" => {
            // WildWinds (Breath of the Wild Switch 2 Edition): Sheikah Shrine cyan constellation rings,
            // sweeping Hyrule meadow wind ribbons, sunlit emerald hillside silhouette & glowing Silent Princess motes.
            let cx = rect.right() - 104.0;
            let cy = rect.top() + h * 0.50;
            for (r, a) in [(124.0_f32, 6u8), (92.0, 10), (64.0, 15), (38.0, 22)] {
                painter.circle_filled(pos2(cx, cy), r, with_alpha(pal.accent, a));
            }
            for (r, a) in [(84.0_f32, 5u8), (52.0, 9)] {
                painter.circle_filled(
                    pos2(cx - 52.0, cy + 8.0),
                    r,
                    with_alpha(pal.accent_secondary, a),
                );
            }

            // Rolling Hyrule hills silhouette along lower right of the hero banner
            let hill_col_1 = blend(pal.panel, Color32::from_rgb(42, 168, 132), 0.16);
            let hill_col_2 = blend(pal.panel, pal.accent, 0.12);
            let sway1 = (time * 0.55).sin() * 3.0;
            let sway2 = (time * 0.75 + 1.4).cos() * 2.5;
            let mut h1 = Vec::with_capacity(28);
            let mut h2 = Vec::with_capacity(28);
            h1.push(pos2(rect.left() + w * 0.36, rect.bottom()));
            h2.push(pos2(rect.left() + w * 0.54, rect.bottom()));
            for i in 0..=24 {
                let u = i as f32 / 24.0;
                let x1 = rect.left() + w * (0.36 + u * 0.64);
                let y1 = rect.bottom() - 8.0 - (u * std::f32::consts::PI).sin() * (24.0 + sway1);
                h1.push(pos2(x1, y1));

                let x2 = rect.left() + w * (0.54 + u * 0.46);
                let y2 = rect.bottom() - 5.0 - (u * std::f32::consts::PI).sin() * (18.0 + sway2);
                h2.push(pos2(x2, y2));
            }
            h1.push(pos2(rect.right(), rect.bottom()));
            h2.push(pos2(rect.right(), rect.bottom()));
            painter.add(Shape::convex_polygon(h1, with_alpha(hill_col_1, 170), Stroke::NONE));
            painter.add(Shape::convex_polygon(h2, with_alpha(hill_col_2, 155), Stroke::NONE));

            // Flowing emerald-cyan Hyrule wind ribbons sweeping across the right half
            for lane in 0..3 {
                let fl = lane as f32;
                let mut ribbon = Vec::with_capacity(22);
                let base_y = rect.top() + h * (0.28 + fl * 0.22);
                let amp = 8.0 + fl * 3.0;
                let phase = time * (1.1 + fl * 0.25) + fl * 2.1;
                for k in 0..22 {
                    let u = k as f32 / 21.0;
                    let rx = rect.left() + w * (0.35 + u * 0.63);
                    let ry = base_y + (u * std::f32::consts::TAU * 1.15 - phase).sin() * amp;
                    ribbon.push(pos2(rx, ry));
                }
                let rcol = if lane == 1 {
                    Color32::from_rgb(54, 210, 158)
                } else {
                    pal.accent
                };
                painter.add(Shape::line(
                    ribbon,
                    Stroke::new(1.5_f32 - fl * 0.2, with_alpha(rcol, 55 - (lane as u8) * 10)),
                ));
            }

            // Concentric Sheikah Shrine compass rings + rotating cardinal notches around emblem
            painter.circle_stroke(pos2(cx, cy), 57.0, Stroke::new(1.3_f32, with_alpha(pal.accent, 130)));
            painter.circle_stroke(
                pos2(cx, cy),
                43.0,
                Stroke::new(1.1_f32, with_alpha(pal.accent_secondary, 115)),
            );
            for k in 0..16 {
                let ang = time * 0.16 + (k as f32) * (std::f32::consts::TAU / 16.0);
                let major = k % 4 == 0;
                let len = if major { 7.0 } else { 3.5 };
                let p0 = pos2(cx + ang.cos() * (57.0 - len), cy + ang.sin() * (57.0 - len));
                let p1 = pos2(cx + ang.cos() * (57.0 + len * 0.55), cy + ang.sin() * (57.0 + len * 0.55));
                let c = if major { pal.accent_secondary } else { pal.accent };
                painter.line_segment([p0, p1], Stroke::new(1.4_f32, with_alpha(c, 155)));
            }
            let orb_a = -time * 0.38;
            let orb_p = pos2(cx + orb_a.cos() * 43.0, cy + orb_a.sin() * 43.0);
            painter.circle_filled(orb_p, 5.5, with_alpha(pal.accent, 55));
            painter.circle_filled(orb_p, 2.4, pal.accent);

            // Subtle glowing Sheikah Eye watermark between copy column and circular crest
            let eye_cx = rect.right() - 248.0;
            let eye_cy = rect.top() + h * 0.50 + (time * 0.85).sin() * 2.2;
            let ep = 0.72 + 0.28 * (time * 1.6).sin();
            let ew = 22.0_f32;
            let eh = 10.5_f32;
            let mut upper = Vec::with_capacity(13);
            let mut lower = Vec::with_capacity(13);
            for k in 0..=12 {
                let u = k as f32 / 12.0;
                let ex = eye_cx - ew + u * (2.0 * ew);
                let arch = (u * std::f32::consts::PI).sin() * eh;
                upper.push(pos2(ex, eye_cy - arch));
                lower.push(pos2(ex, eye_cy + arch));
            }
            let estroke = Stroke::new(1.4_f32, with_alpha(pal.accent, (120.0 * ep) as u8));
            painter.add(Shape::line(upper, estroke));
            painter.add(Shape::line(lower, estroke));
            painter.circle_stroke(pos2(eye_cx, eye_cy), 6.2, estroke);
            painter.circle_filled(
                pos2(eye_cx, eye_cy),
                2.5,
                with_alpha(pal.accent_secondary, (145.0 * ep) as u8),
            );
            for ang in [-std::f32::consts::FRAC_PI_2 - 0.52, -std::f32::consts::FRAC_PI_2, -std::f32::consts::FRAC_PI_2 + 0.52] {
                painter.line_segment(
                    [
                        pos2(eye_cx + ang.cos() * 12.0, eye_cy + ang.sin() * 12.0),
                        pos2(eye_cx + ang.cos() * 20.0, eye_cy + ang.sin() * 20.0),
                    ],
                    estroke,
                );
            }
            // Teardrop below Sheikah Eye
            painter.circle_filled(
                pos2(eye_cx, eye_cy + eh + 7.5),
                2.7,
                with_alpha(pal.accent_secondary, (135.0 * ep) as u8),
            );

            // Drifting Silent Princess glowing petals & ancient amber sparks
            for i in 0..18 {
                let fi = i as f32;
                let fx = rect.left()
                    + w * 0.34
                    + ((fi * 97.0 + time * (13.0 + (i % 3) as f32 * 5.0)).rem_euclid(w * 0.66));
                let fy = rect.top()
                    + 12.0
                    + ((fi * 35.0 + (time * 1.4 + fi).sin() * 11.0).rem_euclid(h - 24.0));
                let pulse = 0.55 + 0.45 * (time * 2.5 + fi * 1.6).sin();
                let col = match i % 4 {
                    0 => pal.accent_secondary,
                    1 => Color32::from_rgb(54, 210, 158),
                    _ => pal.accent,
                };
                if i % 4 == 0 {
                    draw_four_point_star(
                        painter,
                        pos2(fx, fy),
                        4.8 * pulse,
                        with_alpha(col, (215.0 * pulse) as u8),
                    );
                } else {
                    painter.circle_filled(pos2(fx, fy), 4.0 * pulse, with_alpha(col, (30.0 * pulse) as u8));
                    painter.circle_filled(pos2(fx, fy), 1.8, with_alpha(Color32::WHITE, (195.0 * pulse) as u8));
                }
            }
        }
        "celestial" => {
            // Switch 2 Edition Celestial Astrolabe: sky-azure & sacred-gold halo + orbital rings + starlight
            let cx = rect.right() - 104.0;
            let cy = rect.top() + h * 0.50;
            for (r, a) in [(122.0_f32, 6u8), (90.0, 10), (62.0, 15), (38.0, 22)] {
                painter.circle_filled(pos2(cx, cy), r, with_alpha(pal.accent, a));
            }
            for (r, a) in [(82.0_f32, 5u8), (50.0, 10)] {
                painter.circle_filled(
                    pos2(cx - 48.0, cy - 8.0),
                    r,
                    with_alpha(pal.accent_secondary, a),
                );
            }
            // Dual counter-rotating celestial astrolabe rings
            painter.circle_stroke(pos2(cx, cy), 56.0, Stroke::new(1.3_f32, with_alpha(pal.accent, 125)));
            painter.circle_stroke(pos2(cx, cy), 42.0, Stroke::new(1.1_f32, with_alpha(pal.accent_secondary, 115)));
            for k in 0..16 {
                let ang = time * 0.18 + (k as f32) * (std::f32::consts::TAU / 16.0);
                let len = if k % 4 == 0 { 6.5 } else { 3.5 };
                let p0 = pos2(cx + ang.cos() * (56.0 - len), cy + ang.sin() * (56.0 - len));
                let p1 = pos2(cx + ang.cos() * (56.0 + len * 0.6), cy + ang.sin() * (56.0 + len * 0.6));
                let c = if k % 4 == 0 { pal.accent_secondary } else { pal.accent };
                painter.line_segment([p0, p1], Stroke::new(1.4_f32, with_alpha(c, 150)));
            }
            // Subtle orbiting golden astrolabe beacon
            let orb_a = -time * 0.42;
            let orb_p = pos2(cx + orb_a.cos() * 42.0, cy + orb_a.sin() * 42.0);
            painter.circle_filled(orb_p, 5.5, with_alpha(pal.accent_secondary, 55));
            painter.circle_filled(orb_p, 2.4, pal.accent_secondary);
            // Sweeping high-altitude sky-island light shafts
            for i in 0..5 {
                let fi = i as f32;
                let base_x = rect.left() + w * (0.40 + fi * 0.12) + (time * 0.35 + fi).sin() * 7.0;
                painter.line_segment(
                    [pos2(base_x, rect.top()), pos2(base_x - 46.0, rect.bottom())],
                    Stroke::new(15.0_f32, with_alpha(pal.accent, 9)),
                );
            }
            // Subtle celestial Triforce constellation watermark
            let tf_cx = rect.right() - 252.0;
            let tf_cy = rect.top() + h * 0.52 + (time * 0.85).sin() * 2.4;
            let s = 17.5_f32;
            let th = s * 0.866_025_4;
            let tf_pulse = 0.72 + 0.28 * (time * 1.5).sin();
            let tf_stroke = Stroke::new(1.3_f32, with_alpha(pal.accent_secondary, (115.0 * tf_pulse) as u8));
            let tf_fill = with_alpha(pal.accent_secondary, (22.0 * tf_pulse) as u8);
            for (ox, oy) in [(0.0, -th * 0.5), (-s * 0.5, th * 0.5), (s * 0.5, th * 0.5)] {
                let tri = vec![
                    pos2(tf_cx + ox, tf_cy + oy - th * 0.5),
                    pos2(tf_cx + ox - s * 0.5, tf_cy + oy + th * 0.5),
                    pos2(tf_cx + ox + s * 0.5, tf_cy + oy + th * 0.5),
                ];
                painter.add(Shape::convex_polygon(tri, tf_fill, tf_stroke));
            }
            // Rising azure starlight motes & twinkling 4-point sacred gold stars
            for i in 0..20 {
                let fi = i as f32;
                let fx = rect.left()
                    + w * 0.34
                    + ((fi * 93.0 + time * (8.0 + (i % 3) as f32 * 3.5)).rem_euclid(w * 0.66));
                let fy = rect.top() + 10.0 + ((fi * 37.0 - time * 9.5).rem_euclid(h - 20.0));
                let pulse = 0.55 + 0.45 * (time * 2.4 + fi * 1.5).sin();
                let col = if i % 3 == 0 { pal.accent_secondary } else { pal.accent };
                if i % 3 == 0 {
                    draw_four_point_star(
                        painter,
                        pos2(fx, fy),
                        5.2 * pulse,
                        with_alpha(col, (220.0 * pulse) as u8),
                    );
                } else {
                    painter.circle_filled(pos2(fx, fy), 4.0 * pulse, with_alpha(col, (32.0 * pulse) as u8));
                    painter.circle_filled(pos2(fx, fy), 1.8, with_alpha(col, (200.0 * pulse) as u8));
                }
            }
        }
        "zonai" => {
            // Luminous Zonai emerald halo + sacred golden Triforce glow + rotating Zonai rune rings
            let cx = rect.right() - 104.0;
            let cy = rect.top() + h * 0.50;
            for (r, a) in [(116.0_f32, 6u8), (86.0, 10), (58.0, 15), (36.0, 20)] {
                painter.circle_filled(pos2(cx, cy), r, with_alpha(pal.accent, a));
            }
            for (r, a) in [(80.0_f32, 5u8), (50.0, 9)] {
                painter.circle_filled(
                    pos2(cx - 52.0, cy - 8.0),
                    r,
                    with_alpha(pal.accent_secondary, a),
                );
            }
            // Rotating concentric Zonai rune rings with carved notch ticks
            painter.circle_stroke(pos2(cx, cy), 52.0, Stroke::new(1.3_f32, with_alpha(pal.accent, 115)));
            painter.circle_stroke(
                pos2(cx, cy),
                39.0,
                Stroke::new(1.1_f32, with_alpha(pal.accent_secondary, 105)),
            );
            for k in 0..12 {
                let ang = time * 0.22 + (k as f32) * (std::f32::consts::TAU / 12.0);
                let p0 = pos2(cx + ang.cos() * 47.0, cy + ang.sin() * 47.0);
                let p1 = pos2(cx + ang.cos() * 55.0, cy + ang.sin() * 55.0);
                painter.line_segment([p0, p1], Stroke::new(1.4_f32, with_alpha(pal.accent, 135)));
            }
            let ang = -time * 0.35;
            let mut hex = Vec::with_capacity(6);
            let r = 44.0;
            for j in 0..6 {
                let a = ang + (j as f32) * (std::f32::consts::TAU / 6.0);
                hex.push(pos2(cx + a.cos() * r, cy + a.sin() * r));
            }
            painter.add(Shape::closed_line(
                hex,
                Stroke::new(1.0_f32, with_alpha(pal.accent_secondary, 75)),
            ));
            // Subtle sunlit Sky Island shafts
            for i in 0..5 {
                let fi = i as f32;
                let base_x = rect.left() + w * (0.42 + fi * 0.11) + (time * 0.45 + fi).sin() * 6.0;
                painter.line_segment(
                    [pos2(base_x, rect.top()), pos2(base_x - 42.0, rect.bottom())],
                    Stroke::new(14.0_f32, with_alpha(pal.accent, 9)),
                );
            }
            // Subtle golden Triforce watermark between title and emblem
            let tf_cx = rect.right() - 255.0;
            let tf_cy = rect.top() + h * 0.52 + (time * 0.9).sin() * 2.5;
            let s = 18.0_f32;
            let th = s * 0.866_025_4;
            let tf_pulse = 0.72 + 0.28 * (time * 1.6).sin();
            let tf_stroke = Stroke::new(1.3_f32, with_alpha(pal.accent_secondary, (105.0 * tf_pulse) as u8));
            let tf_fill = with_alpha(pal.accent_secondary, (20.0 * tf_pulse) as u8);
            for (ox, oy) in [(0.0, -th * 0.5), (-s * 0.5, th * 0.5), (s * 0.5, th * 0.5)] {
                let tri = vec![
                    pos2(tf_cx + ox, tf_cy + oy - th * 0.5),
                    pos2(tf_cx + ox - s * 0.5, tf_cy + oy + th * 0.5),
                    pos2(tf_cx + ox + s * 0.5, tf_cy + oy + th * 0.5),
                ];
                painter.add(Shape::convex_polygon(tri, tf_fill, tf_stroke));
            }
            // Rising Zonai teal motes & twinkling Hylian gold stars
            for i in 0..18 {
                let fi = i as f32;
                let fx = rect.left()
                    + w * 0.34
                    + ((fi * 89.0 + time * (9.0 + (i % 3) as f32 * 4.0)).rem_euclid(w * 0.66));
                let fy = rect.top() + 12.0 + ((fi * 33.0 - time * 11.0).rem_euclid(h - 24.0));
                let pulse = 0.55 + 0.45 * (time * 2.5 + fi * 1.6).sin();
                let col = if i % 3 == 0 { pal.accent_secondary } else { pal.accent };
                if i % 4 == 0 {
                    draw_four_point_star(
                        painter,
                        pos2(fx, fy),
                        5.2 * pulse,
                        with_alpha(col, (215.0 * pulse) as u8),
                    );
                } else {
                    painter.circle_filled(pos2(fx, fy), 4.2 * pulse, with_alpha(col, (32.0 * pulse) as u8));
                    painter.circle_filled(pos2(fx, fy), 1.9, with_alpha(col, (195.0 * pulse) as u8));
                }
            }
        }
        "orbitals" => {
            // Twin interlocking cyan & coral orbital rings with orbiting satellite beacons
            let c = pos2(rect.right() - 104.0, rect.top() + h * 0.50);
            for (r, a) in [(108.0_f32, 6u8), (74.0, 10), (46.0, 14)] {
                painter.circle_filled(c, r, with_alpha(pal.accent, a));
            }
            painter.circle_stroke(c, 48.0, Stroke::new(1.4_f32, with_alpha(pal.accent, 110)));
            painter.circle_stroke(
                c,
                34.0,
                Stroke::new(1.2_f32, with_alpha(pal.accent_secondary, 115)),
            );
            for (rx, ry, tilt, col, speed) in [
                (76.0_f32, 26.0_f32, -0.35_f32, pal.accent, 1.15_f32),
                (64.0_f32, 22.0_f32, 0.52_f32, pal.accent_secondary, -0.85_f32),
            ] {
                let ct = tilt.cos();
                let st = tilt.sin();
                let mut pts = Vec::with_capacity(48);
                for k in 0..48 {
                    let a = (k as f32) * (std::f32::consts::TAU / 48.0);
                    let lx = a.cos() * rx;
                    let ly = a.sin() * ry;
                    pts.push(pos2(c.x + lx * ct - ly * st, c.y + lx * st + ly * ct));
                }
                painter.add(Shape::closed_line(pts, Stroke::new(1.25_f32, with_alpha(col, 95))));
                let sa = time * speed;
                let slx = sa.cos() * rx;
                let sly = sa.sin() * ry;
                let sp = pos2(c.x + slx * ct - sly * st, c.y + slx * st + sly * ct);
                painter.circle_filled(sp, 6.5, with_alpha(col, 55));
                painter.circle_filled(sp, 3.0, col);
            }
            for i in 0..24 {
                let fi = i as f32;
                let sx = rect.left()
                    + w * 0.36
                    + ((fi * 101.7 + time * (6.0 + (i % 3) as f32 * 4.0)).rem_euclid(w * 0.64));
                let sy = rect.top() + 10.0 + ((fi * 43.3).rem_euclid(h - 20.0));
                let tw = 0.5 + 0.5 * (time * 2.6 + fi * 2.1).sin();
                let col = if i % 3 == 0 {
                    pal.accent_secondary
                } else if i % 2 == 0 {
                    pal.accent
                } else {
                    Color32::WHITE
                };
                painter.circle_filled(
                    pos2(sx, sy),
                    if i % 4 == 0 { 2.2 } else { 1.3 },
                    with_alpha(col, (200.0 * tw) as u8),
                );
            }
        }
        "court" => {
            // Championship Tennis Court: perspective court lines + sweeping lime/emerald ball-arc halo
            let glow_cx = rect.right() - 115.0 + (time * 0.8).sin() * 10.0;
            let glow_cy = rect.top() + h * 0.48;
            for ring in 0..4 {
                let rr = 44.0 + ring as f32 * 26.0 + (time * 1.4).sin() * 4.0;
                let a = (38u8).saturating_sub(ring as u8 * 8);
                painter.circle_filled(pos2(glow_cx, glow_cy), rr, with_alpha(pal.accent, a));
            }
            for i in 0..6 {
                let fi = i as f32;
                let y = rect.top() + h * (0.52 + fi * 0.09);
                painter.line_segment(
                    [pos2(rect.left(), y), pos2(rect.right(), y)],
                    Stroke::new(1.0_f32, with_alpha(pal.accent_secondary, 22 + i as u8 * 4)),
                );
            }
            for i in 0..8 {
                let t = i as f32 / 7.0;
                let top_x = rect.left() + w * (0.18 + t * 0.64);
                let bot_x = rect.left() + w * (-0.05 + t * 1.10);
                painter.line_segment(
                    [pos2(top_x, rect.top() + h * 0.52), pos2(bot_x, rect.bottom())],
                    Stroke::new(1.0_f32, with_alpha(pal.accent, 22)),
                );
            }
            let sweep_x = rect.left() + ((time * 140.0).rem_euclid(w + 220.0)) - 110.0;
            painter.line_segment(
                [pos2(sweep_x, rect.top()), pos2(sweep_x - 85.0, rect.bottom())],
                Stroke::new(26.0_f32, with_alpha(pal.accent, 20)),
            );
        }
        "fusion" => {
            // Hypersonic anti-grav magnetic speed rails + dual phase-shift plasma pulses
            for lane in 0..7 {
                let lf = lane as f32;
                let y = rect.top() + h * (0.14 + lf * 0.12);
                let col = if lane % 2 == 0 {
                    pal.accent
                } else {
                    pal.accent_secondary
                };
                painter.line_segment(
                    [pos2(rect.left(), y), pos2(rect.right(), y)],
                    Stroke::new(1.0_f32, with_alpha(col, 26)),
                );
                // Moving boost chevron / plasma streak along each rail
                let speed = 150.0 + (lane % 3) as f32 * 65.0;
                let streak_w = 55.0 + (lane % 2) as f32 * 35.0;
                let sx = rect.left() + ((lf * 149.0 + time * speed).rem_euclid(w + streak_w)) - streak_w;
                painter.line_segment(
                    [pos2(sx, y), pos2(sx + streak_w, y)],
                    Stroke::new(2.5_f32, with_alpha(col, 115)),
                );
                painter.circle_filled(pos2(sx + streak_w, y), 3.0, with_alpha(Color32::WHITE, 160));
            }
            // Angled turbine light sweep
            let sweep_x = rect.left() + ((time * 165.0).rem_euclid(w + 260.0)) - 130.0;
            painter.line_segment(
                [pos2(sweep_x, rect.top()), pos2(sweep_x - 95.0, rect.bottom())],
                Stroke::new(34.0_f32, with_alpha(pal.accent, 22)),
            );
            painter.line_segment(
                [pos2(sweep_x - 24.0, rect.top()), pos2(sweep_x - 119.0, rect.bottom())],
                Stroke::new(12.0_f32, with_alpha(pal.accent_secondary, 26)),
            );
        }
        _ => {
            // SteelTemple precision geometric accent waves
            let sweep_x = rect.left() + ((time * 95.0).rem_euclid(w + 220.0)) - 110.0;
            painter.line_segment(
                [pos2(sweep_x, rect.top()), pos2(sweep_x - 80.0, rect.bottom())],
                Stroke::new(28.0_f32, with_alpha(pal.accent, 22)),
            );
            for i in 0..10 {
                let x = rect.right() - 40.0 - (i as f32) * 34.0;
                painter.line_segment(
                    [pos2(x, rect.top()), pos2(x - 45.0, rect.bottom())],
                    Stroke::new(1.0_f32, with_alpha(pal.line_bright, 35)),
                );
            }
        }
    }

    // Bottom luminous accent trim line + animated light sweep
    let y_trim = rect.bottom() - 2.0;
    let split_x = rect.left() + w * 0.58;
    painter.line_segment(
        [pos2(rect.left(), y_trim), pos2(split_x, y_trim)],
        Stroke::new(3.0_f32, pal.accent),
    );
    painter.line_segment(
        [pos2(split_x, y_trim), pos2(rect.right(), y_trim)],
        Stroke::new(3.0_f32, pal.accent_secondary),
    );
    let beam_x = rect.left() + ((time * 240.0).rem_euclid(w + 180.0)) - 90.0;
    painter.line_segment(
        [
            pos2((beam_x - 55.0).max(rect.left()), y_trim),
            pos2((beam_x + 55.0).min(rect.right()), y_trim),
        ],
        Stroke::new(4.0_f32, with_alpha(Color32::WHITE, 190)),
    );
}
