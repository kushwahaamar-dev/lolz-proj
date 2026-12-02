# Limitless: Hand-Tracked Gesture Sandbox

A browser-based webcam hand-tracking sandbox built with MediaPipe Hand Landmarker, Canvas 2D procedural effects, and a standalone physics and collision engine. The original native Python prototype is preserved alongside the browser implementation.

## Quick start

Serve the browser app locally with Python (no install step required):

```sh
cd gojo_hollow_purple
python3 -m http.server 8765 --bind 127.0.0.1
```

Open `http://127.0.0.1:8765/gojo_hollow_purple.html`.

## Repository layout

- `gojo_hollow_purple/combat.mjs`: browser-independent projectile, field force, and swept-collision simulation.
- `gojo_hollow_purple/experience.js`: MediaPipe hand-tracking loop, gesture state machine, procedural audio, and Canvas renderer.
- `gojo_hollow_purple/gojo_hollow_purple.html` and `experience.css`: interface, accessibility readouts, and reduced-motion support.
- `gojo_hollow_purple/smoke-test.cjs`: 24 dependency-free regression tests covering gesture transitions, collision physics, cooldowns, and camera cleanup.
- `gojo_hollow_purple/gojo_hollow_purple.py`: preserved native Python prototype.
- `gojo_hollow_purple/README.md` and `RESEARCH.md`: full gesture protocol, design notes, and deployment constraints.

## Verification

Requires Node 22+:

```sh
cd gojo_hollow_purple
node --check experience.js
node --check combat.mjs
node smoke-test.cjs
```

## License

MIT. See [LICENSE](LICENSE).
