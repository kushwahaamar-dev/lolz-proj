The picture: raw WebGL 2, no library.

    import { createStage } from "./stage/stage.js";
    const stage = createStage(canvas);          // throws a StageError with .code "no-webgl2" or "no-float-targets"
    stage.set({ flashes: true, quality: "auto" });   // quality "auto" or 0 to 3
    stage.resize();                              // after the canvas changes size
    stage.draw(scene, video);                    // once per ritual step; picture is a video, image, canvas or ImageBitmap

`draw` returns false when it drew nothing (context lost, canvas without size). The canvas follows the device pixel
ratio up to 2. A lost context is restored by itself and the hole texture starts empty. `stage.stats` has the last GPU time
(where the browser has a timer query), the quality level and the render size. `stage.reset()` is for a clock that jumps back.
`stage.dispose()` gives the graphics memory back.

Files
- `stage.js` passes, textures, quality governor, context loss
- `look.js` turns a Scene into the numbers the shaders read, and decides the flash and the key drawing (no GL, tested in node)
- `shaders.js` the GLSL
- `noise.js` the 64 cube of noise baked on the CPU
- `gl.js` small helpers

What it does with a scene
- Blue pulls the picture in and turns it, Red pushes it away in rings, both light it with the picture's own relief.
- While they join they circle each other faster and faster; the spiral between them is drawn in their two colours.
- At the meeting the picture becomes a key drawing for 250 ms (three drawings, redrawn on twos). Not with flashes off.
- Purple bends the picture like light round something heavy, with a little colour split, and takes light away.
- A release makes one flash (not with flashes off). The cut is written into a float texture as the time each pixel
  comes back, so overlapping shots keep their own healing, and the torn edge is found from that time.
- With flashes off: no flash, no key drawing, lights fade slowly, swallowing the view takes almost twice as long.
- Quality steps: render size, bloom levels, noise octaves, march steps and lens taps. In "auto" it steps down when the GPU
  time goes over 10 ms (20 ms on a phone) and slowly back up.
