# vendor

`mediapipe/` is @mediapipe/tasks-vision 1.5.0 from npm (Apache-2.0, LICENSE and NOTICE alongside): `vision_bundle.mjs`, its typings, `vision_wasm_module_internal.js` and `.wasm`.

`vision_bundle.mjs` carries one local patch that stops its usage logging to Google (see `mediapipe/NOTICE`). Update it again after any upgrade.

`hand_landmarker.task` is the Hand Landmarker (full) model, Apache-2.0. The file from Google's storage bucket (`hand_landmarker/float16/latest`) and the one in the Hugging Face repo litert-community/MediaPipe-HandLandmarker-Full are identical (sha256 starts `fbc2a300`). The model card PDF comes from that Hugging Face repo, since Google's own link is dead.

Sizes in bytes, which `src/tracker.js` uses for download progress and `test/hands-tracker.test.js` checks: wasm 13,793,942, loader 345,266, model 7,819,105.
