# Getting started

Render a Gaussian-splat scene inside a three.js app with VLAM! in a few
minutes: install, set up the WebGPU renderer, load a scene, and drive the
per-frame update loop.

Every multi-line snippet in these guides is a real, compile-verified file
under [`samples/`](https://github.com/Voluma-ai/vlam/tree/main/docs/guide/samples), copy from there if you want the full imports.

## Install

```bash
npm install @voluma/vlam three
```

`three` is a peer dependency (`>= 0.186.0`).

To develop against a checkout instead, `npm link ../vlam` works, with the
usual caveat: make sure your bundler resolves exactly one copy of `three`.

## The minimal app

Renderer, camera, one splat mesh, a render loop:

```ts
import * as THREE from 'three/webgpu';
import { SplatMesh, createWebGPURenderer } from '@voluma/vlam';
import { loadSplatData } from '@voluma/vlam/loaders';

const renderer = await createWebGPURenderer();
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, innerWidth / innerHeight, 0.01, 100);
camera.position.set(1, 0.5, 1.4);
camera.lookAt(0, 0, 0);

const splats = new SplatMesh(await loadSplatData('/scene.sog'));
scene.add(splats);

renderer.setAnimationLoop(() => {
 splats.update(camera, renderer); // uniforms + GPU depth sort
 renderer.render(scene, camera);
});
```

<!-- full file: docs/guide/samples/getting-started-basic.ts -->

Notes on the lines that matter most:

- **`splats.update(camera, renderer)` must run every frame, before
  `renderer.render`.** It updates the projection uniforms and schedules the
 GPU depth sort that keeps splats blending back-to-front. Skipping it leaves
 the scene sorted for a stale camera.
- **`createWebGPURenderer()` is the renderer boilerplate, once.** It requests
 the adapter, then owns the `requestDevice` call so it can ask for two things
 three would not: the adapter's advertised buffer/texture maxima as
  `requiredLimits` (WebGPU's default `maxStorageBufferBindingSize` is 128 MiB,
  which large streamed or unified scenes blow past around 8M splats), and every
  adapter feature as `requiredFeatures`, `core-features-and-limits` above all,
  without which three treats the backend as compatibility-mode. It also omits `powerPreference` on Windows, where Chrome ignores
  it and warns ([crbug.com/369219127](https://crbug.com/369219127)). It falls
  back to WebGL2 like a plain `new THREE.WebGPURenderer()`; pass
  `requireWebGpu: true` to throw instead. It leaves renderer MSAA (`antialias`)
  **off**: a splat's edge is already transparent at 3σ, so MSAA costs a large
  share of frame time and changes nothing visible. Pass `antialias: true` only
  when hard-edged meshes or overlays share the canvas (it logs a one-time
  warning). Every `WebGPURenderer` option passes
 through, and applications that must own device creation themselves can still call
  `recommendedWebGpuRequiredLimits` / `webGpuPowerPreferenceOptions` directly.
- **Leave `outputColorSpace` alone.** three's default is already
  `SRGBColorSpace`, and the splat shader converts its display-ready sRGB colors
 to the working color space itself, so setting it restates the default, and
 changing it is what breaks the colors.
- **Orientation is normalized for you.** `SplatMesh` orients every known
 format to three.js Y-up by default (the classic `rotation.x = Math.PI` flip
 for 3DGS scenes is built in). Pass `orientation: 'source'` in the options to
 render in the raw data frame instead.

A real app will add camera controls, the demo uses
[camera-controls](https://github.com/yomotsu/camera-controls), calling
`controls.update(delta)` at the top of the same loop; VLAM! deliberately
ships no controls of its own.

## Resizing

Update both the drawing buffer and camera projection when the viewport changes:

```ts
export function resizeRenderer(
  renderer: THREE.WebGPURenderer,
  camera: THREE.PerspectiveCamera,
): void {
  renderer.setSize(innerWidth, innerHeight);
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
}
```

<!-- full file: docs/guide/samples/getting-started-resize.ts -->

Call it once after creating the renderer and from your application's resize
handler. Keep the animation loop running normally; `splats.update` reads the
new camera projection on its next frame.

## Loading a local file

`loadSplatDataFile` decodes a `File` from a drop or `<input type="file">` in a
Web Worker, nothing is uploaded, nothing blocks the main thread:

```ts
import { SplatMesh } from '@voluma/vlam';
import { loadSplatDataFile } from '@voluma/vlam/loaders';

export async function onFilePicked(file: File): Promise<SplatMesh> {
  // Decoded in a Web Worker; the bytes never leave the device.
  const data = await loadSplatDataFile(file, {
    onProgress: (loaded, total) => console.log(`read ${loaded} / ${total} bytes`),
  });
  return new SplatMesh(data);
}
```

<!-- full file: docs/guide/samples/getting-started-file-input.ts -->

## Cleaning up

Splat meshes own GPU resources (pool textures, sorter buffers, pick passes)
that three.js does not free for you:

```ts
export function teardown(scene: THREE.Scene, renderer: THREE.WebGPURenderer, splats: SplatMesh) {
  renderer.setAnimationLoop(null);
  scene.remove(splats);
  splats.dispose(); // frees pool textures, sorter buffers, pick resources
  renderer.dispose();
}
```

<!-- full file: docs/guide/samples/getting-started-dispose.ts -->

Disposing is safe while loads or picks are in flight, pending picks resolve
`null`, and a `StreamedSplatMesh` stops its streaming.

## Render-only static memory

A static scene that will never be queried or edited can release its CPU pool
mirrors after the first successful WebGPU draw:

```ts
import { SplatMesh } from '@voluma/vlam';
import { loadSplatData } from '@voluma/vlam/loaders';

export async function loadRenderOnlyScene(url: string): Promise<SplatMesh> {
  const data = await loadSplatData(url);
  return new SplatMesh(data, { storageMode: 'render-only' });
}
```

<!-- full file: docs/guide/samples/getting-started-render-only.ts -->

The default remains `storageMode: 'editable'`. Render-only mode is limited to
standalone static `SplatMesh` instances on WebGPU: it preserves drawing,
transforms, GPU picking, and shader-only controls, but rejects spatial queries,
range and channel writes, compaction, shared/dynamic pools, unified sources,
subclasses, CPU worker sorting, and WebGL2. Check
`splats.cpuStorageReleased` after a draw and drop
your own `data` reference; the mesh cannot release arrays still retained by the
application. A render-only mesh is bound to the first WebGPU renderer that uses
it. Recreate the mesh from source data when replacing that renderer or
recovering from device loss.

## Non-uniform scale

A splat mesh scales like any three.js object, including **per-axis
(non-uniform) scale**, which renders, sorts, picks, and answers spatial
queries correctly (the Gaussian math is linear-map exact, `Σ' = A·Σ·Aᵀ`):

```ts
export function squashForTabletop(splats: SplatMesh): void {
 splats.scale.set(2, 0.5, 1); // stretch x, flatten y
}
```

<!-- full file: docs/guide/samples/getting-started-nonuniform-scale.ts -->

Animating scale per frame is cheap, it flows through matrix uniforms, never
a data re-upload. See the "Non-uniform scale" section in
[`capabilities.md`](https://github.com/Voluma-ai/vlam/blob/main/docs/capabilities.md) for exactness notes (view-dependent SH
under strong anisotropy is a documented approximation), and try
`?scale=2,0.5,1` in the demo.

## WebGL2 fallback

There is no separate code path to write: the shaders are TSL, so the same
graph compiles to WGSL on WebGPU and GLSL on WebGL2, and
`THREE.WebGPURenderer` falls back automatically where WebGPU is unavailable.
Static and streamed rendering, picking, and spatial queries all work on the
fallback; the exceptions are `UnifiedSplatMesh` (gate it with
`supportsUnifiedSplatMesh`, see [Unified rendering](https://github.com/Voluma-ai/vlam/blob/main/docs/guide/unified-rendering.md))
and `wgslFn`-based effect presets like `revealPreset`. Details:
[WebGL2 scope statement](https://github.com/Voluma-ai/vlam/blob/main/docs/capabilities.md#webgl2-scope-statement).

## Next

- [Terminology](https://github.com/Voluma-ai/vlam/blob/main/docs/guide/terminology.md), capture vs data vs mesh vs source.
- [Loading captures](https://github.com/Voluma-ai/vlam/blob/main/docs/guide/loading-scenes.md), formats, errors, progress, cancellation.
- [Streaming & LOD](https://github.com/Voluma-ai/vlam/blob/main/docs/guide/streaming-and-lod.md), captures larger than GPU memory.
