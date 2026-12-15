# Changelog

All notable changes to **VLAM!** are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> **Versioning.** From `1.0.0` the public API follows semantic versioning:
> breaking changes only land in a major release and are marked **Breaking**
> under _Changed_.
> Anything marked `@experimental` in the API reference is outside that
> guarantee and may change in a minor release: today the
> `@voluma/vlam/projection/compute` strategy, the `@voluma/vlam/unified/pooled`
> entry, `SplatMesh.getUnifiedSourceView()`, and `SplatMeshOptions.foveationMode`.
> The `[vlam:*]` console
> traces and the SH / projection fallback reason strings are diagnostic output,
> not API.


> **Git history.** The public repository starts at `0.2.0`. Earlier `0.0.x`
> package.json bumps were internal: they are recorded below, not as tags. Do
> not invent historical tags.

## [Unreleased]

### Added

- **Experimental Animated SOG (`.asog`) clips.** `loadSplatClip` reads
  [Animated SOG](https://github.com/arrival-space/animated-sog) v1 files
  (by the `.asog` extension or `format: 'asog'`), also through
  `loadAsogClip`, which returns an `AsogClip` with the soundtrack's bytes
  (`audio`, not played) and `clipCount`. On WebGPU a `SplatModifier`
  evaluates every splat's TRiGS rigid-body motion from a motion texture
  uploaded once; WebGL2 and worker sorters play worker-evaluated frames, which
  skip every splat outside its life window (a 400k-splat clip: 27 ms per
  frame, from 54 ms). Multi-clip timelines with fades are supported. The
  worker-safe decoder and CPU motion are on the new `@voluma/vlam/formats/asog`
  subpath (`parseAsog`, `evaluateAsogFrame`), a port of the MIT reference
  decoder that keeps the motion in float32. Clips are y down: turn the mesh
  180° about X. The loader, its decode worker and GPU driver are a separate
  chunk (about 13 kB gzip) fetched on the first `.asog` load; the
  `@voluma/vlam/dynamic` entry grows by about 3 kB gzip.
  `/asog-harness.html?src=<url>` plays a clip on the dev server.
- **`SplatClipMesh` frame path evaluates ahead.** Frames are requested as
  soon as there is room in the prefetch window instead of after the previous
  one is shown, and a clip whose source has several workers keeps that many
  evaluations in flight (`.asog` uses two; `.csgs` one).
- **`SplatClipMesh.motionModifiers`.** The modifiers a clip's GPU path puts
  on `modifiers` (its motion; empty on the frame path), for hosts that
  restack `modifiers` from their own slots: put them first, as
  `SkinnedSplatMesh.skinModifier`.
- **`PooledUnifiedSplatMesh` `liveContent` sources (experimental).**
  `addSource(mesh, { liveContent: true })` uploads a source that rewrites
  fixed slots every frame (a `SplatClipMesh` on its frame path) as it is
  written, drawn through the last installed order, instead of holding it for
  the next combined CPU sort. On WebGL2 a clip in a large scene then moves at
  frame rate while its depth order against the scene trails by one sort.
- The demo viewer plays `.asog` clips from `?scene=`, from a dropped or picked
  file, and inside another scene with `?clips=<url>[,…]` (sorted with the
  scene on WebGPU, and on WebGL2 through one shared pool and a pooled draw).
- **`.asog` decodes while it downloads.** `loadAsogClip` streams the response
  into the clip's worker, which decodes each stream as soon as its bytes have
  arrived, and `onProgress` reports streams decoded as well as bytes fetched.
  `asogMotionBounds` skips the splats whose motion cannot leave the box
  (the same box, 1.14 s → 0.12 s on a 400k-splat clip). Together they cut
  fetch-to-first-frame on that clip from about 2.9 s to about 1.9 s in Chrome.
- The demo plays `.asog` soundtracks at the clip's rate (`?clipSpeed=<rate>`
  sets it), silent while paused or in reverse; the "Play an Animated SOG
  clip" example does the same, with a speed menu and a synthetic soundtrack
  on its default clip. `docs/formats/asog-notes.md` lists the sync rules.

- **Experimental `@voluma/vlam/dynamic`: animated Gaussian splats.** One
  app-facing API, all driven by a three.js `AnimationMixer`, with formats
  behind it:
  - **Captured 4D clips.** `loadSplatClip(url, { format, onProgress, signal })`
    loads a clip in any format VLAM reads (`SPLAT_CLIP_FORMATS`; today
    Faltwerk `.csgs`, given by its `scene_*.json`, also through
    `loadCsgsClip`) and returns a format-neutral `SplatClip` (`fps`,
    `totalFrames`, `bounds`, `shBands`, `frame(index)` for a snapshot).
    `SplatClipMesh` plays any `SplatClip` with the transport of a glTF
    animation: an `AnimationMixer` rooted at the mesh drives its `time`
    (seconds) through `mesh.animation`, so pause, scrub, `timeScale`, reverse
    and the loop modes come from the `AnimationAction`. A format may bring a
    GPU path: for `.csgs` on WebGPU a `SplatModifier` evaluates the curves,
    standalone or as a `UnifiedSplatMesh` source, with resident sections
    (`residentSections`) and direction-aware staging under a shared
    `SplatClipStagingBudget`. Every format plays on the frame path
    (`playback: 'frames'`: WebGL2, a worker sorter, or a clip the GPU path
    cannot hold), and an app can play its own format by implementing
    `SplatClip`. `whenShown()` resolves once
    the drawn frame is exactly `time`'s (and rejects if it failed); failures
    fire an `error` event, logged when nobody listens.
  - **Rigged splats.** `SkinnedSplatMesh` skins a static splat by a
    `THREE.Skeleton`, like `THREE.SkinnedMesh`: up to four bone indices and
    weights per splat, `bind(skeleton, bindMatrix?)`, a skin modifier and its
    position-only sort twin, sort bounds that follow the pose, and
    `posedSplatData()` for CPU queries. glTF bone clips, cross-fades, action
    weights, additive clips and IK all apply. `computeSplatSkinWeights`
    transfers a rigged proxy mesh's skin to a splat (`splatToProxy` when the
    two were made in different frames).
  - **Rigged splats in glTF.** `loadSplatGltf(source, options)` loads
    Gaussian splats from a glTF under the ratified `KHR_gaussian_splatting`
    extension, from a URL, the file's bytes, or a glTF the app's own
    `GLTFLoader` already parsed. Each splat primitive becomes a `SplatMesh`
    in place in the glTF's scene; a primitive with `JOINTS_0` / `WEIGHTS_0`
    on a skinned node becomes a `SkinnedSplatMesh` bound to that skeleton, so
    the file's clips under an `AnimationMixer` move the splats
    (`skinning: false` loads it unskinned, in the bind pose). Clips may carry
    playback hints in `extras.vlam` (`SplatGltfClipHints`: `loop`,
    `repetitions`, `additive`), and clips flagged additive are made additive.
    Degree-0 color only. A file with its splats under
    `EXT_meshopt_compression` loads given a `GLTFLoader` with a meshopt
    decoder (the `loader` option), and `/splat-gltf-harness.html?url=<glb>`
    plays either kind on the dev server.
  - The demo's `?effects=4dgs`, `/csgs-harness.html` and the rigged
    procedural goose (`?scene=procedural:goose`) run on this API. VLAM's own
    clip, the goose walking and honking (`assets/goose-walk/`, 3.2 MB,
    written by `scripts/generate-goose-clip.mjs` with a dev-only `.csgs`
    encoder), plays in the new "Play a Faltwerk 4DGS" example, and "Rig and
    animate splats" rigs `assets/goose.sog` with bone clips. The decoder
    subpath `@voluma/vlam/formats/csgs` stays worker-safe and three-free.
    See `docs/guide/dynamic-splats.md`.
- **`SplatMesh.displacementBounds`** (experimental): a mesh-local box a
  modifier declares for the splats it moves, united with the data bounds for
  every sort path, a unified draw's view of the mesh and `computeSplatBounds`,
  so displaced splats no longer clamp to the end sort keys.
- **SOG version 3.** `parseSog`, `parseSogDirectory` and every loader that
  reads SOG (bundled `.sog`, Streamed SOG chunks, `.lcc2` tiles) now decode
  version 3 alongside version 2: exponential-map rotations, `(a / 204)²`
  opacity (values above 1 clamp to 1), 24-bit shN labels, and 4-band shN
  (band 4 is dropped, rendering 3 bands). `model: "antialiased"` sets
  `antialias`; `blind`, `extras` and `comments` are ignored.
- **`StreamedSplatMeshOptions.retainCoarsestChunk`** (and the
  `retainsCoarsestChunk` getter). A suspended chunk-page `.rad` mesh in a shared
  pool (budget 1) can now give the pool page of its coarsest chunk to a drawing
  sibling and reinstall it from the decoded chunk the scene already keeps, with
  no download, when it draws again. Without it every constructed capture pins
  that page for its lifetime: a host that kept a timeline's captures constructed
  but suspended ran a phone's 19-page pool out of pages, and the capture on
  screen evicted its own pages forever (0 splats drawn at a 1.1M budget).
  Default `false`, so existing hosts keep the pinned page.
- **Sources shared by several unified meshes.** A source registered with more
  than one `UnifiedSplatMesh` (split-screen views, or an old mesh drawing while
  its replacement prepares) now keeps one visibility per mesh: it counts as
  showing while any of them shows it, and its standalone draw comes back only
  when the last one removes it or is disposed. Before, the last
  `setSourceVisible` writer decided, and removing the source from one mesh
  restored its standalone draw under another that still drew it.
  `SplatMesh.setUnifiedPickVisibility` takes an optional owner; without one it
  still applies to every claim. (#138, #128)
- **`drawable` on `getDrawPublicationSnapshot()`** for both unified meshes: the
  draw has an order to show, without waiting for a rendered frame like `ready`.
  A host replacing a unified mesh can switch to the new one as soon as it is
  true. (#138)
- **`renderSplatDepth` in `@voluma/vlam/effects`: real splat depth for post
  effects.** Renders the alpha-tested depth of every visible splat draw in a
  scene into a render target (default cutoff alpha 0.5), so fog, aerial
  perspective and depth of field can stop at splat surfaces instead of a
  collision proxy. It draws what is prepared without sorting, updating LOD or
  acknowledging a staged generation, skips staged draws with color writes off,
  and works on standalone meshes and both unified draws. The three draw classes
  now carry a shared `isSplatDraw` brand. (#127)
- **`ctx.cameraWorld` on `SplatContext`.** The camera position in world space,
  built lazily from `cameraLocal` and the mesh's (or, in a unified draw, the
  source's) world matrix. A modifier that needs it no longer has to hand-roll
  a camera uniform: TSL `cameraPosition` throws in a unified draw's compute
  gather. Unavailable in `sortDisplacement` modifiers, like `worldCenter`.
  Optional on the type, like `localToView`, so code that builds its own
  context still compiles. (#136)
- **`lodLevelDebugModifier` in `@voluma/vlam/effects`.** The false-color view
  of a streamed mesh's resident LOD levels (red finest to blue coarsest, magenta
  where nothing is written yet), which pairs with
  `StreamedSplatMesh.setLodLevelDebug(true)`. It was demo code that hosts
  copied; the entry also exports the channel name as `LOD_LEVEL_CHANNEL`. (#136)
- **Public settle accessors on `StreamedSplatMesh`.** `hasPendingWork`,
  `isLodCommitBlockedBySort` and `displayGeneration` let a host that sequences
  crossfades or loading covers around streamed loading read that state without
  reaching into private fields. `SplatMesh.activeListRevision` and
  `lastUpdateTimings` (typed `SplatUpdateTimings`, and
  `StreamedSplatUpdateTimings` with the streaming stages) do the same for
  diagnostics. (#126)
- **Exports for values hosts used to mirror.** Core now exports
  `streamedPoolCapacityFactor` and `MAX_DRAWABLE_SPLATS` (to cap a streamed
  budget by what the pool textures can hold), `sortStrategyLabel` with the
  `SplatSortStrategyName` type, and `writeCovariance` (for `SplatData` built
  from scales and rotations). `@voluma/vlam/sorting/radix` exports
  `sortStrategyFromName`, which turns `'radix'` and `'exact'` into their
  factories; `@voluma/vlam/unified` re-exports the
  `UnifiedDrawPublicationSnapshot` and `UnifiedSplatPerformanceTimings` types.
  (#130, #133, #132 types, #139 item 2)
- **`ModifierSlots` hooks for hosts with a unified draw.** `occupiedSlots`
  lists the filled slots in order, the `onOccupancyChange` constructor option
  is called when a slot fills or empties (not on an occupant swap), and
  `modifiersExcluding(names)` returns the stack without some slots, for an
  effect the draw owner provides itself. (#140)
- **`createWebGPURenderer({ rejectFallbackAdapter: true })` and
  `isWebGpuBackend(renderer)`.** The option treats a software adapter
  (SwiftShader) as no adapter and uses three's WebGL2 backend, so a host no
  longer has to probe the adapter and build the renderer itself. The accessor
  replaces the `backend.isWebGPUBackend` cast. (#139, item 4)
- **`SplatMesh.sortDisplacement` and `invalidateSortDisplacement()`: sort
  splats where displacement modifiers draw them.** A standalone WebGPU mesh
  folds the listed modifiers' `offset` into its counting, radix and exact sort
  keys, so a chunk a transform volume carries through other geometry blends in
  the right order. `invalidateSortDisplacement()` re-sorts a stationary camera
  at the sort cadence after an animated uniform write, on standalone meshes
  and in unified draws. Opt-in and empty by default (the original sort pass).
  The WebGL2 worker sorter and placement pools are not covered. See
  [Sorting displaced splats](docs/guide/effects-and-modifiers.md#sorting-displaced-splats).

- **Experimental `@voluma/vlam/formats/csgs`: Faltwerk 4D Gaussian splat
  sections.** A proof of concept for dynamic (4DGS) playback: `CsgsDecoder`
  decodes version-1 `.csgs` sections (rANS entropy coding, per-splat hat
  curves for position, rotation, log-scale, opacity and DC color, static
  degree-3 SH) bit-exactly against the reference decoder's fixtures;
  `prepareCsgsSection` dequantizes a section and `evaluateCsgsFrame` evaluates
  it at a frame time into `SplatData` with per-splat packed SH, for a
  dynamic-capacity `SplatMesh`. The default loaders do not know the format;
  the new dev harness (`/csgs-harness.html`) shows host-driven playback:
  worker decode, CPU frame evaluation and a whole-set pool swap per frame, on
  WebGPU and WebGL2. Later container versions (SH codebooks, motion
  prediction, follow masks, requantization, B-splines) are rejected with a
  clear error. See `docs/formats/csgs-notes.md`.

- **`SplatSceneBudget` bounds a scene made of several whole files.** Pass one
  budget as `sceneBudget` to every `loadSplatData` / `loadSplatDataFile` /
  `ChunkLoader` load of the scene: each file is thinned in the load worker to
  its share, keeping its most visible splats, so the total never exceeds the
  device's default budget (or a tighter `total`), and never 2²⁴. A file takes
  what is free; `budget.plan(urls)` splits the budget in proportion to each
  file's header count first (`peekSplatCount` reads it with a few small range
  requests). When a file added later does not fit, the meshes already built
  from the budget shrink to their proportional shares (by original file size)
  first, keeping their most visible splats and reallocating their pool
  textures, so the memory is actually returned. The mesh built from the data
  gives its share back on `dispose()`. Budgeted data carries
  `SplatData.drawOrder`, its splats ranked most visible first. Streamed
  formats are not counted. Size a `UnifiedSplatMesh` over budgeted sources
  from `budget.total`, not from the sum of each `mesh.capacity`: a shrunk
  mesh keeps its original draw-list capacity, so that sum can exceed 2²⁴ and
  throw. Paying for it: `/loaders` gzip 34.8 kB → 40.6 kB (header peeks and
  thinning in the decode worker) and the composed unified graph 90.4 kB →
  105.9 kB (`SplatMesh.shrinkToBudget` in core).

### Changed

- **`computeProjection({ mode: 'auto' })` now covers large static scenes on
  Apple Silicon Macs.** Static, self-owned, counting-sorted meshes of at least
  3.5M splats choose compute projection on an identified Apple Silicon Mac
  (macOS, no touch, Apple/Metal adapter), with or without SH and under the
  default `quality` profile (reason `auto-large-static-apple-silicon`). On an
  Apple M3 a 4.59M-splat PLY went from 18 to 57 fps and a 4M SH3 SOG from 14
  to 32 fps. The demo now passes the `auto` strategy unless
  `?projectionStrategy=` is set.
- **`computeProjection({ mode: 'auto' })` no longer locks a vertex choice made
  for a passing state.** A mesh that was in an XR session, drawn by a unified
  owner, placed per source or carrying a modifier (a reveal, for example) on
  its first prepare stayed on vertex projection for its lifetime. Those four
  reasons (`auto-xr`, `auto-unified-source`, `auto-source-placement`,
  `auto-modifiers`) now leave the choice open, and the mesh resolves again on
  the next prepare. Choices that rest on the device or the scene, and every
  compute choice, are still made once.
- **`SplatDeviceProfile.isMacDesktop`** flags a Mac desktop browser (macOS, no
  touch). The library default profile is unchanged; the demo uses it to opt
  static whole-file scenes into `balanced` on Macs (an Apple M3 in Safari at
  DPR 2, 4.59M-splat PLY under compute projection: 181 ms to 34 ms between
  submitting a frame and the GPU finishing it). Streamed scenes keep `quality`.
- **A suspended chunk-page mesh sheds every finer page under pool pressure.**
  `shedPoolRows` kept one cut's pages (at least one) even for a mesh suspended
  at budget 1, which displays nothing. It now keeps none of them, so a drawing
  sibling can use the rows; the coarsest chunk still stays unless
  `retainCoarsestChunk` is set.
- Developed and tested against three.js r187, with `@types/three@0.187.0`
  declarations in full: the r186 declaration shim is gone. The peer range
  stays `three >=0.186.0`, and every fix below also runs on r186.
- Browser checks run on Playwright 1.64.1. Playwright 1.57 cannot install
  Chromium's system libraries on GitHub's `ubuntu-latest` (Ubuntu 26.04)
  runners, which failed the `browser` CI job and the release workflow.
- Dev tooling patched for open `npm audit` findings: `vite` 6.4.5, `vitest`
  and `@vitest/coverage-v8` 4.1.12, `wrangler` 4.157, and overrides for
  `markdown-it` 14.3.3, `sharp` 0.35.5, `undici` 7.30.1 and `minimatch` 11.0.4.
  TypeDoc still needs `minimatch` 10 (it calls `matchOne`, which 11 removed), so
  one moderate, dev-only `minimatch` finding remains under `typedoc` until
  TypeDoc supports 11. `npm audit --omit=dev` is clean; the published package's
  only dependency is the `three` peer.

### Fixed

- **A streamed mesh on a shared pool no longer stages past its own draw list.**
  Staging was admitted against the pool's free rows, but a pooled mesh draws at
  most its own `{ capacity }`. A classic `.lcc` main on a WebGL2 pooled scene
  staged replacement runs it could never activate, every commit threw
  `activateRecord: capacity exceeded` and the swap stalled above its budget.
  Streaming now admits against the new `SplatMesh.drawableFreeSplatCapacity`,
  which equals `freeSplatCapacity` for a mesh that owns its pool.
- **Standalone depth of field fades opacity again on three r187.** Without
  antialias, a `SplatMesh` with a nonzero aperture drew its widened splats at
  full opacity. r187 re-emits a vertex varying's initial value in every branch
  that reads it, and the DoF visibility cull read the fade back from its
  varying. Both display materials now keep the fade in a vertex variable.
- **Compute projection works on three r187.** r187 rejects an indirect
  dispatch for a pass built with a count, so `projectionStrategy: 'compute'`
  threw on its first sort. The indirectly dispatched sort and SH-cache passes
  are now kernels bounded by the GPU visible count.
- **A pick no longer freezes the canvas on three r187.** r187's `compileAsync`
  snapshots the render target bound at the call for its precompile work items
  and re-binds it whenever precompilation finishes after one of its yields, so
  the picker's one-pixel target stayed bound once the compile settled and every
  later frame drew into it: the page kept running but the canvas never updated
  (first seen when dropping an asset into a Voluma scene). The picker now
  restores the host's render target again after `compileAsync` settles.
- **Picking several meshes at once works on three r187.** Overlapping pick
  compiles on one renderer threw inside three's `compileAsync`; picker compiles
  now run one at a time per renderer.
- **`UnifiedSplatMesh` sources no longer collapse to specks when a modifier
  reads `ctx.normal` inside an `If`.** The gather built the normal from the
  same covariance node it writes out, and three r186 emitted that shared node
  inside the modifier's branch: where the branch did not run (a light out of
  range, say), the gathered covariance was zero and every splat drew as a tiny
  see-through speck. `localCenter`, the post-SH color and the texel had the same
  hazard for modifiers reading them per branch. The gather now materializes all
  of these ahead of the modifier stack.
- **Standalone `SplatMesh` no longer moves splats to the mesh origin when a
  modifier reads a context field only inside an `If`.** The material path had
  the same three r186 hazard as the gather: `ctx.normal`, `localCenter`,
  `sourceCenter`, `worldCenter` or `viewCenter` read only in a branch (inside an
  inline `Fn`) made the splat center read as zero wherever that branch did not
  run. The per-splat inputs and the modifier fold now build inside the vertex
  `Fn`, pinned ahead of the stack. As a side effect the modifier stack is
  emitted once per vertex shader; the `balanced` / `smooth` profiles used to
  emit it again in both arms of the contribution test.
- **Context fields are safe in any number of sibling `If` branches.** From the
  third sibling on, three r186 read a temp that only an earlier sibling
  assigned, so a per-light loop over eight lights saw `ctx.normal`,
  `worldCenter`, `viewCenter`, `localToView` or a channel as zero in most
  lights. The modifier fold now builds each lazy field once per TSL scope that
  reads it, pinned to that scope's var, and pins a modifier's outputs before
  the next modifier reads them. Fields are still only built when read. Hosts
  can drop the `.toVar()` workaround for bare context fields; an expression a
  modifier builds itself and shares across three or more branches still needs
  one (see the effects guide). three's own fix lands in r187.
- **Pooled WebGL2 sources pick their own splats again.** A source drawn by
  `PooledUnifiedSplatMesh` is hidden and picks through its own pass, which reads
  the source's active list by instance. WebGL2 has no storage buffers: three
  bound that list as a per-vertex attribute, so every pick instance drew one
  quad from rows 0-3, and `SplatMesh.pick` / `pickMany` and the pooled `pick`
  missed the source or hit a screen-wide plane. The list now steps per instance
  on WebGL2; WebGPU is unchanged.
- **`pickMany` on WebGPU no longer mirrors multi-row batches.** WebGPU reads the
  pick target back top row first, but the batch indexed rows from the bottom,
  so points on different rows took each other's depth (a symmetric batch around
  an object returned hits above it and misses on it). Single-row batches and
  `pick` were unaffected.
- **Local `git push` preflight no longer runs two Playwright workers.** CI
  already honors the single-worker SwiftShader policy in `playwright.config.ts`;
  the hook still passed `--workers=2`, so a WebGL2 probe (paint) could lose its
  context the moment a WebGPU worker started and fail with pageerror `"undefined"`.
- **Whole-file scenes above 16.7M splats now load instead of failing.** A
  `.sog`, `.ply`, `.spz`, `.splat` or `.ksplat` with more splats than one
  `SplatMesh` can draw (2²⁴) was rejected ("above the supported maximum").
  The loaders now keep the 2²⁴ most visible splats (opacity × size, ties thinned
  evenly across the file) and drop the rest, set `SplatData.sourceCount` to the
  original count, and log a warning. Files up to 2²⁵ splats decode; above that,
  or to keep every splat, convert to Streamed SOG.
- **`UnifiedSplatMesh` rejects a work buffer above 2²⁴ slots** instead of
  drawing a corrupt permutation. Its draw indexes the work buffer through a
  float32 `splatIndex`, exact only up to 2²⁴, so a capacity sized as the sum
  of several large sources either failed with a storage-buffer error or, on a
  device with a large binding limit, silently drew the wrong splats past that
  index. The constructor now throws a `RangeError` naming the limit.
- **SOG chunks no longer fail when Safari loses the decode context.** Safari
  26.6 drops the worker's WebGL2 readback context under GPU pressure beside a
  WebGPU renderer, so every retry of a SOG or LCC2 chunk failed with "Could not
  allocate a WebGL texture" and a single-chunk scene never appeared. A lost
  context now switches that worker to the `ImageDecoder` or canvas decode.
- **Compute projection drew only the farthest splats above 1000 splats.** Since
  0.13.1 the standalone projected sorter ordered the full active list while the
  indirect draw count was the culled visible count, so the draw dropped every
  near splat and culled splats read projected slots left over from earlier
  poses (frozen streaks). It now always sorts the compacted visible list. A 4M
  SOG on an iPhone 15 Pro: 40 fps vs 26 with vertex projection, same image;
  Pixel 8a: 54-60 fps vs 13.
- **Compute projection no longer shimmers up close.** The projected sorter
  scaled its depth buckets to the visible count, which is smallest exactly when
  the camera is close, so near splats tied and the unstable scatter reshuffled
  them every sort. It keeps the capacity-sized histogram (as the vertex path
  does) and no longer reads the visible count back from the GPU.

### Changed

- **Thinning a `.sog` or 3DGS `.ply` no longer decodes the splats it drops.**
  A bundled SOG or uncompressed PLY above 2²⁴ splats, or above its share of a
  `SplatSceneBudget`, is now scored from its opacity, scales and rotations and
  thinned while decoding, so the worker only allocates output arrays for the
  splats it keeps (40 bytes per dropped splat, plus packed SH, no longer pass
  through memory). A local PLY pays one extra read pass for the scoring. The
  kept set is identical to the previous decode-then-thin result. `parseSog`
  and `parseSplatPly` take the same limit as `options.maxSplats`. Compressed
  PLY, SPZ, SPLAT and KSPLAT still decode fully before thinning.
- **Faster radial radix sort.** GPU radix sorts with the `radial` metric now
  use a 16-bit key warped toward the camera (`1 - sqrt(1 - u)`), so they run
  four passes instead of six. Near-camera steps stay sub-millimetre (about
  0.5 mm at 1 m in a 300 m range); far steps grow to about 1 cm at 300 m.
  `depth` and exact sorts keep their 24- and 32-bit keys. Measured on an
  8M-splat LCC2 scene (RTX 3090): sort GPU time 7.3-8.9 ms → 4.1-4.9 ms.

### Fixed

- **LCC2 active set no longer overshoots the budget while turning.** In-view
  refinements used the per-tick append cap before out-of-view coarsening was
  reached, so old fine detail stayed resident and a turning camera held the
  active set 15-55% above budget. While over budget, swap groups that free
  more splats than they add now get their own per-tick allowance. On the same
  scene the peak while turning fell from 8.9-12.4M to 8.1-9.0M splats and
  render GPU time by about 15%.

## [1.1.0] - 2026-10-12

### Changed

- **Narrower experimental surface.** `MergedSplatMesh`, the `static-lod` entry
  (`StaticLodSplatMesh`, its options and progress types),
  `SplatPoolOptions.allowLatePackedSh`, the `sortStrategy` option and the
  `StreamedSplatPerformanceEvent` payload are now covered by the semantic
  versioning guarantee; the event payload may gain fields in a minor release,
  as any object type may. Console traces and fallback reason strings stay
  diagnostic output outside the API.
- **Strategies and tuning options promoted.** `radixSort()` / `exactSort()`
  from `@voluma/vlam/sorting/radix`, and the `storageMode`, `shEvaluation`,
  `foveationTargetPx`, `foveationDrawBudget`, `maxSplatAspect` and `lodAlpha`
  mesh options are now covered by the semantic-versioning guarantee. Their
  implementations, defaults and `auto` device heuristics may still be retuned
  in a minor release; the names and accepted values will not be removed before
  `2.0`. `@experimental` now remains only on `@voluma/vlam/projection/compute`,
  `@voluma/vlam/unified/pooled`, `getUnifiedSourceView()` and `foveationMode`.

### Fixed

- A `SplatMesh` drawn by a `PooledUnifiedSplatMesh` no longer sorts on its
  own when the host calls its `update()` with sorting enabled (for example
  during a handoff before the pooled draw has an order). That sort queued a
  publication only the owner could release, so the owner stopped capturing
  the mesh's new rows. Pooled tenants now always skip their standalone sort.
- Playwright's Vite server starts without file watchers, so `git push`
  preflight no longer dies with `EMFILE` on a machine that already runs
  `npm run dev` or other Vite processes. A failed preflight trailer now also
  keeps `[WebServer]` errors, which is how that class of failure shows up.

## [1.0.0] - 2026-10-11

### Changed

- **Stable release.** `1.0.0` is code-identical to `0.15.0` and starts the
  semantic-versioning contract: the public API of `@voluma/vlam` and its
  documented subpaths is frozen, breaking changes only land in a major release
  with a migration note, and the capability matrix in
  [`docs/capabilities.md`](docs/capabilities.md) records the validated devices.
  Anything marked `@experimental` in the API reference stays outside the
  guarantee (the `static-lod`, `sorting/radix`, `projection/compute` and
  `unified/pooled` entries, `MergedSplatMesh`, and the flagged
  `SplatMeshOptions` and `SplatPoolOptions` fields, including
  `allowLatePackedSh`), as do diagnostics: the streaming performance-event
  payload, console traces and fallback reason strings.
- The `unified/pooled` entry and `SplatPool`'s `allowLatePackedSh`, both new
  in `0.15.0`, are marked `@experimental`; `SplatPool.allocatePackedSh`, only
  called by `SplatMesh`, is `@internal`.
- The pre-release notices are gone from the README, the FAQ, the site hero,
  the examples index and the generated API reference.

## [0.15.0] - 2026-10-11

### Added

- `@voluma/vlam/unified/pooled`: `PooledUnifiedSplatMesh`, one CPU-sorted draw
  over every splat source that shares a `SplatPool`, for WebGL2 hosts where
  `UnifiedSplatMesh` (compute gather + GPU sort) is unavailable. The sources'
  exact active lists are concatenated into one worker sort keyed by each
  source's world matrix, and the result draws the pool rows directly through
  `splatIndex` / `sourceId` instance attributes - no gather, no copy. A streamed
  main and static or streamed markers now inter-sort on WebGL2 instead of the
  later draw painting wholesale over the other. Publication keeps the worker
  boundary: every source's pending rows upload together with the combined
  order, so the previous complete frame stays visible meanwhile. Per-source
  opacity, visibility, placement, LOD alpha (`.rad` beside plain sources) and
  packed-SH range are honoured. Browser check
  `pooled-unified.spec.ts` (both projects) verifies occlusion from either side,
  hide / fade / move / remove. Gate with `supportsPooledUnifiedSplatMesh`.
- Pooled draw: `setSourceDrawMask(source, drawn)`, a per-view draw mask that
  is a uniform write only. Unlike `setSourceVisible` / `setSourceOpacity` it
  never changes membership, so the installed order and an in-flight sort
  survive; views that share a camera (split panes) keep one mesh sorted over
  the union and flip the mask before each draw. Masked sources are not picked.
- Pooled draw: per-source modifier stacks (`setSourceModifiers`), evaluated
  in each source's local frame exactly as the compute path gathers them, so
  marker SDF shapes, marker lights, main-splat shaders, reveals and fog draw on
  WebGL2 as on WebGPU. Each distinct stack runs in a real branch on the
  instance's source id: a splat pays for its own source's effects only (live
  check, 8M LCC2 main plus one marker: the goose carrying 30 SDF suites cost
  +0.8 ms of GPU time against +10.4 ms on the main). Shared inputs are
  materialized before the branches; without that, three emitted them inside the
  first branch and every other source read them uninitialized. Per-source
  tables are packed into two uniform arrays sized to the live source count
  (WebGL2 binds as few as 12 uniform blocks per vertex stage), and
  `checkShaderBudget` reports the program's blocks and samplers against the
  device limits so a host can fall back before a program fails to link.
- Pooled draw frame cost: the order attributes use static usage (three
  re-uploads a `DynamicDrawUsage` attribute's whole array every frame, ~36 ms
  per frame on an 8M-splat pool), a camera-only re-sort of an unchanged scene
  sends no index list (the pooled worker keeps the last transferred one),
  per-sort source ids are one byte and transferred, and the worker answers
  with a float order ready for the `splatIndex` attribute.
  Measured on an 8M LCC2 main plus one marker under a scripted orbit, forced
  WebGL2: frames over 33 ms went from every frame to 1 in 600, fewer than the
  standalone WebGL2 draws of the same scene (7 in 550).
- `SplatPool`: `allowLatePackedSh` lets a pool created with no packed SH take
  the first tenant's SH request (`allocatePackedSh`), for a scene pool built
  before the main capture's bands are known.

### Changed

- The pooled draw lives entirely behind `@voluma/vlam/unified/pooled`, with
  its own inlined sort worker; a WebGPU host's core and unified bundles keep
  main's chunk layout (+558 B gzip on core for the hooks below). The bundle
  check gates the pooled entry on its own chunk beyond core (16 kB with the
  source stacks) and fails
  if pooled code reaches the core or `./unified` graphs.
- Core hooks the pooled draw needs, dormant otherwise: one `@internal`
  `SplatMesh.adoptPooledPublication` accessor over the existing worker
  publication; `SplatSourcePlacement.sourceId` (a caller-built source id) and
  `lodAlphaScale` (per-splat `.rad` alpha recovery) in the shared material
  graph. Per-source opacity is a modifier and the SH range a node, both built
  by the pooled module.
- The CPU sort worker's radix pass moved to `core/sort-worker-kernel.ts`,
  shared by the standalone and pooled workers; the standalone protocol is
  unchanged.

### Fixed

- A fully loaded `SplatMesh` constructed into a shared pool that other
  tenants had already uploaded never sent its constructor-time rows to the
  GPU (it assumed the pool's initial upload would carry them). Those rows now
  stay pending and upload through the staging path like any later append.

## [0.14.0] - 2026-10-08

### Fixed

- Streaming: on a discrete desktop GPU, staged-swap pools are sized at 1.75×
  the resident ceiling instead of 1.5×. A large view change keeps the outgoing
  LOD set resident while the incoming one stages, peaking near 1.5× the budget,
  so a 1.5× pool filled and compacted on every such swap (9–14 compactions on
  one staircase walk at an 8M budget; none at 1.75×). Other devices, and any
  GPU whose class was not probed, keep 1.5×; pass a `deviceProfile` with
  `gpuClass: 'discrete'` to opt in.
- Streaming: pool compaction no longer stalls for hundreds of milliseconds on
  WebGPU. Packing the pool marked every moved row for re-upload, so a nearly
  full pool (for example a tight budget while LOD groups swap) re-sent
  ~570 MB from CPU backing in one frame and then backed up the GPU queue.
  Rows whose latest data is already on the GPU now move with GPU-side copies
  in one submission; rows with pending CPU writes, the worker-publication
  path, and WebGL2 keep the re-upload.

## [0.13.6] - 2026-10-08

### Fixed

- Streaming: switching a split pane between large chunk-page `.rad` captures
  no longer leaves the new capture coarse. A governor-suspended capture (budget
  1, drawn in neither pane) kept its displayed cut and every page pinned,
  because its walk cannot publish a cut that small, and the other pane's
  capture held pages for its whole file; the shared pool filled and the next
  capture stalled at a few pages. A suspended capture now releases its cut and
  stops fetching until the governor restores its budget. In a shared pool a
  cut is bounded to its budget's pages, and an install that finds the pool full
  asks sibling tenants to shed pages outside their cuts
  (`SplatPoolTenant.shedPoolRows`, `SplatPool.reclaimRows`), then evicts its
  own, instead of throwing "SplatMesh capacity exceeded" and dropping the chunk.
- Streaming: a chunk-page `.rad` capture larger than its page budget no longer
  freezes its displayed cut. A walk selects from the pages resident when it
  starts, but chunks arriving during the walk were installed straight away and
  each evicted a page; under steady fetching every candidate lost a dozen of
  its pages before it returned, was rejected as `missing-page`, and the cut
  never changed while chunks were fetched, installed and evicted forever
  (`construction-timelap`: selection stuck, ~15 MB/s refetched). Chunks that
  would evict now wait until the walk's plan is applied. A cut is also bounded
  to the draw-budget pages (`maxFiles` = page limit / 1.25), so the displayed
  cut can no longer pin every page and leave no room for the next view, and a
  full page budget with nothing evictable stops fetching. Captures whose
  chunks all fit their pages are not bounded.
- Streaming: chunk-page `.rad` meshes keep refining while the camera moves.
  Every newly queued camera used to discard the last walk's wanted pages, so
  under a continuous orbit (auto-rotate) a large capture's fetch slots idled
  between walks that each took most of a second, and the frontier stalled far
  short of its draw budget. The last walk's bounded carryover now stays
  fetchable during smooth motion; only a hard relocation drops it. A hard
  relocation is now a jump beyond 2% of the capture's bounds diagonal (never
  less than one local unit) rather than any move over one unit, which treated
  every orbit frame of a centimetre-scale capture as a teleport and reclaimed
  its in-flight fetches.

## [0.13.5] - 2026-10-07

### Changed

- Demo: `?logo=full` / `?logo=stroke` now draws on the WebGL2 fallback as well.
  The mark was WebGPU-only because the fallback cannot sort it with a streamed
  scene; it now always draws the splat flame there, after the scene, with the
  fire stopping at the collision proxy's depth so pillars occlude it on both
  backends.
- Demo `?effects=fog` and the *Flashlight in the fog* example: the beam march
  compares against the shadow maps without the light's depth bias. That bias
  guards surfaces against acne, and in the air it left a slab of lit fog
  behind every occluder.

### Fixed

- Streaming: the per-plan `[vlam:rad-*]` console traces emitted while
  `onPerformanceEvent` is set are now gated by a per-tag heartbeat
  (`rad-trace-gate.ts`): lines that carry demand, moves, appends, evictions,
  cancellations or an unconverged frontier always print, while camera-only
  no-op plans print at most once per second per tag. A `.rad` mesh under a
  continuously moving camera re-plans every frame, so a host diagnostics mode
  used to emit several hundred trace lines per second per mesh; with DevTools
  or a CDP client attached that volume stalled the page within about a minute.

## [0.13.4] - 2026-10-07

### Changed

- Demo `?effects=fog` and the *Flashlight in the fog* example: the beam march
  now compares every step against the lights' shadow maps (the same maps the
  relight fill uses), so a column shadows the fog behind it as well as the
  wall. Before, only the surface lighting was occluded and the shaft carried
  on through the air behind the column. The lookup is bound to a placeholder
  depth texture until three has rendered the map, then swapped in place.

## [0.13.3] - 2026-10-06

### Fixed

- Demo: the logo stroke model (`vlam-balk.glb`) is served from the repo's
  `assets/` folder, which is the demo's static root, so `?logo=` loads it in
  the built site as well as the dev server.

## [0.13.2] - 2026-10-06

### Added

- Demo: while the flashlight is lit, the scroll wheel focuses its beam, from
  wide and dim to narrow and bright; ten notches sweep the range.

### Changed

- Demo: the `?logo=` stroke is a lit mesh loaded from `vlam-balk.glb` and
  merged into one world-baked geometry, with its own relighting attachment,
  instead of a synthetic splat source added to the unified mesh. The fog
  effect's relighting accepts several targets so the stroke and the scene
  share the flashlight and accent lights.

## [0.13.1] - 2026-10-06

### Changed

- `UnifiedSplatMesh`: a source's fractional opacity (marker crossfades,
  reveal fades) is applied live in the draw instead of being baked into the
  gathered work buffer. Every fade step used to fail the gather cache, re-run
  a full gather and force a sort outside the camera cadence, so a timeline
  crossfade doubled GPU work and advanced only on gathered frames. The gather
  now bakes only whether a live source draws at all, and the draw scales each
  slice by its current opacity from a small range table refreshed every
  frame, held or not. Up to eight sources fade live per frame; further ones
  keep the re-gathering behaviour.
- `git push` still runs the local Playwright checks. A failed preflight gate
  reprints the failed test names and error lines after the full log, so a Git
  UI that only keeps the tail still shows what to fix. The pinned Linux
  container remains `npm run test:browser:linux` and is not part of the hook.

## [0.13.0] - 2026-10-05

### Added

- Demo: `?effects=dof` now runs as a screen-space pass when the capture has
  a proxy mesh (LCC collision tiles, or a dropped GLB): the splats draw
  unchanged into a colour target, the proxy supplies the depth they never
  write, and a half-resolution gather blur with the core path's circle of
  confusion composites the result. The core path stays on underneath with a
  pixel-scale circle of confusion so far splats rasterize as small discs
  rather than flickering sub-pixel dots, and the scene target skips MSAA
  (invisible on Gaussian footprints, costly to blend). Its cost no longer
  grows with splat count (Tempel: 7 → 60 fps). Captures without a proxy keep the core per-splat
  `setDepthOfField` path. The picker gains an aperture slider beside focus,
  and the focus slider is logarithmic, so a large capture's range is as
  usable beside the camera as across the scene; both drive either path.
- Demo: `?logo=full` (or `?logo=stroke`) stands the VLAM! mark in the scene
  as synthetic splats built from the logo bitmap - the white stroke as an
  extruded, flame-lit cutout (flat faces, hard edges, ~22k splats) and the
  flame as an animated volumetric body with glow, rising embers and a light
  pool, placed in Tempel's courtyard (or at `?logoAt=x,y,z`, sized by
  `?logoHeight=`). Under `?effects=fog` the flame is an accent light.
  `?logoAnim=0` freezes it. On WebGPU the flame is a simulated volumetric fire
  (a GPU fluid solve in the flame's shape, after three's `webgpu_volume_fire`
  example); `?fire=splat` keeps the splat flame instead. The mark is WebGPU-only
  for now: the WebGL2 fallback cannot sort it with a streamed scene, so it
  stays hidden there. The stroke joins the fog and relight proxies as a mesh
  of its own shape, so the flashlight and accent lights land on it, and the
  fire stops at the collision proxy's depth so pillars occlude it.

### Changed

- Demo: HD no longer multisamples splat-only frames. A splat's quad edge is
  already transparent at 3σ, so renderer MSAA changed nothing in lossless
  captures (mean difference < 0.04/255 on Tempel, Kauz and goose) while
  costing ~4.7 ms of a 14 ms Tempel pass on an RTX 3090 at 1755×963 (6.6M
  resident; 5.6 → 5.1 ms on a 1.8M static scene, 3.0 → 1.8 ms on goose).
  The renderer now starts without MSAA in both modes and switches it on live,
  through the existing sample-count retarget, only while a hard-edged overlay
  is on screen: the separate-tool gizmo while that tool is armed, the
  `?query=1` markers, the `?mirror=1` plane, or an XR session (set before
  `setSession`, because three sizes the XR target from the renderer's sample
  count there). SD never multisamples; `?rendererAntialias=0/1` still pins
  the renderer for A/B. The HD/SD labels drop their MSAA wording.

## [0.12.3] - 2026-10-05

### Added

- Shadow-factor relighting fill honours `SpotLight.map` (projected like
  three's own spot lights), and contributions take a radial `beamProfile`
  texture plus a live `beamProfileStrength`, so textured beams such as
  reflector rings or gobos need no flashlight-specific API.
  `createRelightingBeamProfile(fn | samples)` bakes a profile texture.
- Docs example *Flashlight in the fog*: a ringed `beamProfile` flashlight on
  the streamed Tempel capture, with a fog modifier on the splats and a
  ray-marched beam in the air.
- Demo viewer: a *volumetric fog* effect. Low ground fog lit by a
  camera-carried ringed flashlight (`F` puts it down; fog, rings and focus
  sliders) and accent spot lights. On Tempel: a warm lamp slowly circling
  the courtyard behind both pillar rings, plus a purple and a blue spot
  crossing the courtyard.

## [0.12.2] - 2026-10-04

### Added

- `updateRelightingShadowFactorWeights(material, contributions)` retunes
  contribution `intensity` / `fill` on a shadow-factor material in place.
  Animated light intensity no longer needs a new material (and pipeline
  compile) per frame.

### Fixed

- `createRelightingShadowFactorMaterial` skips the shadow lookup for lights
  without `castShadow`. Each fill-only light used to bind a depth texture and
  sampler, so ~16 of them exceeded WebGPU's default per-stage texture limit
  and the pipeline failed to compile.

## [0.12.1] - 2026-10-04

### Added

- `createRelightingShadowFactorMaterial` renders real `PointLight` cube
  shadows through three's `pointShadow` node instead of the generic shadow
  node, which reads a `target` that point lights do not have. The exported
  constant `RELIGHTING_POINT_SHADOWS` (`true`) lets hosts feature-detect this
  and fall back to a wide-`SpotLight` approximation on older builds. A
  `PointLight` still needs a `target` stub, because three's shadow matrix
  update reads `light.target` on frames without a shadow pass.

## [0.12.0] - 2026-10-03

### Added

- `parseSpz` reads the SPZ header `antialiased` flag bit (`flags & 0x01`) and
  reports it as `SplatData.antialias: true`, so a Mip-Splatting `.spz` gets the
  same automatic 2D dilation and opacity compensation a flagged `.sog` already
  did. Unflagged files leave the field unset and render exactly as before.
- `SplatMesh.renderView(camera, renderer, target, { reuseShColor: true })`
  draws the secondary view with the primary view's cached SH color instead of
  re-evaluating SH for that camera, and leaves the cache valid for the next
  `update()`. Without it, every secondary view (a per-frame mirror) discards
  the cache and forces a pool-wide refresh. It only applies while the SH compute
  cache is active and current; otherwise the view re-evaluates SH as before.
  `UnifiedSplatMesh.renderView` accepts the option for signature parity and
  ignores it. The demo exposes it as `?mirror=1&mirrorShReuse=1`.

### Changed

- The SH compute cache now accepts an owned dynamic pool (`StreamedSplatMesh`,
  dynamic-capacity `SplatMesh`) when `shEvaluation: 'compute'` is explicit.
  A standalone streamed mesh with SH otherwise evaluates SH per vertex every
  frame; on a 7.7M-splat classic `.lcc` (NVIDIA Ampere) the explicit cache cut
  draw GPU time from ~43 ms to ~8 ms. `shEvaluation: 'auto'` keeps dynamic
  pools on vertex SH until the automatic cohorts are benchmarked on streaming.
  The SH fallback reason `dynamic-or-shared-pool` is split into `shared-pool`
  and `auto-dynamic-pool`; hosts reading that reason should match both. The
  automatic projection reason `auto-dynamic-or-shared-pool` is unchanged.

### Fixed

- `SplatMesh` on a shared `SplatPool` rejects an append that would exceed the
  mesh's own `{ capacity }` before any state changes. The per-mesh draw list
  is sized by that capacity, not by the pool, so a shared-pool mesh can run
  out of draw slots while the pool still has rows; the append used to throw
  `RangeError: offset is out of bounds` after the range record, the row
  writes and the channel fills were already committed, leaving an orphan
  active record and rows the next `update()` uploaded. The error keeps the
  documented "capacity exceeded" wording and names the mesh capacity, the
  requested and active counts, and on a shared pool points out that the
  limit is the mesh's own.
- `UnifiedSplatMesh` with compute projection no longer draws the previous
  camera pose while a GPU sort still holds the submission gate: a camera-only
  move re-projects and re-sorts the already-gathered work buffer at once and
  the gate follows that replacement, while content changes keep coalescing
  until the buffer is free.
- A camera move under a held sort gate with compute projection (standalone
  `SplatMesh` and `UnifiedSplatMesh`) now re-projects on the adaptive sort
  cadence instead of every held frame. The hold was the compute path's only
  throttle once the GPU fence outlasts a frame: re-projecting every held
  frame took an 8,724,225-splat SH3 overview orbit on an RTX 3090 from about
  73% to 100% of frames dispatching and doubled its frame p95 from 16.8 to
  33.4 ms. With the cadence gate the overview returns to vsync; scenes whose
  cadence resolves to 0 ms (under 2M splats, or `sortIntervalMs: 0`) still
  re-project every held frame. A skipped held frame draws one pose behind
  until the gate releases or the cadence is due.
- The native hardware probe renders a settle frame before reading unified
  vertex-path pixels: that path holds its first draw until the submitted GPU
  order completes, which the single-frame read had been reporting as an
  invisible splat.
- The benchmark dev server archives results again: its archive endpoint
  still required result schema version 1 after the comparison pages moved to
  version 2, so every `/vlam-benchmark.html` run since then ended with
  "Could not archive results: HTTP 400".
- `UnifiedSplatMesh` with compute projection no longer re-dispatches the
  projector and counting sort on every free frame of an idle scene. The
  dispatch is skipped while the view, projection, viewport, admitted count,
  depth-of-field uniforms and gathered work buffer all match the previous
  dispatch; camera motion, a resize, `setDepthOfField`, any content change,
  a secondary `renderView` and a pending force still dispatch.

## [0.11.5] - 2026-10-02

### Fixed

- RAD float columns are length-checked with the real width of their encoding:
  `f32_lebytes` counts 4 bytes per value and `f16_lebytes` / `ln_f16` 2, so a
  truncated `center` column throws instead of silently decoding past its end
  as zeros.

- Non-finite SH coefficients (NaN / ±Infinity in PLY `f_rest_*`, KSPLAT float
  SH, or a RAD codebook) no longer poison the scene-wide packed SH range; they
  are skipped when measuring the extent and encode as the neutral mid code.

- `SplatMesh.setMaxStdDev` and `setPerformanceProfile` now publish their
  material rebuild (`needsUpdate`, `graphRevision`, picker invalidation), so
  the new cutoff and contribution culls reach the GPU after the first draw
  instead of leaving the previously compiled pipeline in use.

- `SplatMesh.dispose()` no longer throws when an empty range (such as an
  empty `partitionSplatData` half) was appended after a removed range in a
  shared `SplatPool`; the zero-row record is skipped, so the pool is left
  without a ghost tenant and its textures are released.

## [0.11.4] - 2026-10-01

### Fixed

- `SplatMesh` restores the primary camera's order over a secondary view's sort
  while the GPU submission gate is held, so a held draw no longer keeps the
  foreign order under the primary view.

## [0.11.3] - 2026-09-30

### Added

- Custom streamed dataset loading via `StreamedSplatMesh.loadSource`, with
  explicit format and borrowed/owned source lifetime control.
- Per-load `onStatus` stages alongside byte progress, including local read
  completion and worker message routing.
- Exact affine `SdfShape.transform` support and matching selection previews,
  including shear and reflection, with atomic shape validation.

### Changed

- **Breaking:** `buildRadScene` now accepts `RadSceneOptions` instead of
  positional request/SH/budget/strategy controls; defaults are unchanged.
  See the migration guide for the argument mapping.
- Dataset size probes accept an optional abort signal. Streamed loaders forward
  cancellation and authentication to classic LCC sidecars and RAD bootstrap.

### Fixed

- Drain pending standalone GPU sorts when unified rendering takes over, so
  streamed LOD refinement cannot stall waiting for a hidden source to draw.

- Asynchronous pick compilation no longer installs cropped display uniforms;
  rendering state is restored on success, failure, and disposal. Multi-row
  picks also account for WebGPU readback row padding.
- Unified picking follows whole-source capacity admission, source opacity, and
  registration identity across asynchronous readback.
- Paint gestures retain their own samples and mesh identity; stale callbacks
  cannot take over a newer gesture using the same pointer ID.
- Invalid persistent strokes are rejected before history mutation, including
  when no chunks are resident.
- Abort/dispose settles loads while the lazy worker import is pending. Rejected
  HTTP responses cancel unread bodies, and SOG decoding releases partially
  acquired decoder, image, and GPU resources.
- Replaced obsolete WebGL2 troubleshooting guidance with the atomic snapshot
  publication contract.

## [0.11.2] - 2026-09-30

### Added

- `UnifiedSplatMesh` `shColorRefresh` source option. When combined with
  `cacheModifiers`, a camera-position change refreshes only SH color and
  reuses cached SDF visibility and covariance. Defaults to `false` so cached
  color-writing modifiers still full-gather.

- Cached SH gathers refresh only color when the camera moves: clip SDF,
  covariance, and visibility stay in the work buffer until geometry, the
  active list, or host-invalidated modifier uniforms change.

### Changed

- Snapshot streamed LOD cameras with copy instead of cloning the scene graph
  every frame.

- `UnifiedSplatMesh` keeps `instanceCount` at the last GPU-sorted count (0
  until the first sort completes) while a WebGPU sort is in flight. Identity
  `order` is no longer drawn on the submitting frame.

### Fixed

- Start watching the first unified GPU sort even while `instanceCount` is 0, so
  hosts that skip a zero-instance draw still publish the ordered cut. An empty
  work buffer no longer acknowledges a previous sort, which had armed the
  in-flight hold and skipped gathering a source that appeared on the next frame.

## [0.11.1] - 2026-09-29

### Added

- `UnifiedSplatMesh.setSourceCacheModifiers()` so hosts can opt a live source
  into gather reuse for camera-independent modifiers without removing it.
  Cached gathers also follow streamed `activeListVersion` so slot reuse cannot
  keep a stale modifier result.

### Changed

- Automatic WebGPU sort cadence temporarily backs off during slow frames.
  Content invalidations, foreign-view restoration, and the final settled camera
  pose still sort immediately so changed geometry never uses a stale order.
  Hitch cooldown now starts at 48 ms so a ~50 ms vsync triple still backs off;
  the previous 50 ms gate missed 49.9 ms stalls.

## [0.11.0] - 2026-09-28

### Added

- Migration guide for 0.x API renames, package subpaths, renderer setup, strategies, relighting, orientation, and device defaults.

### Changed

- Moved packed-center/color storage and shader readers into benchmark-only
  modules. Published renderer paths use ordinary float center textures without
  packed-center experiment switches.

- Standalone RAD fragment culling is opt-in through `material.alphaTest`
  (default `0`). The viewer enables the cutoff only during WebXR presentation
  and restores the previous threshold on exit, preserving non-XR blending.

- Document the supported high-level WebGPU UnifiedSplatMesh contract while keeping the raw UnifiedSourceView and optional render paths experimental.

- Gate tagged npm publication on preflight, the CI-equivalent secret scan, and packed-package import checks.

### Fixed

- Clean up the React example across load failures, cancellation, unmounts, and source changes.

- Make the existing VR example use the application camera, handle session errors and teardown, and add floor teleport and snap turns.

- Correct peer-version, loading, default-profile, XR, and API reference documentation.

## [0.10.4] - 2026-09-27

### Fixed

- Stop streamed chunk requests and late retries after disposal or terminal worker
  failure; preserve shared-pool mappings and pending cuts through compaction.

- Deliver cache budget redistributions together, decreases first, and preserve
  indexed RAD residency when cancelling a relocated replacement during shrink.

- Keep viewer-created local RAD URLs alive until mesh disposal, and release
  scene candidates that fail before adoption.

- Confine SOG directory fetches to their resolved directory and accept decoded
  CORS body lengths when compression headers are hidden.

- Decode whole-file RAD leaf opacity directly. Remove `lodAlpha: true` workarounds
  for whole-file loads; streamed LOD alpha encoding remains unchanged.

- Follow source and parent placement in merged CPU spatial queries; use the true
  inverse for scaled world warp and the documented default relighting blend.

- `vitest` and `@vitest/coverage-v8` now require `^4.1.11`
  (CVE-2026-84373 / GHSA-82fw-gwwq-j7x9). `@vitest/mocker` 4.1.10
  accepted redirect-mock targets without checking Vite's file-serving
  allowlist. Dev-tooling only; the published package is unchanged.

- Transitive `sharp` is pinned at `0.35.4` (CVE-2026-84383 /
  GHSA-2jg2-4ch7-h545). `miniflare` (via `wrangler`) otherwise resolves
  `0.35.2`, whose bundled libheif can be reached when decoding untrusted
  AVIF. Dev-tooling only; the published package is unchanged.

### Verified

- iPhone 15 non-Pro, Safari on iOS 26.6.2, WebGPU (`mobile integrated`).
  Goose stays at 17 ms for stationary and orbit passes, including one WebGL2
  smoke pass. Portrait Tempel orbit is 17 / 17 / 24 ms at 752,694 splats;
  hotel orbit is 17 / 51 / 86 ms at 262,240 splats. Landscape Tempel showed
  no gaps, discs, or LOD popping. A ten-minute Tempel soak kept a 17 ms
  median (p99 178 ms) without a crash. No mobile-default change. See
  `docs/capabilities.md`.

## [0.10.3] - 2026-09-21

### Fixed

- Classic streamed LOD no longer commits a new cut while a GPU sort still
  owns the order buffer. Dispatching a replacement let the older scatter
  finish over new nearby splats (the unsorted white-blob flash while walking
  Tempel/LCC2, worse with relighting on the same queue). Content changes
  re-sort when the pass completes; camera-only motion keeps sort cadence.
  Generic `SplatMesh` and `StaticLodSplatMesh` keep the previous instance
  count and GPU `sourceIndex` until that matching sort can run, so a compact
  or active-list swap cannot draw through the previous permutation.

- The hidden startup hold and first cover still publish during that GPU wait
  so `isStreaming` can go false. Later blocked swaps retry without looking
  like the scene is still loading.

## [0.10.2] - 2026-09-20

### Fixed

- String `'radix'` / `'exact'` `sortStrategy` values are rejected instead of
  silently selecting counting sort. Hosts must pass `radixSort()` /
  `exactSort()` from `@voluma/vlam/sorting/radix`.

## [0.10.1] - 2026-09-20

### Changed

- `StreamedSplatMeshOptions.radStrategy` now accepts `'auto'` (the default,
  preserving moderate-RAD prefix and large-RAD page-table selection) or
  `'page-table'` to force the indexed page table for fitting RAD captures.
  Shared-pool page-table sources publish exact backing-pool indices only after
  the matching unified gather, sort, and render, retaining the previous cut
  through incomplete, stale, superseded, or capacity-blocked replacements.

## [0.10.0] - 2026-09-18

### Added

- Spark 2.1 WASM now decodes the same synthetic RAD fixture and JG chunk 0 as
  VLAM. Child links match; hierarchy sizes match within packed f16/scale
  quantization. Page-table plans carry `skipSamples` for the nodes that were
  not subdivided. `?log=1` exposes that list on `vlamFetch.meshes[].stall`.

### Changed

- Experimental radix sorting and compute projection now live behind the
  `@voluma/vlam/sorting/radix` and `@voluma/vlam/projection/compute` strategy
  factories; the root viewer and base unified entry remain lightweight with
  counting sort and vertex projection by default.

- Non-fill-constrained desktops now default to the full-detail `quality`
  profile. The previous `balanced` default could replace a complete coarse
  streamed cut with fine splats that its 2 px / contribution culls then
  rejected, leaving visible dark gaps in zoomed-out views. `balanced` remains
  available as an explicit performance opt-in.

- Page-table RAD now separates worker demand from render delivery: one
  authoritative Spark 2.1 one-pass selection posts ordered chunk demand before
  gather, discovers deeper dependencies while a previous candidate is still
  staging, and publishes only complete indexed replacements after the matching
  sort is actually visible. Single-scene loading defaults to `progressive`
  first reveal (the first complete cover, including early coarse coverage).
  Incoming crossover captures opt into `allocation-fraction` at 50% of the
  granted draw allocation. The unreleased camera-local 50% nearby-detail gate
  is gone. Decode stays on one shared worker until measurements justify more.
  Desktop huge-RAD draw allowance is 7.5M (device limits and explicit caps
  still apply); report that budget increase separately from pipeline timing.
  Unsupported `radInitialRevealPolicy` strings throw instead of silently
  enabling an allocation hold. Indexed page-table construction reserves 2×
  the accepted draw grant; other formats keep the 1.5× staged-swap pool.
  Worker plans name why they were posted (`traversed` / `draining` /
  `awaiting-publication` / `capacity-blocked` / `unchanged-selection`) and
  standalone publication acks only after a matching sort is actually visible.

## [0.9.0] - 2026-09-15

### Added

- The internal frame benchmarks now report `medianFrameMs`, independent
  `observedCallbackCadenceMs` and `displayRefreshMs`, the display-rate source,
  and refresh-normalized missed opportunities. Only valid `?refreshHz=` /
  `screen.refreshRate` values produce a display rate; callback cadence remains
  diagnostic. The literal `intervalsOver33_33ms` value remains a `>33.33 ms`
  threshold count, not a missed-vsync total; this does not change the public API.

- Adaptive DPR recovery now seeds the first post-warm-up EMA from the target,
  accepts normal 60 Hz 16.7–16.8 ms frames as healthy, advances dwell/probation/
  cooldown only on active frames, and tolerates neutral jitter by decaying health.
  It requires 250 ms of continuous active pressure before reducing resolution,
  two seconds of healthy active time for upward suggestions, and backs off
  failed probes. Scene and performance-mode changes reset its state.

### Fixed

- Incompatible packed-SH requests now stay inside an explicitly supplied shared
  pool. VLAM disables higher-order SH for the mismatched mesh instead of
  allocating a private pool outside the host's memory envelope, and streamed
  RAD forwarding omits the disabled SH data.

## [0.8.3] - 2026-09-14

### Added

- A benchmark-only `rad-focus` request scheduler candidate for over-cache
  page-table RAD: incremental worker demand scans and camera-generation-aware
  cancellation prioritize nearby central chunks while leaving staged display
  updates intact. The production default remains unchanged pending route and
  visual performance validation; chunks may mix visible/off-screen locations.

- `VLAM_DEV_HTTP=1` lets a fresh Chromium profile use the local dev viewer on
  localhost without installing the developer's mkcert CA.

- Opt-in streamed performance events now report the number of pool texture
  copies and live destination bytes on every update frame, including frames
  without a LOD reschedule, to separate fragmented copy submission pressure
  from upload volume during large RAD investigation.

### Fixed

- Frame benchmarks now classify only streamed mutations and actual uploads as
  swap frames; idle per-frame performance events no longer inflate swap counts
  or erase the non-swap frame average.

- Large page-table RAD captures whose decoded scene exceeds the cache allowance
  no longer prefetch off-view chunks indefinitely. After the first complete
  display, coarse-base fetches yield to frontier dependencies; the background
  whole-scene sweep is disabled while it cannot fit. On the supplied 106M-splat
  scene at a 5M draw target and 2 GiB cache, this removed the stationary
  eviction/refetch loop and reached the full draw target in a native Chromium run.

- Frontier plans holding a published cut now retire obsolete unpublished tail
  residents after newcomers are seated, preventing an empty drain loop that
  could freeze refinement while the worker kept replanning.

## [0.8.1] - 2026-09-14

### Added

- `ShComputeCache` stays active under `projectionStrategy: 'compute'`. The
  projector skips SH when the cache will supply color, and the vertex stage
  samples the 4 B/splat RGBA8 texture. On an 8.72M-splat SH3 SOG (RTX 3090)
  adaptive compute+cache cuts overview paired GPU 18.62 → 11.10 ms
  and restores vsync (frame p95 16.80); interior is 5.23 ms against PlayCanvas
  5.98 ms cull-free. `sortIntervalMs=0` still refreshes SH every frame. See
  `docs/render-benchmark.md`.

- `projectionStrategy: 'auto'` is now the library and demo default. It makes a
  one-time, diagnostics-visible compute choice only for the measured large,
  static SH NVIDIA Ampere cohort within a 1 GiB peak additional-allocation budget;
  unknown and unsupported paths retain vertex projection. The default desktop
  `balanced` profile applies PlayCanvas-style 2 px / 3 contribution culls
  without suppressing SH; `quality` and explicit `vertex` remain full-detail
  escapes.

- Experimental compute projection now evaluates SH once per surviving splat,
  packs the resolved RGBA8 color into the projection cache, and shrinks
  counting-sort histogram work to the GPU-visible count. Opt-in
  `minPixelSize` / `minContribution` culls match PlayCanvas independently of
  `performanceProfile: 'smooth'`. The comparison harness registers an
  8.72M-splat SH3 SOG and a PlayCanvas 2.22.1 adapter
  that runs on WebGPU with GPU-sort and reports `GpuProfiler` pass timings.
  An indoor RTX 3090 A/B cut paired GPU 39% in the hall and missed vsync on
  an all-visible overview before cache/cull policy. An `sh=0` split
  attributes the overview regression entirely to per-frame SH in the
  projector; see `docs/render-benchmark.md`.

- WebGPU comparison archives now retain each resolved render and compute
  submission alongside their per-frame totals, so future tail work can be
  attributed without adding asynchronous readback to the measured loop.

### Changed

- Newly allocated private dynamic pools skip the initial full-texture CPU
  upload of empty destination images. Textures still allocate at the same
  dimensions and types; post-construction rows keep the staged upload path.
  Static meshes and caller-supplied shared pools are unchanged. The isolated
  native pool test improved first-usable output from 109.2 to 83.3 ms with zero
  initial destination uploads. Historical Apple M3 scene timings included slow
  memory checkpoints and do not isolate a load-time improvement. The benchmark server retains
  `VLAM_EXPERIMENT=baseline` for the previous upload behavior.

### Fixed

- Startup benchmark pixel probes disable slow browser-wide memory checkpoints,
  including an explicit `uaMemory=1`, and record effective settings. Historical
  full-scene empty-pool timing claims are qualified because those checkpoints
  paused loading/rendering. The verified empty-pool default remains enabled.

- Experimental remote PLY input accounting now counts unique backing buffers,
  including exact second-pass reads and compressed-input concatenation. Reports
  identify accounting version 2; legacy peaks are not directly comparable.
  Its browser probe also respects WebGPU readback row padding in preview captures.

- Automatic projection policy memory now includes the projected counting
  sorter's histogram/bucket scratch and its first-upload CPU mirrors. Unified
  rendering applies the same resolved contribution culls as its sources in
  both vertex and compute projection paths, and reports `vertex / xr` while
  an explicit compute path is suspended for XR.

- Camera/view SH-cache refreshes under compute projection now dispatch only
  the projector's GPU-visible survivor list; initial and content refreshes
  still initialize the complete pool. The RTX 3090 large-SH3 overview-orbit
  p95 fell from 14.07 to 7.80 ms paired GPU in five alternating reference runs.

- Compute projection now reuses the indirect visible list for an unchanged
  model/view, projection, viewport, resident content, and depth-of-field
  state, rather than re-projecting and falling back to a vertex sort. The
  native hardware probe covers consecutive stationary updates.

- PlayCanvas comparison timing now attributes `GpuProfiler` results by the
  submitted `device.renderVersion`, preserving equal-duration GPU frames. The
  harness drains pending timestamp reports after sampling and archives explicit
  submitted/resolved/rejected/pending coverage instead of inferring a new frame
  from a changed timing value.

- `mode=settle` in the comparison harness now completes its five-second orbit
  during warm-up (extending shorter warm-ups as needed), rather than starting
  that movement at the first timed frame.

## [0.8.0] - 2026-09-13

### Fixed

- Classic LCC startup now stages the whole coarse scene for broad views when
  it fits comfortably in the budget, so the first revealed frame does not omit
  cells beyond the camera-directed set. Small coarse levels share one fetch per
  physical cell instead of hundreds of tiny sub-chunk requests. The progress
  pill identifies the staged set as the initial view. A shared coarse run now
  switches with all overlapping finer slices in one visible transaction, so
  refinement cannot briefly remove its coverage.

- WebGL2 and explicit WebGPU worker sorting now publish an immutable scene
  snapshot atomically: changed pool rows (including packed SH and channels),
  depth order, and instance count remain on the last complete scene until the
  matching worker reply is prepared for rendering. Request identities replace
  slot-range checks, so RAD replacements that reuse the same slots no longer
  flash stale order or new data; failed and replaced sorters restore pending
  upload coverage for retry. Channel edits trigger a worker publication even
  with a stationary camera, merged sources keep source IDs synchronized with
  their center snapshots, and unified sources continue uploading when they
  delegate sorting.

## [0.7.4] - 2026-09-10

### Fixed

- LCC2 and streamed SOG publish independent region swaps instead of entering
  RAD's global quality gate, allowing distant coverage and lower-detail cuts
  after navigation or budget changes. Missing LCC2 regions request pinned
  coarse coverage before refinement; shared ancestors replace descendants
  atomically with capacity checks and rebuilt swap groups. Physical iPhone
  Safari validation remains pending.

## [0.7.3] - 2026-09-10

### Changed

- Closed the retained-scene-memory validation on an RTX 3090 with repeated
  fresh-tab Goose, 8.72M SH3 SOG, 12.85M Tempel LCC2, 3.19M-leaf Hotel RAD,
  and generated 1M SH3 PLY runs across WebGPU and forced WebGL2. Render-only
  WebGPU released exactly the deterministic CPU backing with unchanged GPU
  allocation and successful post-release picking; no total-browser-memory
  improvement is claimed.

### Fixed

- Radix sorting initializes each workgroup's mask address before testing active
  lanes, preventing empty groups from clearing group zero's masks during sparse
  loading. This fixes duplicate splat indices and the Temple LCC2 demo's loading
  spots/streaks in both `radix` and `exact` modes; streaming GPU regressions cover
  first sorts, growing counts, and removals. The probe copies `splatIndex` after
  the draw that consumes it; Chromium Linux SwiftShader still drops Dawn on that
  GPUBuffer readback, so the case stays an expected failure there.

- GPU counting sort keeps the pool's allocated depth resolution during loading,
  preventing coarse LCC2 coverage from turning spotty or glittering before finer
  tiles arrive. No additional histogram memory is allocated; sparse streaming
  frames perform the full allocated scan instead of reducing its precision.

- The isolated scene-memory harness now serves its loader module workers with
  the required embedder policy, frames oriented captures from world-space
  bounds, accepts reproducible fixed cameras, and waits for a substantial,
  stable streamed cut instead of accepting a transient idle gap.

## [0.7.2] - 2026-09-10

### Changed

- Validated RAD page-table upload pacing in repeated headed RTX 3090 hotel-core
  orbits. With `swapCap=16000`, the two normal-cadence samples reduced worst
  attributed upload from the 120.6 ms baseline to 8.1 and 9.6 ms, retained exact
  index coverage, reached the 1M frontier, and reported no holes, late chunks,
  or cache evictions.

### Fixed

- RAD page-table plans now default to 16,000 pool writes, count relocation and
  freed-tail work against that ceiling, and pace sparse relocations over bounded
  slot windows. Queued atomic cuts continue across camera motion before the
  latest coalesced view is solved, preserving the last complete visible cut
  without starving a cinematic orbit. The existing `maxSplatsPerSwap` option
  controls this ceiling explicitly; classic streaming retains its 32,000
  default.

## [0.7.1] - 2026-09-10

### Added

- Added experimental `projectionStrategy: 'compute'` for standalone and
  unified mono WebGPU rendering. It projects once, footprint-culls into a dense
  GPU list, sorts cached keys through GPU-written indirect dispatch, and draws
  with GPU-written indexed arguments. Vertex projection remains the default
  and is the deliberate WebGL2, WebXR, modifier/source-placement and unsupported
  foveation fallback. Benchmarks now record projection resolution, visible
  ratio, explicit cache memory, dispatches, and paired render+compute GPU time.
  The first five-pair Windows/NVIDIA gate rejected default promotion: paired
  GPU median regressed 40.8% at 27.4% visibility and 5.8% at 100% visibility,
  with no frame-p95 improvement. The opt-in remains available for continued
  profiling while the existing vertex path stays the default.

- Headed Chrome 152 validation on Windows covers transformed depth boundaries,
  anisotropic footprint grazing, gap-free continuous strokes, and both the
  bundled 149,120-splat goose and a 3.19 M-splat RAD capture on WebGPU and
  forced WebGL2.

### Changed

- Contributor pushes now run the complete reproducible CI preflight locally;
  renderer-sensitive changes also run Chromium WebGPU in a pinned Linux
  Playwright container before they leave the workstation.

- Upgraded the runtime peer to three.js r186 (`three >=0.186.0`). The temporary
  `@types/three@0.185.4` pin is isolated behind one declaration shim until the
  r186 declarations publish; `SplatMesh` and `UnifiedSplatMesh` now forward
  disposal to `Object3D.dispose()` as required by the r186 migration.

- Validated streamed palette SH with the 12.85M-splat SH3 Tempel `.lcc2`
  capture in headed Chrome/Windows on WebGPU and forced WebGL2. Explicit SH0,
  explicit SH3, and automatic tile detection resolved correctly; SH remained
  coherent through camera motion and octree LOD replacement without holes,
  neutral tiles, seams, or device errors.

- Validated camera-weighted shared budgets with three independently streamed
  Hotel RAD meshes in Chrome/macOS WebGPU: the approached mesh sharpened from
  500,000 to 602,587 active splats while allocations remained within the 1.5M
  total and all page-table frontiers converged without uncovered swaps.

- The demo hides paint and select-and-cut for streamed/LOD scenes, where edits
  cannot be applied consistently across changing residency. Annotate and
  measure remain available.

### Fixed

- Compute-projection picking reads the full active list, so alternate-camera
  picks can hit splats culled from the main view without changing its draw.

- `createWebGPURenderer` keeps the GPUAdapter on the renderer (an ordinary
  JS object) for the owned device's lifetime and swallows Dawn's
  "Instance dropped in popErrorScope" teardown on that device, so three.js
  pipeline validation cannot become an unhandled rejection after Chromium
  collects a WebIDL wrapper or Linux SwiftShader drops the instance. The
  surface-aware paint probe compiles through three's awaited path and
  publishes results only after the canvas present.

- RAD page-table startup no longer stalls on an empty first frame when an
  unpublished resident frontier becomes stale while chunks stream in. With no
  visible cut to protect, the pager now drains those stale slots under its
  per-plan cap and continues toward the first publish.

## [0.7.0] - 2026-09-09

### Added

- Surface-aware painting now captures a continuous pointer stroke, resolves its
  samples with one bounded `SplatMesh.pickMany` depth pass, splits paths at
  misses and depth jumps, and exposes independent `surface`/`through` and
  `center`/`footprint` controls. The public selection kernel tests tapered
  world-space capsules and full ±3σ covariance footprints under transformed
  meshes. Classic streamed meshes retain geometric strokes and replay them as
  LOD runs are replaced or reloaded.

- RAD page-table painting carries stable global splat IDs in worker plans,
  selects over existing pool mirrors, and replays persistent strokes as slab
  slots change owner without retaining a second geometry copy.

- A headed browser regression renders surface-aware paint on WebGPU and forced
  WebGL2, checks all four depth × footprint selection outcomes, and asserts the
  painted channel changes output pixels.

### Changed

- The demo keeps persistent paint available for classic streamed/LOD scenes and
  RAD page-table scenes, and hides only select-and-cut for streamed meshes.

### Fixed

- Render-only WebGPU meshes initialize texture uploads and the lazy picking
  pipeline, then wait for submitted GPU work before releasing CPU mirrors,
  preventing mirror retirement from racing GPU uploads or the first pick.

- The render-only readback integration case remains enabled on native test
  platforms but is marked as an expected failure on Chromium Linux SwiftShader,
  whose Dawn instance is lost despite completed queue work. Unit coverage still
  verifies the complete mirror-release lifecycle on every platform.

- VLAM WebGPU benchmark screenshots now use an offscreen render target and
  asynchronous GPU readback. Safari no longer archives the previous presented
  canvas pose for fixed front/orbit validation images.

### Performance

- Static, self-owned WebGPU meshes can opt into
  `storageMode: 'render-only'` to release pool texture images and CPU index
  mirrors after their first successful draw. The default editable path is
  unchanged; unsupported query/edit/dynamic/shared/WebGL2 operations fail
  explicitly. Released meshes remain bound to their first WebGPU renderer and
  must be reconstructed after renderer replacement or device loss. On the
  bundled 149,120-splat scene this releases the padded
  pool's accounted 10,166,272-byte CPU backing with GPU allocation unchanged.

- Uncompressed SH-bearing PLY now measures its scene-wide SH extent and packs
  directly from fixed-stride records instead of retaining a full float
  coefficient intermediate. SH3 loading removes a 180-byte-per-splat transient;
  local files make a second bounded-window read to preserve bit-identical
  quantization. A development-only memory benchmark records load checkpoints,
  decoded arrays, streamed caches, and separate CPU/GPU allocation estimates.

## [0.6.4] - 2026-09-08

### Changed

- The default mobile budget for streamed `.rad`, `.lcc`, and `.lcc2` scenes is
  now 750k splats, up from 600k. Explicit budgets and the 600k immersive-XR cap
  are unchanged.

## [0.6.2] - 2026-09-08

### Added

- Extended the local Spark/VLAM benchmark with explicit supplied, proposed,
  controlled, and historical-reference configurations; 720p/1440p five-run
  primary suites; benchmark-only extent, sorting, SH, MSAA, and timestamp
  controls; distinct live-harness and packaged-build hashes; and immutable
  supplied-app workspace setup whose package identities include shipped
  JavaScript. The cache/harness also run the hotel-core `.rad`
  (`HOTEL.clean.comp-lod.rad`) via `?scene=hotel`, with HTTP Range on the
  local asset server so both engines can stream the capture. The default
  sequential suite is a 12-run compact matrix (Tempel 720p+QHD and hotel 720p,
  proposed, 15 s); `suiteDensity=full` restores the previous 32-run protocol.

### Fixed

- Streamed sort bounds now include decoded environment splats beyond the LOD
  root bounds. Distant sky splats no longer collapse into one quantized sort
  bucket, fixing blotchy skies in captures such as Tempel with the normal GPU
  counting sorter.

- Apple Silicon standalone SH now generates frustum-cropped final RGBA8 color
  in compute and replaces the source-color/SH bindings in the display shader.
  On the 8.72M SH3 M3 Air comparison this removed the large-cache blank-frame
  failure and reduced a focused orbit mean from 118.82 ms to 53.51 ms without
  changing splat count, SH bands, extent or sorting. Unsupported, modified and
  above-64-MiB meshes retain vertex SH. The comparison harness also flags blank
  fixed-pose screenshots, stops sequential suites, and records uncaptured
  WebGPU errors plus device-loss state.

### Performance

- Added opt-in `SplatMeshOptions.shEvaluation: 'compute'` for a final-RGBA8 SH
  cache on fully loaded standalone WebGPU meshes, plus demo/benchmark controls
  and internal diagnostics. Moving-camera colors refresh for the draw frustum
  with each accepted GPU sort and are reused between sorts, then refresh after
  settling. View-only motion also refreshes on a bounded cadence when radial
  sorting has no reason to submit, preventing newly visible splats from
  retaining colors generated at an earlier camera position. Five-repeat M3 Air
  comparisons against Spark met the performance
  target at both 720p (0.975× stationary, 0.978× orbit mean-frame ratios) and
  1440p (0.917× stationary, 0.940× orbit). Controlled mean-frame comparisons
  also passed all four cases. A focused five-pair controlled 720p stationary
  rerun resolved the remaining cadence result at a 1.000× p95 ratio and 0.983×
  mean ratio. On the same M3 Air, medium/large SH3 PLY camera, modifier and
  WebGL fallback checks, Safari validation, a ten-minute 8.72M-splat thermal
  A/B, and an untouched supplied-app smoke completed the automatic-path
  acceptance matrix. The dense orbit cache sustained 15.68 FPS versus 6.95 FPS
  for explicit vertex SH without first-to-final-minute slowdown.
  `auto` selects it on identified Apple Silicon Macs and retains vertex SH on
  unidentified, mobile and other devices. This is an M3 Air validation result,
  not a claim for every Apple GPU generation. See
  [the measurements and limitations](docs/render-benchmark.md).

## [0.6.1] - 2026-09-05

### Fixed

- Cross-origin streamed scenes no longer fail when an existing object-storage
  CORS policy returns a correct `206` response without exposing `Content-Range`.
  Visible range headers remain strictly validated, while hidden headers fall
  back to the existing exact response-body length check.

## [0.6.0] - 2026-09-05

### Added

- Development-only Playwright backend checks (`npm run test:browser`) now run
  separate forced-WebGL2 and WebGPU projects; WebGPU setup cannot silently
  pass through a fallback. The CI browser job uses the package-pinned Chromium
  runtime with SwiftShader arguments. A WebGPU cache-motion probe verifies that
  view-cropped SH refreshes during fixed-position rotation without a radial
  sort and still produces valid pixels.

- **Breaking (pre-1.0):** proxy relighting moved out of core and `/effects` to
  `@voluma/vlam/relighting`. Use `attachRelighting(target, settings)` and its
  controller instead of mesh `setRelighting` methods; no compatibility
  re-exports are provided. The base viewer no longer loads this optional code.
  The generic `displayColorModifier` hook is available on standalone and
  unified meshes.

- `/static-lod` remains available but is now explicitly experimental and
  excluded from the v1.0 compatibility guarantee. It decodes full captures and
  needs temporary hierarchy/array-copy memory; standard large-scene guidance
  recommends prebuilt streamed captures.

### Changed

- Loading now detects streamed formats from URL pathnames, preserves signed
  queries on requests, validates exposed partial-response `Content-Range`
  headers, and treats compressed `Content-Length` as an allocation hint rather
  than decoded byte truth. Loading worker construction, message deserialization
  and posting failures now settle through the terminal `SplatLoadError` worker
  path.

- **Breaking:** `createSplatRenderer()` is now `createWebGPURenderer()`; the old
  name is removed. Its public options and GPU seam types now use the same
  `WebGPURenderer` terminology. The README, quick-start page, and first-viewer
  example construct a standard three.js renderer, while the following
  local-file walkthrough introduces VLAM!'s optional helper for demanding
  scenes. The helper's API reference documents every added parameter and a
  copyable equivalent for applications that own WebGPU device creation.

### Fixed

- The demo defaults to stable radix sorting for LCC/LCC2 in desktop HD;
  mobile, SD and smooth profiles retain counting. HD/SD switches live through
  `SplatMesh.setSortStrategy`, and explicit `?sort=` choices still take precedence.

- `MergedSplatMesh` now honors `sortStrategy: 'radix' | 'exact'` instead of
  silently using counting sort. Stable radix keys include each source's live
  transform, preserving one global depth order across overlapping clouds.
  The exact-sort GPU harness checks permutations, stable ties, camera reversal,
  source movement, rotation, scaling, removal, and unified streamed/static draws.

### Performance

- Experimental static LOD now chooses deterministic Morton-local pairs by
  Gaussian similarity, color, and opacity before moment matching. This avoids
  needless blends across nearby but separate surfaces while retaining the
  existing worker-built, resident hierarchy contract.

- Dirty texture uploads reuse one merged row list for core and packed-SH
  textures, without copying the pending list or allocating a new span for
  every overlap.

## [0.5.0] - 2026-09-04

### Added

- Streamed SOG and `.lcc2` enable SH by default when a tile's `meta.json`
  reports `shN`. The loader peeks one chunk (a small JSON GET, or a ranged
  ZIP tail plus `meta.json`) instead of allocating pool textures speculatively.
  Still off on the `smooth` profile, demo SD, and explicit `shBands: 0`. A
  server that ignores HTTP Range keeps SH off. See
  [streamed shN notes](docs/formats/streamed-shn-notes.md).

- Standalone Spark 2.1.0 / VLAM benchmarks with defaults and matched presets,
  identical cached scenes and camera paths, CPU/GPU timing, retained screenshots,
  and an alternating sequential comparison suite. VLAM accepts `backend=webgl`
  for a WebGL2 + worker-sort diagnostic against Spark. See
  [the protocol](docs/render-benchmark.md).

## [0.4.4] - 2026-09-04

### Fixed

- **Prefix-reader `.rad` publish gate no longer freezes first paint or refinement.**
  Speculative `fetchIntent` runs are excluded from the presented cut and no
  longer block publishing it. Cache-full and pool-pressure valves apply after
  first paint as well as before it, so a never-landing prefetch cannot hold a
  drawable overview hostage. Chunked prefix `.rad` (format `rad-chunk`) now
  gets the same capture-sized cache ceiling as the page-table path even when
  `chunkSize` is unset. Cut quality uses level base `1024` instead of `32`, so
  deep RAD chunk-index levels are not scored as regressions against the
  overview (that left meshes stuck at ~53k after a fast first paint). After
  the first presented cut, later swaps stay monotonic: pressure must not retire
  coverage for a coarser/partial replacement. Hidden staging of a later cut
  still does not skip camera depth-sorts.

### Performance

- Rendering benchmarks now default to a stationary camera, restart after hidden
  intervals, drain GPU timestamps during measurement, and retain screenshots
  after renderer disposal. Reports distinguish sampled GPU timings and actual
  splat draws from total draw calls and include comparison settings and versions.

- **Default splat rendering no longer pays for redundant work.** Transparent
  double-sided splat billboards use Three.js's single-pass path, the default
  display graph omits relighting texture reads until a map is configured, and
  zero-aperture depth of field skips its projection math. Appearance, blending,
  live effect setters, and the public API are unchanged. The frame benchmark
  JSON now records Three.js render submissions separately from CPU frame time.

## [0.4.2] - 2026-09-03

### Fixed

- **Demo WebGPU sorting defaults to the per-frame counting sorter again.**
  The demo had been forcing `sortStrategy: 'worker'` to mimic Spark's async
  cadence; Spark comparison is load speed and LOD quality, not that sort.
  A 2M-splat orbit waited on an in-flight CPU worker (HUD `sort 0 Hz` /
  `age` hundreds of ms) and `?sortIntervalMs=0` could not help.
  `?sort=worker` remains an explicit A/B. WebGPU also no longer uploads an
  unsorted CPU `splatIndex` on the first streamed commit, which was drawing
  a few frames of pool order before the GPU permutation stuck.

- **Page-table `.rad` holds the last complete LOD cut until the frontier
  has the chunks it asked for.** After the first cover, replacements stage
  onto an undrawn tail; the drawn prefix swaps only when `touched` is empty,
  the chunk cache is full, or the camera moves. Publishing every drained
  intermediate cut was still swapping LOD levels as each chunk landed. The
  cut search also no longer coarsens `solvedLimit` after a budget clamp.

## [0.4.0] - 2026-09-02

### Fixed

- Demo auto-framing now finds a dense detailed region before framing a scene,
  so sparse distant splats cannot open the viewer on an empty view. Wheel and
  free-flight navigation use that same region's scale, preventing outlier
  bounds from causing large camera jumps.

## [0.3.4] - 2026-09-02

### Fixed

- Demo `?scene=` downloads now show a live percent (and a bar) instead of a
  stuck "Loading…". The overlay ticker used to start only after the scene
  finished, so a large `.ply` had no determinate progress for the entire
  fetch. After the last byte the copy switches to "Decoding…" until the
  mesh mounts.

- Classic `.lcc` `initialReveal` now defaults to `'hold-coverage'`: hide the
  mesh until every in-view cell has covering coverage resident, then keep
  that shell while L0 refines. Nearby cells freeze at L1 (finest+1); farther
  in-view cells freeze at coarsest. The pick uses unpadded frustum hits plus
  an AABB-vs-forward-half-space test, and always includes neighbours within
  `lodBaseDistance` that poke in front (30 m PentHouse columns 5 m away).
  Nearby in-view fetches rank by distance so a far cell on the look axis
  cannot starve that neighbour. The old one-home-cell `'hold-near-l0'` hold
  remains an explicit opt-in. `?initialReveal=progressive` still opts out. Classic
  `environment.bin` is now the scene environment tile (same path as `.lcc2`
  `env.sog`), so first paint waits for the sky as well.

## [0.3.2] - 2026-09-01

### Added

- **`StreamedSplatMeshOptions.allowFinestLevelLift`.** Hosts that pin `budget`
  and/or `maxBudget` can opt in so `.rad` strategy selection and pool sizing
  still run `liftBudgetToFinestLevel` under that ceiling. Without it, a capture
  whose leaf count sits between the host ceiling and the foveation threshold
  incorrectly lands on the page-table path instead of the prefix reader.
  `budgetCap` still vetoes the lift.
- **`StreamedSplatMesh.radStrategy`.** Read-only `'prefix' | 'page-table' | null`
  for hosts that need to tell which `.rad` path loaded.

### Changed

- **RAD LOD alpha helpers are test-only.** The numeric reference for decoded
  alpha, merged-node classification, and `centers.w` display opacity lives under
  `src/lib/__tests__/helpers/rad-lod-alpha.ts`. Production display, pick, and
  unified gather shaders keep the original encoded alpha for classification.

- **Repo layout.** Viewer HTML lives in `src/viewer/` (`index.html` plus the
  GPU harness shells). The docs-site Cloudflare worker is
  `site/site-worker.js`. TypeDoc configs live in `site/`. Extra Vite configs
  live in `scripts/`. `npm run dev` still serves `/demo/`,
  `/chunk-harness.html`, and `/unified-harness.html`. Library sources under
  `src/lib/` follow the published subpaths (`core/`, `loaders/`, `streaming/`,
  and so on); each folder's `index.ts` is that package entry.

- **Multi-mesh terminology.** Guides and implementation comments call
  secondary splat content an additional mesh (or a member / source in APIs),
  not a marker. Viewer-only sort-benchmark JSON reports LOD mutation events
  as `eventCount`; there is no `markerCount` alias. Visible pins,
  annotations, and measurement points still use marker.

- **Package entry split (breaking).** Optional systems no longer ship on
  `@voluma/vlam`. Import loaders from `@voluma/vlam/loaders`, static auto-LOD
  from `@voluma/vlam/static-lod`, streaming from `@voluma/vlam/streaming`,
  unified rendering from `@voluma/vlam/unified`, and volume selection from
  `@voluma/vlam/selection`. There are no deprecated re-exports. The
  `StreamedSplatMesh.loadAutoLod()` alias is gone; call
  `StaticLodSplatMesh.load()` on the static-lod entry. Core keeps `SplatMesh`,
  `SplatPool`, `MergedSplatMesh`, renderer helpers, and type-only format contracts
  used by those signatures.

- **Public names (breaking).** Composite and loader symbols now match the
  vocabulary in `docs/guide/terminology.md`. There are no compatibility aliases.

  | Was | Is |
  | --- | --- |
  | `UnifiedSplatRenderer` | `UnifiedSplatMesh` |
  | `UnifiedSplatRendererOptions` | `UnifiedSplatMeshOptions` |
  | `supportsUnifiedSplatRenderer` | `supportsUnifiedSplatMesh` |
  | `SplatScene` | `MergedSplatMesh` |
  | `SplatSceneOptions` | `MergedSplatMeshOptions` |
  | `AddSourceOptions` | `MergedSplatSourceOptions` |
  | `MAX_SOURCES` | `MAX_MERGED_SPLAT_SOURCES` |
  | `loadScene` | `loadSplatData` |
  | `loadSceneFile` | `loadSplatDataFile` |
  | `SplatLoadOptions` | `SplatDataLoadOptions` |
  | `SplatFileLoadOptions` | `SplatDataFileLoadOptions` |
  | `SplatSourceFormat` | `SplatDataFormat` |
  | `SplatData.sourceFormat` | `SplatData.format` |
  | `SceneCollision` | `SplatCollisionData` |

  Subpaths (`@voluma/vlam/unified`, `/loaders`, `/static-lod`) are unchanged.
  `addSource` / `removeSource` stay; source means a mesh registered with a
  composite. `'page-table'` is the only `.rad` foveation spelling; `'pagetable'`
  and `SplatFoveationModeInput` are gone. The demo query is
  `?foveationMode=page-table`.

### Fixed

- **RAD fade preserves LOD shape.** Fractional source opacity and alpha
  modifiers no longer reclassify merged `.rad` nodes as leaves. Classification,
  remap, σ-cutoff, and super-Gaussian falloff use the original encoded alpha;
  visual opacity is a post-falloff multiplier (`centers.w` in unified gather).
  Unit regression covers merged (decoded ≈ 1.6) and leaf fades; the unified
  GPU harness samples center and off-center pixels through `1 / 0.75 / 0.5 /
  0.25` on both the unified draw and the standalone material. Headed
  construction-timeline comparison is deferred to Voluma's `VLAM_SRC`
  adoption; this change does not alter host budgets.

### Added

- Quest XR stability harness: recognized standalone headsets use a 0.7 WebGL
  framebuffer scale and 30 Hz worker-sort attempt ceiling while pose/projection
  still update every frame. `?xrScale=`, `?xrSortHz=`, `?xrStability=`, and the
  opt-in `?xrDepth=` depth experiment support A/B runs; `?xrDiagnostics=1`
  adds an opaque reference cube and periodic frame/sort timing JSON. The
  headset-friendly `/xr-test` page launches the full comparison matrix without
  typing query strings, including streamed Sandwijck SOG and Dehaar LCC2 runs.
  Fixed foveation now actually defaults to maximum; the absent query parameter
  had previously parsed as explicit `?foveation=0`.

- Proxy-mesh splat relighting (PlayCanvas-style): `SplatMesh.setRelighting` /
  `UnifiedSplatMesh.setRelighting` multiply baked splat color from a
  screen-space lit-proxy RT; `createRelightingProxy` /
  `createRelightingShadowFactorMaterial` / `renderRelightingFactorMap` in
  `@voluma/vlam/effects`. Shadow-factor materials accept weighted independent
  lights with average or minimum-umbra combination; demo `?effects=relight`
  uses LCC collision tiles or a `?proxy=` surface GLB. See
  `docs/guide/relighting.md`. Worked example: `site/examples/relight.md`.
- Relighting light contributions accept an optional `fill` boost: directional,
  point, and spot lights add shadow-occluded Lambert light, with live world-space
  poses plus distance and cone attenuation for punctual lights.
- `worldWarpPreset` (`@voluma/vlam/effects`): camera-centered planet / bowl
  splat wrap. Demo: `?effects=warp`. Worked example: `site/examples/tiny-planet.md`.
- Docs streaming walkthrough (`site/examples/big-scenes.md`) runs Dehaar `.lcc2`
  live via `/remote/`, with a quality slider on `setBudget`.
- Demo `?hud=1` names the SD/HD toggle and the browser, so a pinned
  `?pixelRatio=` cannot be read as the quality preset. The same panel lists
  MSAA, Gaussian cutoff, contribution profile, native dpr, and whether
  adaptive dpr is armed.
- `.lcc2` `initialReveal: 'hold-coverage'` (library default): hide the
  mesh until every in-view octree cell has coarsest coverage resident
  **and** the environment tile is in the pool, then keep that cover until
  finer tiles replace it so first paint does not flash empty cells or a
  missing sky. The env tile is fetched at priority. `?initialReveal=progressive`
  opts out. See `docs/formats/lcc2-notes.md`.

### Fixed

- Select-and-cut live example now includes the combined transform-gizmo
  button its script initializes, preventing startup from stopping before the
  render loop and leaving the goose invisible.

- Demo proxy relight: tree-canopy shadow sparkle. Collision foliage no longer
  self-receives (`receiveUpMin` on `createRelightingShadowFactorMaterial`);
  a 20 / 50 / 160 m cascade stack (`midLight`, `outerLight`) plus a scene-sized
  far cascade (`farLight`) so close and mid-range trees stay stable without
  clipping distant umbras. Outer uses a 4096 map so the 40–100 m band stays dense.

- The viewer now releases its GPU renderer when entering the browser's
  back-forward cache and reloads if that disposed page is restored. Repeated
  Quest XR A/B runs no longer retain WebGL contexts until new contexts fail.

### Verified

- Discrete Windows NVIDIA Ampere classifies as `gpuClass: 'discrete'` on
  `goose.sog`. MacBook Air M3 Safari WebGPU classifies as `integrated`
  (`?hud=1`, `mem - desktop integrated`). Galaxy S24 Ultra Chrome 151 WebGPU
  classifies as `mem 8 mobile discrete` (Adreno probe default; phone caps
  still apply). Remaining mobile matrix: non-Pro iPhone 15.
- MacBook Air M3 (8 GB, Chrome and Safari WebGPU): demo performance mode
  stays default-on for `integrated`. Goose 149k is 60 fps and looks fine in
  SD. Streamed ~1M (Dehaar `.lcc2`, sandwijck SOG, RAD canopy) is already
  fill-bound in SD; HD MSAA is tens to hundreds of milliseconds of GPU. No
  Mac-specific HD default. See `docs/capabilities.md`.
- Galaxy S24 Ultra Chrome 151 WebGPU: goose.sog SD (149k) 60 rAF / 9.6 ms
  GPU, p99 60 fps, missed 0. HD (MSAA 4) ~58 rAF / 14.5 ms GPU, p99 30 fps.
  Dehaar SD at the 600k cap is ~48 rAF / 21 ms GPU vs HD ~26 rAF / 27 ms. A
  one-tab 5 s orbit at a lighter cut is ~54 rAF / 14 ms GPU and still
  streaming. sandwijck stays mid-stream at 5 s; GPU rises toward the 1M cap.
  Keep the phone SD default. See `docs/capabilities.md`.

### Changed

- Demo `?effects=relight` adds a warm directional Lambert boost
  (`0xffa040`, `diffuse` 0.8) on top of the shadow-factor multiplier, so
  sun-facing proxy coverage brightens and tints instead of only darkening
  in umbra. `createRelightingShadowFactorMaterial` accepts optional
  `color` / `diffuse` / `direction`; default `diffuse` 0 keeps the
  previous identity-when-lit behaviour.

- Docs "Open demo" / nav Demo load Dehaar (`.lcc2`) via `/remote/`. The
  home-page embed stays on `goose.sog`. Open demo also expands the file
  pickers (`?welcome=1`). Both CTA links opt into goose fallback with
  `?fallback=goose` if Dehaar cannot be fetched; a constructed `?scene=`
  still surfaces the error.

- Demo HD/SD now retargets renderer MSAA in place. A reload is no longer
  required, so a splat opened from the file picker stays on screen.

- The demo relight effect no longer places an orange cylinder in the scene.

- Copy-view links restore walk mode from `?fpv=1` after the collision BVH has
  its first tile, instead of dropping the flag because the world was not ready
  yet.

- The `/demo/` cinematic-orbit control starts paused. The home-page embed still
  orbits on load. A play/pause click is still remembered across reloads.
  Pressing play starts the orbit immediately; a camera interruption still waits
  five seconds before the path resumes.

- Transitive `nanoid` is pinned at `3.3.18` (CVE-2026-67213 / GHSA-2v37)
  and the existing PostCSS override is raised to `8.5.26`. Vite, Vitest, and
  VitePress still pull PostCSS, which cannot use nanoid 5.x. Dev-tooling only;
  the published package is unchanged (its only dependency is the `three`
  peer).

- Demo chrome: HD/SD, copy-view, and cinematic play sit under the hamburger
  as matching 30px circles. Tool/effect pickers drop the prefix in favor of
  that word as the empty option. On a narrow viewport the pickers share a
  row and the splat readout sits under them.

- Double-click and double-tap teleports now ease the camera to a point three
  units from the selected splat over half a second instead of moving instantly.

- **Mobile coverage now floors only undersized splats.** Mobile keeps the
  reference 3σ cutoff and defaults `minSplatSizePx` to 1.5 px, closing distant
  gaps without growing every splat and bringing expensive fill-bound frames
  back. Desktops, including integrated/fallback devices, retain a disabled
  floor. Explicit `maxStdDev` and `minSplatSizePx` options still override the
  device defaults, including `minSplatSizePx: 0`.

- **Subject-aware demo framing.** Object captures with a compact, finely
  reconstructed subject inside a coarse environment sphere now fit and orbit
  around the detailed covariance cluster instead of starting outside the full
  shell. Besides presenting the intended subject, starting inside avoids the
  severe fill-rate cost of projecting the sphere's large background Gaussians
  across the viewport.

- **Demo performance mode now includes the iPhone fill cuts.** On an iPhone 15
  Pro, a 600k LCC-class scene at dpr 1 still missed vsync on hard orbits
  because the mobile 4σ Gaussian cutoff and renderer MSAA together pushed GPU
  render past 16.6 ms. Performance mode (already default-on on phones) now
  uses the reference 3σ cutoff and disables renderer MSAA. Coverage tails and
  MSAA return when the mode is off (`?maxStdDev=` / `?rendererAntialias=1`
  still pin A/B). `SplatMesh.setMaxStdDev` applies the cutoff live, the same
  way `setPerformanceProfile` already did for contribution culling.

- Run the cinematic camera orbit in the home-page goose viewer while keeping
  its play/pause control exclusive to the full viewer.

- **Landscape-aware cinematic orbit.** Wide ground captures (a disk of terrain,
  including a cloud/sky dome) now orbit from inside at eye height instead of
  turning around the bounding box from outside. Compact objects such as
  `goose.sog` keep the existing outside path. Streamed landscapes use LOD leaf
  heights (SOG/LCC) or the `.rad` chunk-0 overview to find the terrain, so
  underground AABB outliers no longer place the camera below the ground. A
  flat splat slab (wide ≫ tall) raises that in-scene camera by the same
  height fractions as an object orbit, so the eye sits above the surface
  instead of inside the gaussians.

- **Higher object cinematic orbit.** Compact captures place the demo camera
  and look-at from the splat's vertical span (a -9 to 9 splat starts at camera
  y = 8 looking at y = 3, and climbs to 12). Camera height still bobs during
  the orbit, but stays above a relative floor of 2. Zoom now swings ±30%
  around the fitted distance (±20% for landscapes).

- Render GPU picking through a persistent 1×1 target instead of allocating and clearing a
  full-viewport color and depth target for every pick.

- **Lean, source-backed documentation.** Removed checked-in TypeDoc output,
  implementation diaries, superseded designs, and milestone archives. The API
  reference is now generated locally or with the site, while the roadmap and
  documentation index cover only current behavior and open work.

### Fixed

- Adaptive pixel ratio no longer treats WebGPU pipeline-compile frames as
  fill pressure. `suggestAdaptivePixelRatio` ignores a short warmup and
  hitches several times the EMA, and the demo HD button snaps to the quality
  ceiling live (MSAA, cutoff, budget, and drawing-buffer size) without a
  reload. A 60 Hz display cannot climb back from dpr 1 once vsync is 16.7 ms.
  HD's ceiling is `recommendedMaxPixelRatio` (1.5 on this Air), not
  `min(devicePixelRatio, …)`, so a window that reports native dpr 1 can still
  supersample. The ratio is re-applied after `renderer.init()`, which was
  resetting a pre-init `setPixelRatio` back to 1.

- Classic `.lcc` loading now survives production rebundling by lazy-loading
  through the stable public LCC format entry instead of synthetic internal
  chunk exports. LCC2 and collision helpers use the same safe import path.

- Make demo double-tap teleport independent of iOS GPU pick readback by using
  a synchronous resident-splat ray query, capturing gestures at the window,
  and accepting the browser's double-click-count fallback.
- Remember the demo's cinematic-orbit play/pause choice across page reloads.
- **Hold-still press to go forward.** The demo only starts walking or flying
  forward when a camera press stays within 2 CSS pixels for 300 ms. Looking
  around during that window cancels the hold; after it engages, looking
  around while moving still works.
- Preserve the user's zoom distance when the cinematic camera orbit resumes
  after its five-second idle delay.
- Pause the demo camera's touch gestures while dragging any Select & Cut
  transform-gizmo handle, so translate, rotate, and scale no longer move the
  camera at the same time.
- Restore render-target, depth-order, and demo mirror visibility state when a
  secondary-view render throws; targeted unified views also avoid a temporary
  size-vector allocation per draw.
- Keep the Select & Cut transform gizmo and selection preview available for
  streamed scenes, while clearly disabling destructive separation because the
  resident LOD is not the full capture.
- **Mobile double-tap teleport.** The demo recognizes the pair on the second
  press, counts a short cancelled touch as a tap (WebKit often fires
  `pointercancel` from `setPointerCapture` instead of `pointerup`), and
  `preventDefault`s the second `touchstart` so iOS cannot steal it as page
  zoom. Holds, drags, and two-finger pinches still cancel the sequence.

### Added

- Public docs and interactive demo at https://vlam.voluma.ai, deployed from
  `main` by the Deploy workflow.

- **Cinematic demo orbit.** The full viewer now follows a looping 30-second
  camera path with variable speed, height, and distance, with a play/pause
  control and automatic five-second interruption recovery for manual navigation.

- **Opt-in unified modifier caching.** `UnifiedSplatRenderer.addSource()` can
  cache static modifier output with `cacheModifiers: true`; hosts invalidate
  changed uniforms or channels explicitly through `invalidateSource()`.
- **Feathered wave animation for Select & Cut.** Separated regions can now use
  a travelling, wind-like ripple that ramps from no displacement at the cut
  boundary to full strength after the outer 10%, hiding the selection seam.

- **Hold-to-move controls.** A pointer press held longer than 300 ms now moves
  the demo camera forward while the gesture continues; shorter drags remain
  orientation-only gestures.

- **Experimental exact Float32 depth sorting.** `sortStrategy: 'exact'` keeps
 every IEEE-754 depth bit through eight stable GPU radix passes, avoiding the
 scene-bounds quantization used by the existing 24-bit `'radix'` path. The
 unified work-buffer renderer accepts the same opt-in strategy. `?vlamSort=radix` 
 and `?vlamSort=counting` remain available for performance comparisons.

- **Merged auto-LOD for static splat files.**
  `StreamedSplatMesh.loadAutoLod()` loads `.sog`, `.ply`, `.spz`, `.splat` and
  `.ksplat` into a worker-built, moment-matched spatial hierarchy. The returned
  `StaticLodSplatMesh` uses the existing camera-foveated frontier traversal and
  exposes `budget`, `budgetCeiling`, `contentSplatCount` and `setBudget()` so a
  host can adapt detail without dropping arbitrary source prefixes. Download
  and hierarchy-build progress are reported separately, and abort/dispose
  terminate the hierarchy worker. Camera cuts remap resident pool indices only;
  the full hierarchy is uploaded once (~2× the finest budget in pool slots).

- **`createSplatRenderer()`**: one call that returns a `THREE.WebGPURenderer`
  configured for splat rendering, replacing the eight lines of adapter/limits
  boilerplate the getting-started example used to open with.

  The boilerplate had exactly one correct answer and was silently wrong in two
  ways. Without raised `requiredLimits` nothing complains at renderer creation;
  the throw arrives past ~8.4 M unified splats. And leaving `requestDevice` to
  three means none of the adapter's features are requested. Without
  `core-features-and-limits` three treats the backend as compatibility-mode and
 **drops MSAA with no warning**. The helper owns the device request, so it also
 keeps the real error, which three's `getFallback` hook discards.

 It degrades to WebGL2 exactly as before (`requireWebGpu: true` throws
 instead), warns through `setVlamLogHandler` rather than the console, passes
 every `WebGPURenderer` option through, and leaves `setSize`, `init()` and
  `outputColorSpace` to the host. `recommendedWebGpuRequiredLimits` and
  `webGpuPowerPreferenceOptions` remain exported for hosts that own device
 creation themselves.

### Changed

- **Demo and select-and-cut example use transform-gizmo combined mode by
 default** (`@voluma/three-transform-gizmo` `^0.9.0`). Translate, rotate and
 scale handles show together; dedicated modes remain on the mode toggles.

- **Breaking: every format parser now lives on `@voluma/vlam/formats/*`.**
  `parseSplatPly`, `parseSog` and `parseSogDirectory` are no longer exported
  from the main entry, they were the last two parsers still on it.

  ```ts
 // before
 import { parseSog, parseSogDirectory, parseSplatPly } from '@voluma/vlam';
 // after
 import { parseSog, parseSogDirectory } from '@voluma/vlam/formats/sog';
 import { parseSplatPly } from '@voluma/vlam/formats/ply';
  ```

  Loading is unaffected: `loadScene`, `loadSceneFile` and
  `StreamedSplatMesh.load` still accept every format with no subpath import.
 The two parsers were shipping twice, once as main-thread code on the entry,
 once inside the inlined loading worker, and only the first copy was ever
 reachable from the public API.

- **`.spz`, `.splat` and `.ksplat` decode in a second worker, loaded on demand.**
 The loading worker is inlined into the published entry, so every parser it
 imports becomes a string literal that no consumer's bundler can tree-shake -
 including SPZ's ~39 KB base64 ZSTD wasm (16 KB gzipped). Every consumer who
 loaded any scene paid for it, whether or not they ever opened a `.spz`.

 Those three whole-file formats moved to a `one-shot-worker` that `ChunkLoader`
 imports the first time one is actually requested. Decodes still run off the
 main thread, and nothing changes for callers. `dist/index.js` drops from 89 KB
 to 67 KB gzipped; the main entry's whole static graph, from 135 KB to 113 KB.

- **The published package no longer carries sourcemaps for files it does not
 ship.** The three workers are inlined, so their `.js` chunks are discarded -
 but Vite still wrote the maps, leaving 420 KB of `dist/assets/*.js.map`
 pointing at files that do not exist. The package drops from 2.52 MB to
 2.12 MB unpacked. Maps for the chunks that *are* published keep their
 embedded `sourcesContent`, so stepping into library code still works.

### Fixed

- **A large `.rad` stalled far below its splat budget and stayed soft.**
  `cest_ca.rad` (11.4 M leaves, 4 M budget) settled at ~1.3 M resident splats and
  took minutes to climb, so the scene rendered at a much coarser cut than the
  budget allowed. Spark shows the same file sharp within a second or two.

  The per-plan append cap that bounds paging cost (60 k splats, added to stop a
  141 ms apply freeze) bounded only what a plan *applies*. The traversal and the
  pager diff behind it were still O(whole frontier) and ran again for every one
  of the ~66 plans a cold 4 M frontier needs, quadratic delivery, so the ramp
  never finished before something moved the camera and restarted it.

  The pager now keeps what a truncated plan deferred, and an unchanged reschedule
  *drains* that remainder instead of recomputing an answer it already has: no
  traversal, no diff, O(60 k) per plan. A camera, limit, budget or capacity
  change still re-traverses; a newly cached chunk deliberately does not, since it
  cannot invalidate a queued splat and cold loads are exactly when chunks arrive
  continuously. Queued splats pin their chunks against eviction, so a drain can
  never gather a hole. Measured on `cest_ca.rad`: 4.06 M resident with a median
  plan of 78 ms, against ~1.3 M and 8–12 s per plan before.

- **The frontier worker's chunk cache under-charged itself by ~20 %.** Its byte
  accounting counted positions, colors, covariances and SH but not the LOD tree
  arrays it retains and traverses, and `estimateSceneDecodedBytes`, which sizes
  the cache floor, made the same omission. A capture the floor was computed to
  hold therefore started evicting itself mid-load. Both now count the tree.

- **A `.rad` region flashed dark spots while it sharpened.** Streaming in a new
  level of detail briefly punched holes in the segment being refined, visible
  as background showing between the splats, where Spark rendering the same file
  shows none.

  A refinement in a `.rad` always splits across two swap groups. Grouping pairs
  adds with removals by leaf-interval overlap, which holds for the octree formats
  because a parent's interval contains its children's; but `.rad` keys runs by
  global splat index and a node's children live in a *later chunk*, so a parent
  and its children can never land in the same group. The parent's group committed
  immediately while the children's group was still staging its upload, and for
  those frames the region drew with its coarse splats already retired and their
  replacements not yet visible.

  A group that retires coverage now waits until every purely additive group has
  landed, the same guarantee Spark gets from `SparkRenderer.driveSort`, which
  advances `display` only once a sort of the new mapping completes, holding the
  previous complete frame meanwhile. Waiting costs brief over-draw, never a hole,
  since a deferred group keeps rendering its old runs. Pool pressure releases the
  wait, so retirements still happen exactly when their rows are needed.

  Measured over 30 s of streaming the 132-chunk `oldtimers-route` capture: frames
  that lost coverage fell from **258 to 3**, splats lost from **667,680 to
  6,316**, and the worst single-frame loss from **2.14% to 0.38%** of the drawn
  set. In the first ten seconds, where the artifact was most visible, 130 such
  frames became 1. A tick-bounded release was tried first and is worse on both
  counts, it retires in bulk when it fires, so the bound survives only as a
  backstop well past the point of interference.

- **`.rad` loaded every spherical-harmonic band the file carried, on every
  device, ignoring both the `smooth` performance profile and an explicit
  `shBands: 0`.** `buildRadScene` never received the resolved band count, so
  `scene.shBands` came straight from the file's `maxSh`, and
  `StreamedSplatMesh.fromSource` applied it *after* spreading the caller's
 options, overriding them. `.rad` was the only format affected: LCC threads
 the resolved count into its builder, and LCC2/SOG treat SH as opt-in.

 The cost was paid every frame by every drawn splat: four extra `RGBA32UI`
 texture fetches and a 15-coefficient evaluation in the vertex stage, plus
 128 B/splat of memory (64 GPU + 64 CPU backing). On a 3-band capture that is
 **48% of the entire pool**, measured on an 8.6M-splat `.rad` at 8.8M pool
 slots, where the pool fell from 2,221 MB to 1,144 MB once the bands were
 actually declined. Mobile defaults to the `smooth` profile, so mobile was
 paying all of it while asking not to.

  `buildRadScene` now takes a `maxShBands` cap. The cap is deliberately
  all-or-nothing, `0` declines SH, anything else keeps the file's bands -
  because the `.rad` decoder emits the file's full band count and
  `SplatMesh.writePackedSh` only copies packed words when the counts match
 exactly; a partial cap would allocate the smaller set of textures and fill
 them with *neutral* words, paying for SH and rendering flat.

- **A `.rad` whose budget could not hold its leaves rendered at uniform low
 detail, and never sharpened as the camera approached.** `buildRadScene` chose
 between the prefix reader and the foveated page table on leaf count alone
 (`> 6M`). The prefix reader is camera-*independent*, it grows a resident
 prefix of the chunk sequence, coarsest first, until the drawn count reaches
 the budget, so its one advantage is reaching full leaf resolution when
  `budget >= leafCount`. Below that the advantage inverts: a 1M budget on a
  5.9M-leaf capture spreads ~1/6 resolution over every surface, and walking up
  to something cannot sharpen it.

  Desktop hid this because `liftBudgetToFinestLevel` raises a moderate capture's
  budget to its leaf count. **Mobile is deliberately exempt from that lift**, so
  phones took the prefix path at a sixth of the resolution. The choice now also
  tests the budget, against the post-lift value, mirroring the caller's own
  precondition for the lift (neither `budget` nor `maxBudget` pinned), so a
  host sizing additional meshes explicitly gets the foveated path for the same reason a
  phone does. Desktop behaviour is unchanged.

- **A page-table `.rad` handed the worker spherical harmonics the mesh had
  already declined, and they were 60% of its chunk cache.** The `.rad` decoder
  emits whatever bands the file carries regardless of what was requested, and
  `forwardChunkToWorker` passed them straight through, so declining SH stopped
 the pool allocating it and the shader evaluating it, but every cached chunk
 still carried it. At 15 coefficients that is 60 B/splat against 40 B for
 position, colour and covariance combined.

 Measured on the reference capture with SH declined: the worker counted
 **100 B/splat** where the cache-floor estimate assumes 40, so the cache filled
 at ~52 chunks' worth of its limit instead of the 132 the estimate predicts,
 and the frontier thrashed, one eviction and one refetch every couple of
 seconds indefinitely, resident chunks oscillating in the low 70s, on a scene
 that had long since settled at full detail. After the fix the same scene
 reports 29 B/splat, converges to 79 chunks at 198 MB of a 330 MB limit, and
 issues **zero** fetches and zero evictions once settled.

- **A page-table `.rad` thrashed its chunk cache, refetching a chunk every
 couple of seconds forever.** `estimateSceneDecodedBytes` sizes the worker's
 cache floor, and it sized from `contentSplatCount`, which for a LOD tree is
 the **leaf** count. The cache holds whole decoded *chunks*, and those carry the
 internal merged nodes too. On the reference capture that is 5,880,090 leaves
 against 132 x 65,536 = 8,650,752 nodes, so the floor came out at **224 MB for
 a working set of ~229 MB**: the frontier evicted a chunk, immediately asked for
 it back, and never converged. Measured on an iPhone as resident chunks
 oscillating 75/76 with `cacheFull` set and priority fetches still climbing.

 It now sizes from `chunkSize x chunkUrls.length`, 330 MB on that capture, so
 the working set fits. This does not reserve memory: the floor is a cap on a
 cache that only holds what has been fetched, and with the sweep declined on
 mobile that is the working set and nothing more. New `fetchCounts` on
  `StreamedSplatMesh` (lifetime totals by fetch kind, plus evictions and cache
  state) is what made the distinction between "still converging" and "thrashing"
  visible; the demo HUD shows it.

- **A page-table `.rad` kept streaming indefinitely after the view had settled,
  pulling the whole capture down on speculation.** The background sweep
  pre-warms every chunk into the worker cache in file order, and stops only when
  `pageTableCacheFull` latches, which needs an eviction. But the cache floor is
 sized from the capture itself
 (`min(PAGETABLE_CACHE_FLOOR_BYTES, estimateSceneDecodedBytes(scene))`), so any
 capture that fits its own floor is never evicted from and is therefore swept to
 completion. On the 5.9M-leaf reference `.rad` with SH declined that is a
 235 MB floor against a 235 MB decoded capture: a steady ~1 chunk/second drip
 downloading all 447 MB and decoding it, long after the scene was at full
 detail.

 The `smooth` performance profile (the default on mobile) now declines the
 sweep. On desktop it is a good trade. RAM is cheap and turning the camera is
 served from memory rather than a level-by-level network ladder. On a phone it
 is the wrong trade in every currency at once: possibly-metered download, a
 decoded cache rivalling the splat pool on the platform that kills tabs for
 exactly that, and continuous decode CPU and heat, all for a camera move that
 may never happen. The cost of declining is that refinement after a turn
 fetches on demand.

- **Demo: performance mode overrode every device tier instead of tightening
 it.** It passed `PERF_MODE_BUDGET` as an explicit `budget`, and an explicit
 budget bypasses `resolveSplatBudget` entirely, so the flat 1M constant
 replaced whatever the device's own tier had chosen. On a Galaxy S7 that
 *raised* the budget from its 750k tier to 1,000,000: performance mode
 increasing the load on the weakest device tested. It now applies
  `min(PERF_MODE_BUDGET, resolveSplatBudget())`, a ceiling rather than a
  setting, and is unchanged wherever the device budget already meets or exceeds
  the cap.

- **Demo: the HUD told WebGL2 devices to set `?gpuTimestamps=1`**, a flag that
  can never resolve there, timestamp queries are WebGPU-only, and `/go` sets it
  unconditionally anyway. It now says so.

- **`StreamedSplatMesh` gave every iPhone a 128 MiB decoded-chunk cache instead
  of 32 MiB.** Its private `defaultCpuCacheBytes` re-derived the policy in
  `resolveCpuCacheBytes` but defaulted a missing `navigator.deviceMemory` to
 4 GiB. iOS never reports `deviceMemory` at all, so every iPhone took that
 fallback, on the one platform that kills a tab for holding too much. It now
 delegates to `resolveCpuCacheBytes`, which is also exported.

 Note this does **not** shrink the cache on a page-table `.rad`: that path
 takes `max(cpuCacheBytes, min(PAGETABLE_CACHE_FLOOR_BYTES, sceneDecodedBytes))`,
 so the capture-sized floor wins and the 32 MiB never applies. The fix matters
 for the non-page-table streamed paths; page-table memory is bounded by the
 sweep change above instead.

### Changed

- **`.rad` no longer forces Spark's √8 (≈2.83σ) Gaussian cutoff on mobile.**
 Spark sets `sqrt(8.0)` unconditionally and matching it is what makes a `.rad`
 look like Spark's render, but it is wider than the 2.5 every other format
 falls back to on mobile, and quad area goes as σ², so `.rad` drew 1.28× the
 fragments of any other format on the one class of device where splat
 rendering is fill-bound. Desktop is unchanged. New
  `recommendedRadMaxStdDev(profile)` exports the policy.

### Added

- **A no-WebGPU mobile tier, the tightest of them.** `SplatDeviceProfile.hasWebGpu`
  (from the presence of `navigator.gpu`). Without WebGPU there is no compute
  path, so the depth sort runs on the CPU in a worker and scales with splat
  count far worse than a GPU radix sort, and a phone still on the WebGL2
  fallback is old for the same reason it lacks WebGPU. Measured on a Galaxy S7
  (2016, WebGL2) at 750k, the low-power tier at the time: **5 fps, 194 ms
  frames**. Desktop is
  exempt: a desktop on the fallback sorts on a far stronger CPU, and a driver
  blocklist on capable hardware should not cost it 8× its budget.

  The tier caps are now a **minimum over every applicable cap** rather than a
  ternary chain. The chain was order-dependent, and the order was wrong: a
  low-power *headset* matched the headset branch first and got 1M, more than the
  a low-power phone got, purely because of evaluation order.

- **A low-power mobile tier.** `SplatDeviceProfile.isLowPower`, detected from a
  `deviceMemory` reading of ≤4 GiB on a mobile device, trustworthy because the
 signal is capped downward but never inflated. Caps the starting budget at
 a tighter ceiling than the flagship one. Deliberately *not* keyed on
  `hardwareConcurrency`, which would get this backwards: the A51 it exists for
  is octa-core while an iPhone 15 Pro reports 6.

- **`estimateUnifiedWorkBufferBytes` / `WORK_BUFFER_BYTES_PER_SLOT`.** Every
  `THREE.StorageBufferAttribute` keeps its JS typed array alive for the
 renderer's lifetime, three's WebGPU backend has the
  `attribute.onUploadCallback()` that would release it commented out, so the
  unified work buffer costs its bytes twice (GPU plus a CPU mirror nothing ever
  reads back). `estimateSplatPoolBytes` prices the pool and knows nothing about
  it, leaving hosts sizing the unified path with roughly half the real figure.

- **Demo: `?hud=1`, an on-screen performance panel.** fps, mean and 1% low
  frame time, active splats against budget, resident chunks, SH bands, pixel
  ratio, backend, and the GPU compute-vs-render split. The existing rig was
  unreachable on the devices that need it: benchmark JSON goes to a `hidden`
  `<pre>` and `console.info`, and on Windows there is no Safari remote
 inspector for an iPhone at all.

- **Demo: `?gpuTimestamps=1` now works on its own.** It was gated on an active
  `?benchmarkSeconds=` run, which made the compute-vs-render split, the one
  measurement separating a sort-bound frame from a fill-bound one, unreachable
  during ordinary use.

- **Demo: adaptive pixel ratio now defaults on for mobile** (`?adaptiveDpr=0` to
  pin it off), a canvas resize is cheap and does not disturb streaming, unlike
  the budget.

  **In the default mobile configuration this changes nothing**, and the entry
  would be misleading without saying so: performance mode is also default-on
  there, the adaptive path is gated on `!perfMode.enabled`, and perf mode
  already pins the pixel ratio to 1, which is the adaptive helper's floor
  anyway. It takes effect only with performance mode off.

- **Dev server serves HTTPS on the LAN when mkcert certificates are present.**
  Testing on a phone needs more than `host: true`: WebGPU is gated on a secure
  context, so a plain `http://192.168.x.x` origin silently falls back to WebGL2
  and measures the wrong renderer. Guarded by `fs.existsSync`, so a clone
  without the certificates keeps plain HTTP on localhost.

- **Cross-mesh fetch prioritization: `ChunkFetchScheduler`, plus
  `StreamedSplatMeshOptions.fetchWeight` / `fetchScheduler` and
  `StreamedSplatMesh.setFetchWeight`.** `CameraBudgetGovernor` decides what each
  mesh may *draw*; nothing decided what they may *fetch*. Every mesh owns its
  own `ChunkLoader` and fetches toward its own in-flight cap, so a scene of
  thirteen streamed additional meshes issued up to ~100 concurrent equal-priority chunk
  requests and a mesh the camera was pointed at queued behind a dozen distant
  ones for bandwidth and connection slots. Spark has no such problem
  structurally: one global traversal orders every fetch want
  biggest-on-screen-first, so its network order *is* its visual priority.
  The scheduler is that ordering at whole-mesh granularity, shared by every
  mesh in a scene exactly as a `SplatPool` is, granting a bounded number of
  slots in proportion to the governor's own camera-projected weight, with a
  per-mesh floor so far meshes keep trickling their coarse coverage instead of
  stopping dead. It brokers *slots*, never fetches, so a future scene-level
  shared loader plugs in underneath unchanged. Hosts that supply neither option
  keep the previous behaviour exactly.
- **The page-table background sweep is gated on `fetchWeight`.** That sweep
  wants the *entire* capture, and ran regardless of budget or visibility, so
  every hidden and distant mesh was speculating about camera moves that had
  not happened, which is most of the traffic competing with the mesh actually
  being looked at. It now runs only for a mesh with weight. The trade is that
  re-focusing a mesh that went cold refetches rather than hitting a warm
  worker cache. Unset `fetchWeight` (the default) sweeps as before.

### Fixed

- **The page-table path now cancels chunk fetches it no longer wants.** The
  classic reader has always aborted fetches whose file backs no desired run;
  `reschedulePageTable` never did, so after a camera cut a `.rad` mesh kept
 paying for the old view until those requests happened to finish, on a shared
 pipe, at the expense of the new one. Sweep fetches are exempt (no frontier
 plan ever names them, so matching them against the desired set would abort
 every one of them on the next reschedule).

- **Bounded per-plan cost for the page-table frontier: `FrontierPager.update`
 takes `maxAppends`.** A hard camera cut used to arrive as one paging plan the
 host applied whole, 141ms of pool writes in a single tick, a visible freeze.
 The cap rewrites the requested frontier into an intermediate one: every
 resident kept except the few that must go to seat the admitted newcomers, plus
 the first `maxAppends` newcomers, with `truncated` telling the caller to
 reschedule. Capping appends alone would not bound the cost, because reaching a
 new frontier also *evicts* and every eviction can relocate a survivor
 (swap-remove), so evictions are paced against the appends, bounding
  `moves + appends` at `2 x maxAppends`; with slab headroom nothing is evicted
  and there are no moves at all. The cap is deliberately in the pager rather
  than in the traversal budget: the stalls are driven by churn, not growth, and
  a frontier that swaps membership at constant size defeats a budget ramp. Every
  intermediate frontier is a superset of the old and new sets' intersection, so
  no slot ever describes data the host did not write, and the traversal still
  runs at the full solved cut, only delivery is spread over frames, as Spark
  achieves with paced page uploads. Measured on a 13-mesh scene: worst plan
  141ms -> 37ms with the settled frontier unchanged. The plan message reports
  `converged: false` while the cap is holding it back.

- **The `.rad` page-table frontier now solves for the cut that spends its draw
 budget**, instead of refining to a fixed pixel target and stopping.
  `foveationTargetPx` is the *coarsest* cut worth drawing, not a budget: a mesh
  granted 4.6M splats whose 1px cut selected only 890k left ~80% of its budget
  unspent and rendered far softer than Spark at the same pose. The worker now
  carries a warm-started cut across reschedules (Spark's `lastPixelLimit`),
  refining below the target while budget remains and the frontier still has
  cached children, and coarsening when the budget clamps. One traversal per
  reschedule plus at most one extra when badly under, converging over a few
  frames, not the bisection that used to run the whole O(frontier) walk up to
  five times per reschedule. `traverseFrontier` reports `budgetClamped` and
  `refinable` so the solve can tell "the budget stopped me" from "nothing was
 above the cut", and the plan reports its `solvedLimit`.

- **A live screen-radius band: `SplatMesh.setScreenRadiusBand`** (protected), with
  `minSplatScreenRadius` / `maxSplatScreenRadius` now uniforms rather than graph
  constants. A foveated mesh scales the band with its solved cut, because the
  band spans one LOD level: refining the cut selects smaller splats, and a band
  left at the coarser setting culled exactly the detail the refinement bought.

- **Slab pages for the page-table frontier.** The frontier's slots are backed by
  fixed 65,536-splat pages (Spark's `pageSplats`, and the `.rad` chunk size)
  instead of one contiguous reservation, and are reserved for the mesh's *current*
  budget rather than its ceiling, growing and releasing as the governed budget
  moves. This is what lets several streamed meshes share one pool: a mesh no
  longer claims its whole ceiling as one block for the session. The final page
  takes only the remainder, since rounding it up would exceed a pool sized to the
  capacity rather than to a page multiple of it. New `FrontierPager.resize` and a
  `resize` worker message carry the change without touching the chunk cache, so
 growing or shrinking re-downloads nothing.

- **`SplatPool`, and `SplatMeshOptions.pool` to share one.** A mesh's storage -
 the data textures, their CPU backing and the row allocator, is now a separate
 object several meshes can draw from. Sharing replaces per-mesh ceilings with
 one envelope: rows go to whichever mesh needs them, so a mesh the camera is
 near can hold far more than an even split would allow while a distant one
 holds almost nothing, and none of them has to reserve a private ceiling up
 front. Pool memory is bounded by the pool, not by the number of meshes.

 The pool belongs to whoever constructed it: `SplatMesh.dispose` releases that
 mesh's rows and unregisters it, but only frees the textures of a pool the mesh
 allocated itself. Note the trade-off, when a shared pool fragments,
  `compact()` packs *every* tenant's rows and each rebuilds its draw state, so
  one mesh's churn stalls the others. (Meshes drawing from separate pools are
  unaffected, and nothing changes for a host that never passes `pool`.)

- **`StreamedSplatMesh.contentSplatCount`** and **`StreamedScene.contentSplatCount`.**
  The capture's real content size, when the format declares it (`.rad` reports
  its leaf count). Distinct from `maxResidentSplats`, which a *foveated* source
  reports as the requested budget because its pool holds a camera-directed
  resident set rather than the whole tree, so until now a host had no way to
  learn how big a `.rad` actually is. A host splitting one budget across several
  streamed meshes should clamp each share to this: a mesh cannot spend more than
  it contains, and budget handed past it is better given to a mesh that can use
  it.

### Fixed

- **Gather compute pipelines are compiled off the render frame.** WebGPU defers
  compiling a compute pipeline to its first dispatch, and a source's first
  `gather` runs inside `update`, so each newly added source paid its shader
 compile inside one render frame. Measured on a 13-mesh scene: a first
 dispatch took up to 2.0s while every later dispatch of the same pipeline took
 under 0.4ms, and the worst update frame was 2,022ms. `WorkBufferGather.warmUp`
 now compiles through `computeAsync` when the gather is created, best-effort
 and awaited by nobody, bringing the worst update frame to 194ms and the first
 dispatch to 1ms.

 Compiling requires actually dispatching, so `WorkBuffer` reserves
  `SCRATCH_SLOTS` past its drawable capacity for the warm-up to write into.
  Dispatching zero workgroups also compiles, but WebGPU warns about it once per
  source; writing into a *drawn* slot would be worse still, because `prepare`
  reuses a cached gather when a source's content and slice are unchanged, so the
  warm-up's output would not reliably be overwritten before the draw.

- **`RadLodSource` no longer re-walks its whole decoded prefix several times a
  frame.** Two independent causes, together 92% of all frame CPU on a 13-mesh
  scene (33.6ms mean per call, 1.1s worst). First, the frontier cache was keyed
  on the exact budget, but a camera-weighted governor rewrites that every frame
  as the camera drifts, a third of all calls missed while selecting the very
  same prefix depth. The cache now stores the budget *range* over which the
  chosen depth stays correct, which frontier counts rising monotonically with
  depth make exact. Second, the depth search rebuilt the runs at every level it
  rejected; per-depth counts are a pure function of the decoded prefix (and
  `discoveredDepth` is contiguous, so every chunk the walk reads is present), so
 they are memoized and only the winning depth builds runs. Measured: 33.6ms ->
 0.18ms per call during load, 26.2ms -> 0.08ms under camera churn, with update
 CPU falling from 102.7ms to 5.0ms mean and 14.9 to 50.4 FPS.

- **`substituteCoverage` no longer allocates a leaf bitmap per call.** It runs
 for every deferred group of every streamed mesh on every reschedule, ~800
 times a second on a multi-mesh scene, at a mean span of 60k leaves, so
 allocating and zeroing the bitmap each time discarded ~480 MB in ten seconds
 and made it the single most expensive function in the frame. The buffer is now
 a grow-only scratch, coverage is marked with `fill` over each overlap instead
 of a per-leaf loop, and the gap walk uses `indexOf` rather than stepping leaf
 by leaf. 0.17ms -> 0.05ms per call; update CPU mean 12.3ms -> 6.6ms and p95
 26.3ms -> 7.5ms.

- **A page-table mesh no longer allows itself 2 GiB of chunk cache regardless of
 what the host asked for.** The floor existed because a `.rad` frontier only
 refines into chunks resident *together*, so a cache far smaller than the working
 set thrashes and the view stays coarse, but as a flat `max(hostShare, 2 GiB)`
 it meant 13 additional meshes were each *allowed* 2 GiB against a 4 GiB tab heap, making
 the one number meant to prevent thrashing the largest memory risk in the viewer.
 It is now bounded by the capture's own decoded size, and never below the host's
 value.

- **A paging plan answered against a stale pager capacity is dropped rather than
 applied.** Because storage now grows and shrinks with the budget, a
  `reschedule` posted before a `resize` is answered from the old capacity; its
  slot numbers no longer describe the slab, so applying it wrote some splats
  nowhere and left those slots holding the previous frontier's data, a coarse
  node's data in a slot the frontier wanted fine, which renders as one enormous
  splat (~100× a leaf). Plans now carry the capacity they were built for.

- **`CameraBudgetGovernor` no longer suspends sources owned by a
  `UnifiedSplatRenderer`.** The unified renderer forces `visible = false` on
 every source it draws (to keep the regular scene pass from double-drawing
 them), which the governor read as "hidden member", weight 0, budget 1, so
 every unified-drawn streamed mesh froze at whatever detail was resident when
 the renderer attached. The governor now weighs members by the new
  `SplatMesh.effectiveVisibility` (the unified per-source visibility while one
  owns the draw, else `Object3D.visible`), which the picker already used
  internally for the same reason.

- **`estimateSplatPoolBytes` under-reported CPU backing by ~12 B/splat.** It
  counted the four backing arrays and the draw-order indices but omitted the
  active-list source index, the pool-slot map and the picker's pool-index
  template, and it ignored that `poolFloatTextures: 'float16'` keeps the
  half-encoded texture images *alongside* the float32 backing rather than
  instead of it. A float32 pool is 136 B/splat of capacity, not 124, and
  `'float16'` is now correctly reported as saving GPU bytes only, its total is
 unchanged, not 16 B/splat cheaper. Hosts sizing ceilings against a memory
 envelope were over-committing by ~10 %.

### Added

- **`SplatMesh.effectiveVisibility`.** The visibility that actually decides
 whether the mesh's splats reach the screen; see the fix above. Custom
  `CameraBudgetMember` implementations may expose it too, when present it
  wins over `visible`.

- **`CameraBudgetGovernor`.** Weights a shared splat budget by how large each
  mesh projects from the camera, so an additional mesh you approach takes budget off the
  distant ones instead of every mesh holding a fixed `total / N` share. Wraps
  `BudgetGovernor` (which stays a pure, camera-free allocation policy), measures
  `computeSplatBounds()` × `matrixWorld` so weighting is correct before a chunk
  has loaded, and throttles internally, call `update(camera)` once per frame.
  Per-member `priority` maps Spark's `lodScale` tiers (focused 2, adjacent 0.25,
  hidden 0), and `fixedWeight` opts a main scene out of camera weighting while it
  still shares the total. See
  [`docs/guide/multi-mesh-budgets.md`](docs/guide/multi-mesh-budgets.md).
- **`StreamedSplatMeshOptions.maxBudget`** and **`StreamedSplatMesh.maxBudget`.**
  Separates the ceiling `setBudget` may raise a mesh to (and the size its pool is
  allocated from) from the budget it starts at. Without it a governed mesh could
  only ever be *shrunk* below its construction budget, the pool is allocated
  once and never grows, which is why a hand-split additional-mesh pool stayed coarse near
  the camera however the budget was reallocated.
- **`StreamedSplatMeshOptions.lodScale`** and the matching mutable accessor.
  Spark's per-mesh `lodScale` for `.rad` `foveationMode: 'pagetable'`: scales the
  frontier cut (`pixel_scale × lodScale ≤ limit`) by posting `limit / lodScale`.
  No-op where there is no per-splat cut to scale.
- **`StreamedSplatMesh.drawBudget`.** The governed page-table draw target: what
  actually bounds the frontier's descent, as opposed to `budget`, the pool's
  allowance. `0` outside `pagetable` mode.
- **`estimateSplatPoolBytes`.** Prices a pool from its real allocations (pool
  textures, packed SH, sort buffers, CPU backing, capacity factor), so a
  `maxBudget` ceiling is a computation rather than a guess. Pools cost their
 ceilings whatever the shared budget is split to, so for several additional meshes the sum
 of the ceilings is what has to fit.
- **`BudgetGovernor.setWeights`.** Writes a batch of weights and reallocates
 once. A loop of `setWeight` reallocates per call, and each reallocation pushes
  `setBudget` to every member, forcing an LOD reschedule on all of them.
- **`webGpuPowerPreferenceOptions` / `supportsWebGpuPowerPreference`.** Host
  bootstrap helpers that omit WebGPU `powerPreference` on Windows, where Chrome
  ignores the option and logs a console warning
  ([crbug.com/369219127](https://crbug.com/369219127)). Demo, getting-started
  sample, and troubleshooting docs now use the helper; pass
  `...webGpuPowerPreferenceOptions()` into both `requestAdapter` and
  `WebGPURenderer`.

### Changed

- **`BudgetGovernor` member weights now accept `0`**, which *suspends* the
  member: it is excluded from the weighted split, held at a 1-splat floor (0 is
  not a legal budget), and releases its whole share. Spark's `lodScale: 0`
  hidden tier, without unregistering, so bringing it back is free. Previously
  `register`/`setWeight` threw `RangeError` for any weight `<= 0`; they now throw
 only for negative or non-finite weights. A suspended member's pool is *not*
 released (it was allocated at construction) and a streamed mesh keeps its
 pinned coarse shell, so it holds ≈0 of the budget rather than exactly 0.

- **The npm package is now `@voluma/vlam`**, not `vlam`, the bare name was too
 short and too close to existing packages to claim. Every import and subpath
 moves with it: `@voluma/vlam`, `@voluma/vlam/effects`, and
  `@voluma/vlam/formats/{rad,lcc,spz,splat,ksplat}`. Nothing to migrate, the
  bare `vlam` name was never published, so no release ever exposed it. The
  scope is published with `publishConfig.access: "public"`.

- **Vitest 3 → 4** (`vitest` and `@vitest/coverage-v8` at `^4.1.10`). Clears the
  last `npm audit` finding, a high-severity `brace-expansion` DoS reachable
  through `@vitest/coverage-v8 → test-exclude → glob → minimatch`, which had no
  fix on the Vitest 3 line. `npm audit` is now clean, including with `--omit=dev`
  (the published package has always been unaffected: its only dependency is the
  `three` peer). Dev-tooling only, no source, config or test changes were
 needed, all 781 tests and the coverage report are unchanged, and the dev
 dependency tree drops 47 packages.

- **GitHub is the project host** ([Voluma-ai/vlam](https://github.com/Voluma-ai/vlam)).
 Issues and pull requests are triaged there.
 [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs the build gates
 plus a `secrets` job against `.gitleaks.toml`. Issue and pull-request
 templates live under `.github/`. A tag-triggered
 [`release.yml`](.github/workflows/release.yml) publishes to npm with
 provenance. TypeDoc source links are pinned by `sourceLinkTemplate`.
 Docs, badges and package metadata updated throughout; no library or
 public-API change.

### Added

- WebXR stereo viewing across static, streamed and unified render paths:
 per-eye projection and viewport sizing, one cyclopean head sort, head-driven
 streaming LOD, session-matched WebGPU/WebGL setup through `xrSessionInit`,
 presentation-time splat budgeting through `resolveXrSplatBudget`, and
 headset framebuffer guidance through `recommendedXrFramebufferScale`.
 The demo preserves the exact desktop eye pose across entry/exit, aligns its
 rig against the first local-floor head pose, caps scenes mounted mid-session,
 and releases sessions whose renderer attachment fails. See
 [`docs/xr.md`](docs/xr.md).
- Research (demo-only, no API change): selection **volume estimation** -
  `≈ volume` on the `?separate=1` panel estimates how much of a selection is
  matter versus air. A capture is a hollow shell (3DGS reconstructs surfaces),
  so the estimate closes the shell on a voxel grid, occupancy from
  opacity-thresholded splats dilated by their covariance radius, plus collision
  triangles when the host has them, flood-fills air from the selection
  boundary, and reports a bracket (`massLower`–`massUpper`) with a `leaked`
  flag when the shell does not close, never one false-precision number. The
  analysis, error model, and honest accuracy expectations (~5–15% for closed
  well-scanned objects; unbounded for open shells without closing/collision)
  are in `docs/design/volume-estimation-notes.md`;
  the estimator lives in `src/demo/volume-estimate.ts` with quantitative tests
  against analytic shapes. Not a roadmap milestone, research toward a possible
  library API.
- Volume selection and separation (M16): select a region of a loaded cloud with
  a placed box, sphere or cylinder and split it into its own `SplatData`, so
  that part can be posed and animated independently of the rest. New on the
  main entry: `createSelectionVolume`, `selectInData`, `countInData`,
  `partitionSplatData` (+ `SelectionVolume`, `SelectionVolumeKind`,
  `SelectionVolumeOptions`, `SplatPartition`). `SelectionVolume` is a
  one-method interface (`containsPoint`), so custom shapes plug into the same
  functions. Selection is by splat **center**, which keeps the two halves an
  exact partition, `inside + outside` renders identically to the original
  until the part's transform moves. Non-uniform volume placement is exact (the
  test runs in the volume's unit space); a singular or non-finite placement
  throws rather than silently selecting everything. Fully decoded scenes only:
  a streamed mesh's resident set is a moving LOD, not ground truth. Docs:
  `docs/features/separation-notes.md`;
  demo `?separate=1`.
- `@voluma/vlam/formats/lcc` gains `partitionTriangleMesh` (+ `TriangleMeshPartition`):
  splits a collision `TriangleMeshData` by the same selection volume, so a
  separated region keeps its collision geometry. Any-vertex-inside, no
  clipping, so the halves tile the original exactly and winding is preserved;
  malformed meshes throw instead of yielding `NaN` positions. It lives on the
  format subpath, beside the collision loader it pairs with, rather than on the
  main entry.
- `@voluma/vlam/effects`: `SdfShape` gains `kind: 'cylinder'` (a Y-axis capped cylinder
  taking `radius` + full `height`), so the in-shader shape list can mirror all
  three selection volumes for a live highlight. The packed `kind` slot is now a
  3-valued index (`0` sphere · `1` box · `2` cylinder) rather than a boolean
  flag; sphere and box indices are unchanged.

- **Front-door documentation for public readers.** A README "Why VLAM! (and
  when not to)" section comparing the project honestly against SparkJS,
  gsplat.js, GaussianSplats3D, PlayCanvas SuperSplat/Engine and the three.js
  examples, including where those are stronger today (maturity, WebGL-first
  reach, ecosystems, authoring/training pipelines VLAM! deliberately lacks).
  A new [`docs/guide/troubleshooting.md`](docs/guide/troubleshooting.md)
  (symptom → cause → fix: colour space, WebGPU storage-buffer limits, the
  missing per-frame `update`, `206 Range` origins, the misleading
  `NotReadableError` over 2 GiB, duplicate `three` copies, WebGL2 unified /
 streamed-sort caveats, softness tuning, log silencing), linked from the
 guide reading order and README. A **browser & platform support matrix** in
 [`docs/capabilities.md`](docs/capabilities.md) separating device-verified
 rows (desktop Chromium WebGPU and the WebGL2 fallback audit, iPhone 15 Pro
 Safari WebGPU) from expected and explicitly unverified ones (Adreno
 flagship later, Firefox).
 README's "Migrating" section, which documented `0.0.17`/`0.0.18` migrations
 no external user can have consumed (the package has never been published),
 is now a pointer to this changelog. Documentation only, no library or
 public-API change.

- **`setVlamLogHandler(handler | null)`**: every diagnostic the library emits
 now routes through one replaceable hook, prefixed with `vlam:`. Pass a
 handler to forward VLAM! warnings into a host logger, `null` to silence
 them, or no argument to restore the console default. Worker scopes are
 excluded by design: they report failures as structured messages, not logs.
- Exported `SplatInputOptions` and `ChunkFileFormat` from the main entry -
 both are referenced by public loader signatures, so a host writing a wrapper
 can now name them. `RadChunkRangeRequest` is exported from
  `@voluma/vlam/formats/rad`, mirroring `LccChunkParams` on `@voluma/vlam/formats/lcc`.
- `@experimental` TSDoc on the surfaces that may change in a minor release
  (`UnifiedSplatRenderer`, `UnifiedSplatRendererOptions`, `UnifiedSourceView`,
  `SplatScene`, `sortStrategy: 'radix'`, and the `.rad` foveation options),
 plus an "API stability tiers" section in the README.
- First-class **non-uniform (per-axis) mesh scaling**: `mesh.scale.set(sx,
 sy, sz)`, including non-uniform scale in ancestors and unified per-source
 transforms, renders, sorts, picks, and answers spatial queries correctly
 end-to-end. Rendering was already linear-map exact (`Σ' = A·Σ·Aᵀ`) and is
 now covered by CPU contract tests; fixed the GPU sorter's depth
 quantization window (the exact modelView depth-row norm) and
  `queryNearest`/`queryHeight`, which now gather with a conservative
  `radius / min-axis-scale` and rank candidates by **world** distance.
 Animated scale is re-upload-free (matrix uniforms only; one gather dispatch
 per frame per moved unified source). Demo: `?scale=2,0.5,1`. See the
 "Non-uniform scale" section of `docs/capabilities.md` for the documented SH
 approximation under strong anisotropy.

- User guides under `docs/guide/` (getting started, loading, streaming & LOD,
 unified rendering, effects & modifiers, picking & queries) whose code
 samples are real TypeScript files in `docs/guide/samples/`, compile-verified
 against the source tree by `npm run docs:samples` (run in the `docs:check`
 CI job). README now links the guides and its quick-usage snippet is synced
 with the verified getting-started sample.

- Open-source polish: `SECURITY.md` (private disclosure via
 security@voluma.ai; parsing untrusted scene files is in scope), a generated
 TypeDoc API reference committed under `docs/api/` (`npm run docs:api`, kept
 fresh by the `docs-api` CI job), test coverage reporting
 (`npm run test:coverage`), a gzip bundle-size
 budget for `dist/index.js` (`scripts/check-bundle-size.mjs`, `bundle-size`
 CI job), and README CI/license badges. CI restructured into
 lint / typecheck / test / docs jobs plus a full demo+lib `build`.
 No library behavior changes.

- 0.2.0 API-freeze prep (E9): the main entry now exports `isAbortError`
 (documented in README "Errors", loaders already rejected with `AbortError`
 on cancel, but hosts had no supported way to classify it) and the
  `SplatUpdateOptions` type used by `SplatMesh.update` /
  `StreamedSplatMesh.update`. Public-entrypoint smoke tests
 (`src/lib/__tests__/public-api.test.ts`) import only the index, `effects`,
 and `formats/*` entry files so an accidental export removal fails CI.
  `UnifiedSplatPickResult.source` is now `readonly`. Docs: README "Migrating"
  section (format subpaths since 0.0.18, WebGPU-only unified path,
  `BudgetGovernor` adoption) and capability-matrix sections for
  `orientation: 'source'`, `srgbOutput`, and the
  `supportsUnifiedSplatRenderer` gate. No publish, no tag, no version bump.

- `UnifiedSplatRenderer.pick` (E6): one documented multi-source picking
 semantic, every visible registered source runs its own depth-tested pick
 pass, the hit nearest the camera wins, and the result identifies its source
 (`UnifiedSplatPickResult`). Hidden sources never hit, and a hit whose
 source was removed or hidden while its readback was in flight is dropped
 rather than misattributed. Documented in
  `docs/features/spatial-query-notes.md`.

- `ModifierSlots` (E5): named, ordered modifier slots for hosts stacking
  several effects (reveal + SDF + lighting + fog + opacity) on one mesh.
  Empty slots compile to nothing (no passthrough tax), `apply` hands the mesh
  a reference-stable compacted array so per-frame re-apply and uniform-only
  changes never rebuild the material or bump `graphRevision`, and only
  fill/clear/replace of a slot recompiles (exactly once). Contract documented
  in `docs/design/effects-hooks-notes.md` ("Multi-slot stacks") and pinned by
  `src/lib/__tests__/modifier-slots.test.ts`.
- `BudgetGovernor`: a shared splat-budget API that splits one total budget
 across multiple `StreamedSplatMesh` instances by priority weight (replacing
 the host-side "0.7 when additional meshes exist" hack), with cap-aware reallocation on
 register/unregister/weight changes, grow hysteresis against membership
 churn, and a `sum(member budgets) ≤ total` invariant. Applied through the
 public `setBudget` path, so flat-leaf LOD scheduling, the LCC2 octree cut,
 and the RAD page-table draw budget all follow the governed value.
- E2 stress/property tests for `UnifiedSplatRenderer` (main + N additional
 sources): random add/remove/hide/opacity/modifier/transform churn with a
 shadow model of the shared work buffer asserting slice completeness, no
 double-draw indices, capacity accounting, and gather-cache freshness; plus
 an explicit guarantee that `setDepthOfField` never triggers a gather
 rebuild.

- WebGPU host helpers (`recommendedWebGpuRequiredLimits`,
  `estimateLargestStorageBufferBytes`) and an early
  `UnifiedSplatRenderer` check when a work buffer would exceed
  `device.limits.maxStorageBufferBindingSize` (default 128 MiB).
- Opt-in float16 pool textures (`SplatMeshOptions.poolFloatTextures: 'float16'`)
  for `centers` / `covarianceA` (~16 B/splat GPU savings); `covarianceB` stays
  float32 for integer IDs. Demo: `?poolFloat=float16`.
- Adaptive pixel-ratio policy (`suggestAdaptivePixelRatio`) with demo wiring
  via `?adaptiveDpr=1` (defaults unchanged).

### Removed

- Dead internal test scaffolding: the unused `WorkBufferProbe`, obsolete RAD
  selection helpers, and the no-op `radExpansionScale` option. The supported
  RAD page-table, frontier and band paths are unchanged.

### Fixed (unreleased)

- **`.rad` LOD-cut node size now matches Spark's authored size**: Spark's
  `encode_lod_tree` writes the traversal size as
  `2 · (max(α,1)·4 − 3) · avg(scale)` (factor up to 5 at α=2), but
  `radNodeSize` recomputed it with the *rendered-covariance* expansion curve
  `1 + 0.7·(4α−4)` (factor ≤ 3.8). Merged nodes therefore looked 24–32%
  smaller to the cut than to Spark's, the descent stopped ~one LOD level
  early, and large-scale scenes rendered coarser (streaky anisotropic merged
  nodes) than Spark at the identical limit and budget. Verified live against
  SparkJS on the same capture: the corrected cut selects more, finer nodes
  and the far field regains Spark-like darks instead of haze.

### Changed

- **`DEFAULT_FOVEATION_TARGET_PX` is now `1` (was `4`)**: Spark parity for the
  `.rad` LOD cut. Both renderers compute the same limit
 (`targetPx · 2·tan(fovY/2) / renderHeight`), but Spark's `lodRenderScale`
 defaults to 1 px while VLAM stopped refining at 4 px, i.e. about two LOD
 levels early on every ray whose descent did not reach leaves. Small scenes hid
 this (leaves are reached anyway from close range); large-scale captures -
 landscapes and drone scans, lost detail far sooner than Spark, and because
 the streaming `touched` set is derived from the same cut, the finer chunks
 were never even fetched. Detail is now bounded by the draw budget, as
 designed. Raise `foveationTargetPx` to trade sharpness for fill rate.
- **The `?separate=1` demo places its selection volume with an interactive
 transform gizmo** instead of four range sliders. Move, rotate and scale modes
 switch from the panel; the placement survives a shape switch and a restore.
 The gizmo's per-axis scale is baked into the volume's `transform` with unit
 dimensions, so a squashed sphere now selects a true **ellipsoid** and a
 squashed cylinder an elliptical one, exact for the CPU selection, the
 wireframe and `analyticSelectionVolume` alike. Only the in-shader tint preview
 approximates there (`SdfShape` has no ellipsoid mode), collapsing a sphere and
 a cylinder's cross-section to a volume-preserving radius while a box stays
 exact per-axis; the frame math and its exactness boundary are unit-tested in
  `src/demo/selection-transform.ts`. Because the dimensions are now compile-time
  constants, the library's positive-dimension rejection is unreachable from this
  path by construction. Adds `@voluma/three-transform-gizmo` as a **demo-only**
  devDependency, nothing under `src/lib/` imports it and the published bundle
  is byte-identical.
- **Effects now see a `SplatScene` source where it visually is** (M16). The
  per-source placement matrix is applied by the material graph *before* the
  modifier stack instead of as the stack's first modifier, so `ctx.localCenter`
  is the splat's placed mesh-local position and `ctx.worldCenter` /
  `ctx.viewCenter` / `ctx.normal` follow it. Practical effect: an `sdfEffects`
 shape overlapping two sources paints one continuous shape rather than two
 disjoint patches, a `revealPreset` dissolve sweeps a moved part in step with
 whatever it now sits beside, `lightingPreset` relights a source as it
 rotates, and depth of field racks focus through a part at its real depth.
  `SplatContext` gains **`sourceCenter`**, the pre-placement position in the
  source's own data frame, and **`sourceToLocal`**, its linear transform to
  mesh-local space, for effects that should travel *with* a moved source; both
  are identity equivalents on a plain `SplatMesh`.
  `SplatScene.computeSplatBounds()` now reports the sources at their current
 placement (previously the pool's unplaced box), which is the frame to place
 shapes in. A plain `SplatMesh` / `StreamedSplatMesh` and the
  `UnifiedSplatRenderer` gather path are unaffected, their source matrix is
  the Object3D `matrixWorld`, still applied after the stack. Two latent bugs go
  with it: a host modifier that wrote `offset` used to collapse every source
  back to pool-local space, while one that wrote `rotation` lost the placement
  covariance transform (the fold replaces those fields rather than accumulating
  them), and `depthOfFieldPreset` measured an unplaced depth.
  Migration: a modifier authored against the old pool-local coordinates reads
  `ctx.sourceCenter` instead of `ctx.localCenter`, then maps source-frame
 displacements through `ctx.sourceToLocal` (or conjugates source-frame
 rotations by it). Demo: separate a region under
  `?separate=1` and switch effects in the picker. Docs:
  `docs/features/separation-notes.md`,
  `docs/design/effects-hooks-notes.md`.
- `UnifiedSplatRenderer.addSource` rejects a `SplatScene` (both `@experimental`).
  A scene is already a unified pool with its own global sort, and the gather
  pass resolves only one matrix per source, so nesting one drew every inner
  source at its pool-local position, silently, and with the zero-modifier
  gather cache free to reuse the wrong result. Add the scene's sources
  individually, or draw the scene directly.
- The demo prefers a goose committed under `assets/` (Vite serves that
  directory at the site root), so a fresh clone renders a scene with no network
  at all; a checkout without the asset still falls back to the hosted copy
  through the `/remote` proxy. `?scene=` and drag-and-drop are unaffected.
- Credited World Labs' Spark `.rad` / `.radc` format in the README attribution
  list, which named every other format's reference but that one.
- **Docs for outside contributors.** The architecture tour, non-negotiables,
  domain gotchas and verification workflow now live in a human-facing
  `docs/architecture.md`; `AGENTS.md` is a thin pointer for agent tooling.
 README and `CONTRIBUTING.md` point contributors at the new guide. Removed
 the internal agent work queue and an internal branch-review note; the
 remaining `docs/history/**` diaries are unchanged.
- The published `dist/` no longer ships declarations for modules with no
 public entry: declaration emit follows the public entry graph, and the
 worker scripts' message types moved into dedicated `*-worker-protocol.ts`
 modules so the workers themselves stay out of the type graph. The dev-only
  `work-buffer-probe`, `load-worker`, `sort-worker` and `frontier-worker`
  declarations are gone.
- `stripInternal` is on, so `@internal` members (e.g. `SdfEffect._uniforms`)
  no longer appear in the shipped `.d.ts`.
- `declarationMap` is off: the maps pointed into `src/`, which the package
  never ships, so every one was a dead link. JS source maps stay (they embed
  `sourcesContent` and are self-contained), recorded as a deliberate choice
 in `vite.config.lib.ts`.
- Narrowed the documented error contract: the `SplatLoadError`-or-`AbortError`
 guarantee covers the worker-mediated loaders (`loadScene`, `loadSceneFile`,
  `ChunkLoader`, `StreamedSplatMesh`); direct `parseSog` / `parseSogDirectory`
  / `parseSplatPly` calls throw plain `Error` on malformed input. README and
  `docs/guide/loading-scenes.md` updated to match.

- Performance: `UnifiedSplatRenderer` now gates its whole-buffer re-sort the
 same way standalone `SplatMesh` does (skip when the camera is effectively
 stationary and the gathered content is unchanged; any regather or layout
 change still forces a sort, DoF changes never do), and hot per-frame paths
 allocate far less, cached `getUnifiedSourceView` objects and world-bounds
 spheres, persistent prepare/layout scratch in the unified renderer, reused
 sort-worker scratch arrays, in-place LOD-scheduler priority ordering, a
 running streamed-cache byte total, listener-gated streamed performance-event
 snapshots, and removed redundant `Blob` input copies in the SOG parser.
- Uniform loading-error contract across the pipeline: every public loader -
  `loadScene`, `loadSceneFile`, `ChunkLoader.load`/`loadFile`,
  `StreamedSplatMesh.load`/`loadLocal`, now rejects only with
  `SplatLoadError` or an `AbortError`, and the JSDoc documents that contract.
  Streamed manifest failures (HTTP errors, network `TypeError`s, malformed
  manifests, dropped folders without a manifest) are wrapped with the right
  `phase` (`'resolve' | 'manifest' | 'fetch'`); an unknown file extension is a
  `SplatLoadError` (phase `'resolve'`, not retryable) instead of a plain
  `Error`.
- `StreamedSplatMesh.load` now accepts `string | URL` manifest input plus
  `signal` and `baseUrl` options; relative manifest URLs resolve through
  `resolveSplatUrl` (no crash in location-less environments), aborting rejects
 with `AbortError`, and a mesh partially built when the signal fires is
 disposed rather than leaked.
- New exports from the main entry: `UnifiedSourceView` (with `SplatShInputs`
 and `Vec3Uniform`) for embedders building custom passes over
  `SplatMesh.getUnifiedSourceView`, the `SplatSourceFormat` union (now the
  type of `SplatData.sourceFormat`), `MAX_SH_BANDS`, `MAX_SOURCES`,
  `DEFAULT_FOVEATION_TARGET_PX`, `DEFAULT_FOVEATION_DRAW_BUDGET`, and
  `resolveSplatPerformanceProfile`.
- `SplatMesh` gains a `performanceProfile` getter matching
  `setPerformanceProfile`; the mutator convention (property for plain state, a
  `setX` method where the write has behavior) is documented on the setter.
- `SplatScene` bad-id semantics documented as a triad: `setSourceTransform`
  throws, `getSourceTransform` returns `undefined`.
- Docs: `foveationMode` JSDoc now covers `'pagetable'` (the `.rad` streaming
  default); the `@voluma/vlam/effects` module header lists `depthOfFieldPreset` and
  its relationship to `SplatMesh.setDepthOfField`.
- **Breaking** (unpublished package, no compat shims):
  - `parseSog(buffer, signal?)` → `parseSog(buffer, { signal })`, matching
    `parseSogDirectory`'s options object.
 - `SplatScene.removeSource` returns `boolean` (`false` when the id was not
 live) instead of `void`.
 - `StreamedSplatMesh.load`/`loadLocal` and `splatFormatForExtension` throw
    `SplatLoadError` where they previously threw plain `Error`s.
- Tests (E11): property-based sorter permutation tests
  (`sorter-properties.test.ts`), seeded randomized rounds assert exact
  permutation and within-one-bucket depth monotonicity for the counting-path
  pipeline (CPU replay with shuffled scatter to model the unstable parallel
  `atomicAdd`), stable exactness for the CPU worker radix path under streamed
 active-list churn, and edge cases (empty, single, all-tied, out-of-bounds,
 non-finite, extreme depth ranges). No violations found; no behavior change.
- Docs (E10 / ROADMAP L3): work-buffer compaction for modifier-hidden splats
 is rejected with an evidence note in the M15 design doc, the hidden set is
 GPU-only (modifier stacks fold in the gather pass), so compaction would need
 a per-frame count readback before the CPU-sized sort dispatch and would
 break stable per-source slices; drawable-flag collapse (`center.w`, clipped
 in the draw material) stays the permanent mechanism. No behavior change.

- Roadmap and docs reconciled: active [`ROADMAP.md`](ROADMAP.md) is an execution
 queue; milestone evidence lives in `docs/roadmap-history.md`;
 canonical support matrix in [`docs/capabilities.md`](docs/capabilities.md).
- `docs/` reorganized into `formats/`, `design/`, `features/`, `history/`, and
  `archive/` with navigation in [`docs/README.md`](docs/README.md); slim ROADMAP
  links to detail docs.
- Documentation consistency check: `npm run docs:check` (also a CI job).

### Fixed

- The `?separate=1` panel now actually hides for a streamed scene. Its
  `display: flex` rule outranked the UA `[hidden]` rule, so `panel.hidden` was a
 no-op; the selection wireframe stayed on screen too, since it lives in the 3D
 scene rather than the panel.
- `≈ volume` in the separation demo estimated against the wrong frame after a
 separation, where the on-screen mesh is a `SplatScene` at identity but the data
 frame is the placement. It now uses the same matrix as the count and the
 partition.
- Demo FPS stats now stay above the measured effects/paint controls and other
 overlapping bottom chrome as those controls wrap on narrow viewports.
- **Zooming out of a large `.rad` left everything outside the old view black for
 seconds, then painted the whole scene at once.** Four divergences from Spark's
  `new_traverse_lod_trees`, together: the page-table traversal **frustum-culled**
  off-screen subtrees, so the slab held no data at all for them and a widened
  frustum had nothing to draw (Spark instead *foveates*, full detail inside
  `coneFov0`, ramping to `coneFoveate` at `coneFov` and `behindFoveate` behind -
 so off-cone geometry is coarse, never absent); the draw budget was enforced by
 re-running the whole O(frontier) traversal up to five times per reschedule and
 could still overshoot, leaving `FrontierPager` to silently drop part of the
 selection (it is now checked before each descent, so one pass is always
 complete and always in budget); the file-order background sweep saturated every
 fetch slot, so the frontier's own `touched` requests were dropped on every tick
 and the capture downloaded coarse→fine while the region on screen waited (they
 now go first, and the sweep keeps three slots free and stops once the worker
 cache is full); and per-chunk `parent_size` work ran on the main thread for
 every chunk despite being a GPU-cut input this mode never reads, keeping one
 live object per internal node, tens of millions on an 800-chunk capture.
 Also: chunk 0 is handed straight to the worker (`StreamedScene.bootstrapChunk`)
 instead of being refetched, so the tree roots exist before the first traversal
 rather than after a redundant round trip; and paging plans write *runs* of
 consecutive slots instead of one `overwriteRangeData` call per moved splat.
 New `?coneFov0=`, `?coneFov=`, `?coneFoveate=`, `?behindFoveate=` demo knobs
 and a `frontierFoveation` mesh option tune the ramp. `residentChunkCount` now
 reports the worker's chunk count in page-table mode instead of a constant 0.
- **Large `.rad` LOD captures failed to load at all.** The parser-hardening
 pass capped the `RAD0` header's `count` at the renderer's 2²⁴ ceiling, but
 that field is the whole LOD-**tree** node total (53,469,952 for a 37M-leaf
 capture), and `parseRadHeaderMeta` is the streamed reader's entry point, so
 every capture the streaming path exists for was rejected before its first
 chunk was fetched (`SplatLoadError: RAD header declares … above the supported
 maximum of 16777216`). The ceiling now applies in `parseRad` (one-shot), the
 only place a whole file becomes a single pool texture; the header is instead
 bounded structurally against its own chunk table (`count ≤ chunkSize ×
 chunks.length`, with `chunkSize` validated), which caps hostile metadata more
 tightly than the flat number did. Per-chunk count and column-bytes checks are
 unchanged.
- **Loader error contract.** `ChunkLoader`'s worker-level failure handler
 rejected pending loads with a bare `Error`, contradicting the documented
 "`SplatLoadError` or `AbortError` only" guarantee of `loadScene`,
  `loadSceneFile` and `ChunkLoader`. A Content-Security-Policy that blocks
  `blob:` workers hits this in real deployments. It now rejects current and
 later loads with a `SplatLoadError` carrying `phase: 'worker'` and
  `retryable: false`, keeping the `ErrorEvent`'s message where the browser
  supplies one.
- `createLocalDataset` (public) threw a bare `Error` for its two user-facing
  failures (no manifest / more than one manifest); both are now
  `SplatLoadError` with `phase: 'manifest'`. `StreamedSplatMesh.loadLocal`
 passes them through unchanged rather than re-wrapping.

- Input robustness against hostile or corrupt scene files and manifests:
 untrusted splat counts, byte ranges, palette labels, bucket layouts, ZIP
 offsets and streamed-SOG manifest fields are now bounds-checked before they
 size allocations or drive reads (RAD, SPZ, SOG/ZIP, KSPLAT, SPLAT, mesh-PLY,
 PLY headers, LOD manifests, pool row release, HTTP size probing), a legacy
 SPZ gzip expansion cap blocks decompression bombs, deep manifest trees no
 longer overflow the call stack, and `floatToHalf` now truly rounds ties to
 nearest even.

- Dispose lifetimes (E8): `dispose()` is now idempotent on `SplatMesh`,
  `StreamedSplatMesh`, `UnifiedSplatRenderer` and every sorter (no throws or
  double-frees on a second call, or when a render loop outlives the mesh by a
  frame). Real leaks fixed: the mesh's `sourceIndex` storage buffer and the
  unified renderer's work-buffer/source-index/draw-order storage buffers
  (~72 B per work slot) were never released on dispose; a CPU sort-worker
  order or a decoded chunk arriving after dispose no longer flags a
  post-dispose GPU upload or repopulates the cleared cache. Scene swaps in a
  long-lived renderer now terminate every worker they spawned.

- RAD pagetable frontier invariants (E7, ROADMAP L4): the draw-budget limit
  search (`searchLimitWithinBudget`, shared by the frontier worker and
  `selectFrontierWithinBudget`) no longer refines into an over-budget cut and
 reaches a per-frame fixed point for a static camera, the old grow/shrink
 loop could end a frame on the over-budget side of a cycle and hold the drawn
 count above `foveationDrawBudget` indefinitely. `traverseFrontier` and
  `computeTouchedChunks` now handle a child range that straddles a chunk
  boundary: descent requires *every* spanned chunk resident (previously the
  uncached tail children were silently dropped, a coverage hole), and every
  missing spanned chunk is recorded as touched. Property tests cover budget
  convergence/re-convergence, selected-cut leaf coverage (exactly one
  ancestor-or-self per leaf, full and partial cache), pager plan minimality,
  and slab-apply atomicity.

- Pick dispose safety (E6): disposing a mesh while a pick's GPU readback is
  in flight now resolves that pick as a clean `null` miss even when the
  teardown makes the readback reject, instead of surfacing the rejection.
  Empty-pool, mid-stream-residency, transformed-ancestor and
  `orientation: 'source'` pick/query behavior is pinned by new streamed and
 unified test suites.

- WebGL2 streamed sort flicker (ROADMAP L5, logic-level): active-list
 mutations no longer patch identity values into a CPU-worker depth
 permutation (which drew removed splats and dropped live ones until the next
 worker order), partially activated page-table slabs (`activePrefix`, RAD)
 now sort and rebuild only their used prefix, a content swap under a
 stationary camera now forces a WebGL2 re-sort, and an applied worker order
 registers a full-buffer update range so pending narrow ranges cannot clip
 its upload. Deterministic race reproductions in
  `worker-sorter.races.test.ts`; visual confirmation in a browser still
  pending.

- `UnifiedSplatRenderer` no longer dispatches zero-splat gathers for empty
  sources (e.g. a streamed additional mesh before its first chunk lands), and a
  modifier stack that throws while its gather pipeline rebuilds no longer
  leaves the source pointing at a disposed pipeline, the old gather survives
  and the rebuild retries on the next update.

- `ChunkLoader` now rejects a cancelled load immediately on abort instead of
  waiting for the worker's acknowledgement: a decode that finished before the
  worker saw the cancel can no longer resolve after abort, and progress
  callbacks stop at the abort. `StreamedSplatMesh` drops chunk results that
  resolve after `dispose()` (no cache repopulation or posts to a terminated
  frontier worker) and recognizes non-`DOMException` abort errors from
  `ChunkLoader.dispose`.

- Unnecessary TypeScript assertions that failed
  `@typescript-eslint/no-unnecessary-type-assertion` (unified harness/tests,
  compute sorter, work-buffer probe).

## [0.0.18]: 2026-07-20

### Changed

- **Format parsers moved to subpaths** (`@voluma/vlam/formats/rad`, `@voluma/vlam/formats/lcc`,
  `@voluma/vlam/formats/spz`, `@voluma/vlam/formats/splat`, `@voluma/vlam/formats/ksplat`). The main
  `@voluma/vlam` entry keeps the core renderer, `loadScene` / `StreamedSplatMesh`, and
  canonical SOG/PLY parsers. Direct decode of Spark `.rad`, XGRIDS LCC/LCC2
  helpers, and `.spz`/`.splat`/`.ksplat` must import the matching subpath.
  `loadScene` / `StreamedSplatMesh.load` still accept those formats without a
 subpath import, the library dynamic-imports format code on demand (frontier
 worker only for `.rad` pagetable).
- Experimental `sortStrategy: 'radix'` lazy-loads the radix sorter module.
- Format implementation files live under `src/lib/formats/<name>/` (internal
 layout only; public import paths unchanged).

## [0.0.17]: 2026-07-20

### Fixed

- **`UnifiedSplatRenderer` gather cache.** Skip-regather now requires the same
 source to have owned the same work-buffer offset/count in the previous prepared
 layout. Hide/show, priority eviction, and leading-source removal no longer
 reuse overwritten slices.

### Added

- **`supportsUnifiedSplatRenderer(renderer)`**: WebGPU backend gate for
 heterogeneous unified rendering. WebGL2 keeps standalone `SplatMesh` / static
  `SplatScene`.
- **`UnifiedSplatRenderer.capacity`**: read-only fixed work-buffer capacity so
  hosts can retain a renderer until sources outgrow it.
- **Drawable flag for modifier-hidden splats**: gather writes drawable into
  center.w; the draw material clips non-drawable entries. Slots stay in the
  sort range (no work-buffer compaction yet). Alpha-zero remains a secondary
  guard.

### Changed

- Last-source removal resets shared `maxStdDev` / `antialias` constraints so a
  differently configured set can be registered again.
- `dispose()` is idempotent; post-dispose `update` / `renderView` are no-ops;
  mutating APIs throw. Source visibility and unified picking restore exactly once.
- The unified mesh forces identity with `matrixAutoUpdate = false`.

## [0.0.9] – [0.0.16]: 2026-07-16 – 2026-07-20 · untagged development

Internal bumps **without git tags**. Highlights already in tree at `0.0.18`
(see also `docs/roadmap-history.md`):

### Added

- Multi-view rendering (`SplatMesh.renderView`, M10); depth-of-field preset (M13);
  CPU spatial queries (M9); `.rad` / `.radc` streaming + SH + blob cull +
  pagetable foveation (M14); streamed SOG shN via `shBands` (M11); `.lcc2`
  environment tile (M12); LCC (`.lcc`, v3–v5) streaming + packed SH; local folder drops
  (`StreamedSplatMesh.loadLocal`); collision mesh plumbing for `.lcc2`;
  mip-splatting antialias flag; device texture-size guard; demo pick + failure UX;
  `SplatScene` + `UnifiedSplatRenderer` (M15).

### Fixed

- `.rad` multi-band SH scramble / per-chunk range; LCC budget gaps; LCC
 environment SH "flashlight"; load-progress throttle; band-3 SH basis; silent
 streamed chunk failures.

### Verified

- WebGL2 fallback audit (M4.1); iPhone 15 Pro Safari WebGPU (M4.2 core).

## [0.0.8]: 2026-07-16

### Added

- Additional format parsers: `.spz` (Niantic), `.ksplat` (GaussianSplats3D),
 and the common `.splat`, all decoding to the shared `SplatData`.
- Structured loading errors: `SplatLoadError` with a load `phase`, HTTP status,
 and a `retryable` flag, surfaced through the loader and worker.
- `SplatMeshOptions`: `sortStrategy` (`counting` | `radix`),
  `performanceProfile` (`quality` | `smooth`), and a configurable sort interval.
- `StreamedSplatMesh.setBudget` to adjust the LOD budget at runtime, plus
  staged (region-atomic) LOD swaps.

## [0.0.1] – [0.0.7]: 2026-07-15 – 2026-07-16 · initial development

The foundational releases, developed rapidly over two days. Highlights:

### Added

- **WebGPU-first renderer** on three.js `WebGPURenderer` + TSL, with automatic
  WebGL2 fallback from one shader graph. EWA splatting (±3σ quads,
  `exp(-4.5·|q|²)` falloff), premultiplied-alpha blending.
- **GPU depth sorting**: a portable 6-pass compute counting sort (2²² buckets)
 on WebGPU; a CPU worker sort on WebGL2. Only the index buffer is rewritten.
- **Formats:** SOG v2 (palette-compressed shN, bands 1–3) and standard 3DGS PLY,
 loaded and decoded off the main thread.
- **LOD streaming** (`StreamedSplatMesh`) with a per-device splat budget:
 coarse-first, distance-driven refinement, region-atomic swaps; Streamed SOG
 (`lod-meta.json`) and XGRIDS `.lcc2` through one pipeline.
- **Effect hooks** (`M7`): the `SplatModifier` contract; per-splat channels with
 streamed persistence; the tree-shakeable `@voluma/vlam/effects` module
 (`sdfEffects`, `lightingPreset`, `revealPreset`).
- **GPU picking** (`M8`): `SplatMesh.pick(ndc, camera, renderer)`: asynchronous
 one-pixel depth pick returning a world-space center-plane hit.

[Unreleased]: https://github.com/Voluma-ai/vlam/compare/v1.1.0...main
[1.1.0]: https://github.com/Voluma-ai/vlam/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/Voluma-ai/vlam/compare/v0.14.0...v1.0.0
[0.14.0]: https://github.com/Voluma-ai/vlam/compare/v0.13.6...v0.14.0
[0.13.6]: https://github.com/Voluma-ai/vlam/compare/v0.13.5...v0.13.6
[0.13.5]: https://github.com/Voluma-ai/vlam/compare/v0.13.4...v0.13.5
[0.13.4]: https://github.com/Voluma-ai/vlam/compare/v0.13.3...v0.13.4
[0.13.3]: https://github.com/Voluma-ai/vlam/compare/v0.13.2...v0.13.3
[0.13.2]: https://github.com/Voluma-ai/vlam/compare/v0.13.1...v0.13.2
[0.13.1]: https://github.com/Voluma-ai/vlam/compare/v0.13.0...v0.13.1
[0.13.0]: https://github.com/Voluma-ai/vlam/compare/v0.12.3...v0.13.0
[0.12.3]: https://github.com/Voluma-ai/vlam/compare/v0.12.2...v0.12.3
[0.12.2]: https://github.com/Voluma-ai/vlam/compare/v0.12.1...v0.12.2
[0.12.1]: https://github.com/Voluma-ai/vlam/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/Voluma-ai/vlam/compare/v0.11.5...v0.12.0
[0.11.5]: https://github.com/Voluma-ai/vlam/compare/v0.11.4...v0.11.5
[0.11.4]: https://github.com/Voluma-ai/vlam/compare/v0.11.3...v0.11.4
[0.11.3]: https://github.com/Voluma-ai/vlam/compare/v0.11.2...v0.11.3
[0.11.2]: https://github.com/Voluma-ai/vlam/compare/v0.11.1...v0.11.2
[0.11.1]: https://github.com/Voluma-ai/vlam/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/Voluma-ai/vlam/compare/v0.10.4...v0.11.0
[0.0.18]: https://github.com/Voluma-ai/vlam/commits/main
[0.0.17]: https://github.com/Voluma-ai/vlam/commits/main
[0.0.8]: https://github.com/Voluma-ai/vlam/commits/main
