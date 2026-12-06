import {
  MAX_SH_BANDS,
  resolveSplatPerformanceProfile,
  resolveProjectedContributionCulls,
  type ProjectedFilterProfile,
  type SplatChannelOptions,
  type SplatChannelType,
  type SplatHeightResult,
  type SplatMeshOptions,
  type SplatNearestResult,
  type SplatPerformanceProfile,
  type SplatPickOptions,
  type SplatPickResult,
  type SplatRayResult,
  type SplatRange,
  type SplatSortStrategy,
  type SplatSortMetric,
  type SplatStorageMode,
  type SplatUpdateOptions,
  type UnifiedSourceView,
  resolveSplatFoveationMode,
  splatMeshSourceLabel,
  type SplatFoveationMode,
} from './splat-mesh-types';
export * from './splat-mesh-types';
import * as THREE from 'three/webgpu';
import type { WebGLRenderer } from 'three';
import { mat3, textureLoad, uniform, vec3 } from 'three/tsl';
import type { SplatData } from './splat-data';
import { experiments } from '../internal/experiments';
import { splatCenterUploadData, writeSplatColors } from './splat-center-storage';
import { type SplatOrientation, yUpTransformForFormat } from './orientation';
import type { SplatModifier } from './splat-modifier';
import type { SplatSortCenterAdapter, SplatSorter } from './sorter';
import { foldSplatModifierStack } from './splat-modifier-stack';
import {
  ComputeSorter,
  releaseRendererAttributes,
  type PerSourceSortTransform,
} from './compute-sorter';
import { WorkerSorter, type WorkerSortSnapshot } from './worker-sorter';
import { WebGpuSortScheduler, validateSortIntervalMs } from './sort-scheduler';
import { classifySplatGpuClass, detectSplatDeviceProfile } from './splat-budget';
import { encodeFloat32ToHalf } from './half-float';
import { createActiveIndexAttribute, SplatPicker } from './splat-mesh-picking';
import { clampDepthOfFieldSettings, type DepthOfFieldSettings } from './depth-of-field';
import {
  applySplatMaterialGraph,
  shCoefficientCount,
  vec3Uniform,
  type SplatMaterialBuildInputs,
  type SplatMaterialTextures,
  type SplatShInputs,
  type Vec3Uniform,
  type DisplayColorModifier,
} from './splat-mesh-material';
import {
  neutralShWord as neutralShWordFor,
  packedRangesEqual,
  createShRequantizationLookup,
  type ShRequantizationLookup,
  type ShRange,
} from './sh-pack';
import { UniformGrid } from './splat-query';
import { resolveXrView } from './xr-view';
import { cameraVisibleSortRange } from './splat-sort-bounds';
import { updateSplatFrustumMargin } from './splat-frustum';
import {
  SPLAT_DATA_TEXTURE_WIDTH,
  SplatPool,
  addMergedUpdateRange,
  allocateRowSpan,
  createDataTexture,
  deviceMaxTextureSize,
  releaseRowSpan,
  resizeDataTexture,
  type SplatPoolBacking,
  type SplatPoolRange,
  type SplatPoolTenant,
} from './splat-mesh-pool';
import { warn } from './logging';
import { radialSortState } from './splat-sort-bounds';
import type { ShComputeCache } from './sh-compute-cache';
import { StorageMirrorReleaser } from './storage-attribute-mirror';
import { dataTexturesUploaded, releaseDataTextureMirrors } from './data-texture-mirror';
import { assertStorageBufferFitsDevice } from './webgpu-limits';
import {
  takeSplatBudgetLink,
  type SplatBudgetLink,
  type SplatBudgetTenant,
} from './splat-budget-link';
import {
  assertSplatSortStrategy,
  isAutomaticProjectionStrategy,
  isComputeProjectionStrategy,
  type AutomaticProjectionPolicyInput,
  type ProjectedSplatPipeline,
} from './strategy-types';

interface UploadRowSpan {
  readonly start: number;
  readonly count: number;
}

/** Keep sparse active-list uploads cheap without creating thousands of writes. */
const MAX_ACTIVE_LIST_UPDATE_RANGES = 64;
const MAX_ACTIVE_LIST_UPDATE_BYTES = 256 * 1024;

function mergeActiveListRanges(ranges: readonly UploadRowSpan[]): UploadRowSpan[] {
  const sorted = ranges
    .filter((range) => range.count > 0)
    .map((range) => ({ start: range.start, count: range.count }))
    .sort((a, b) => a.start - b.start);
  const merged: UploadRowSpan[] = [];
  for (const range of sorted) {
    const last = merged.at(-1);
    if (last && range.start <= last.start + last.count) {
      merged[merged.length - 1] = {
        start: last.start,
        count: Math.max(last.count, range.start + range.count - last.start),
      };
    } else {
      merged.push(range);
    }
  }
  return merged;
}

function activeListChangedRanges(
  current: Uint32Array,
  next: Uint32Array,
  previousCount: number,
): UploadRowSpan[] {
  const ranges: UploadRowSpan[] = [];
  let changedStart = -1;
  const flush = (end: number) => {
    if (changedStart >= 0) {
      ranges.push({ start: changedStart, count: end - changedStart });
      changedStart = -1;
    }
  };
  const commonCount = Math.min(previousCount, next.length);
  for (let slot = 0; slot < commonCount; slot++) {
    if (current[slot] !== next[slot]) {
      if (changedStart < 0) changedStart = slot;
    } else {
      flush(slot);
    }
  }
  flush(commonCount);
  if (next.length > previousCount) {
    ranges.push({ start: previousCount, count: next.length - previousCount });
  }
  return mergeActiveListRanges(ranges);
}

/** A copied pool-row region retained until its matching worker order publishes. */
interface CapturedCoreRows extends UploadRowSpan {
  readonly centers: Float32Array;
  readonly colors: Uint8Array;
  readonly covarianceA: Float32Array;
  readonly covarianceB: Float32Array;
  readonly shPacked: readonly Uint32Array[];
}

interface CapturedChannelRows extends UploadRowSpan {
  readonly data: Uint8Array | Float32Array;
}

/** One immutable worker-sort publication. It never aliases mutable pool backing. */
interface WorkerPublicationSnapshot {
  readonly generation: number;
  readonly activeCount: number;
  readonly activeListVersion: number;
  readonly spans: Uint32Array;
  readonly activeIndices: Uint32Array;
  readonly coreRows: readonly CapturedCoreRows[];
  readonly channels: ReadonlyMap<string, readonly CapturedChannelRows[]>;
}

/** Sorts dirty rows and coalesces overlapping or adjacent spans for one flush. */
function mergeUploadRows(rows: UploadRowSpan[]): UploadRowSpan[] {
  // Pending-list order is disposable, including on retry after a failed copy.
  const regions = rows.sort((a, b) => a.start - b.start);
  const merged: { start: number; count: number }[] = [];
  for (const region of regions) {
    const last = merged[merged.length - 1];
    if (last && region.start <= last.start + last.count) {
      last.count = Math.max(last.count, region.start + region.count - last.start);
    } else {
      merged.push({ start: region.start, count: region.count });
    }
  }
  return merged;
}

interface ChannelRecord {
  readonly type: SplatChannelType;
  /** Default value; rows are reset to it when {@link SplatMesh.appendRange} reuses them. */
  readonly fill: number;
  /** Replaced (never resized in place) when a budget shrinks the pool. */
  backing: Uint8Array | Float32Array;
  readonly texture: THREE.DataTexture;
  readonly textureType: THREE.TextureDataType;
  /** Row spans written since the last flush, awaiting GPU upload. */
  pendingRows: UploadRowSpan[];
}

/**
 * Number of power-of-two height buckets retained per data channel.
 *
 * Page-table RAD plans dirty many non-adjacent row spans with distinct exact
 * heights; an exact-height LRU of 4 thrashed and allocated dozens of staging
 * textures per flush (hotel-orbit `swapUploadWorstMs` ~90–300 ms on M3 Air).
 * Bucketing heights to powers of two collapses that set; twelve slots cover
 * 1…2048-row uploads with room for a few larger spans.
 */
const UPLOAD_STAGING_CACHE_SIZE = 12;

/**
 * Conservative standalone generated-color ceiling. The successful path
 * replaces source color/SH bindings with one RGBA8 texture in the display
 * graph; larger allocations still fall back until tested on physical devices.
 */
const SH_COMPUTE_CACHE_VALIDATED_MAX_BYTES = 64 * 1024 * 1024;
const APPLE_MAC_AUTO_SH_MIN_SPLATS = 8_000_000;

/**
 * Vertex verdicts of the auto projection policy that rest on state a mesh can
 * leave again: an XR session ends, a unified owner releases the source, a
 * placement or modifier is removed. They are not locked in, so a mesh that
 * starts with (say) a reveal modifier still gets compute projection once the
 * reveal has ended. Compute re-checks the same state every frame.
 */
const TRANSIENT_AUTO_PROJECTION_REASONS: ReadonlySet<string> = new Set([
  'auto-xr',
  'auto-unified-source',
  'auto-source-placement',
  'auto-modifiers',
]);

/** Next power of two ≥ n (n ≥ 1). Staging GPU textures are immutable-sized. */
function uploadStagingBucketHeight(height: number): number {
  const h = Math.max(1, height | 0);
  if (h >= 0x40000000) return h;
  return 1 << (32 - Math.clz32(h - 1));
}

interface RangeRecord {
  startRow: number;
  rowCount: number;
  /** First pool splat index (startRow · texture width). */
  start: number;
  count: number;
  active: boolean;
  /** When set, only the first `activePrefix` splats of the range participate in
   * the active (drawn/sorted) list - the rest stay allocated but invisible.
   * Used by the page-table slab, whose used slots are densely packed at the
   * front; drawing the full slab would sort and vertex-process every
   * degenerate tail slot each frame. Undefined = the whole range. */
  activePrefix?: number;
}

/** CPU timings and counters of one {@link SplatMesh.update}; see {@link SplatMesh.lastUpdateTimings}. */
export type SplatUpdateTimings = Readonly<{
  activeListMs: number;
  uploadMs: number;
  sortSubmitMs: number;
  stagingTextureAllocations: number;
  textureCopyCount: number;
  textureCopyBytes: number;
  activeListUpdateRanges: number;
  sortSubmissions: number;
  sortPasses: number;
  projectionSubmissions: number;
  projectionPasses: number;
  sortSerial: number;
  sortSubmissionFrame: number;
  sortAction: 'none' | 'submitted' | 'coalesced' | 'suppressed';
  sortTracking: 'pending' | 'gpu-completion' | 'render-ack-fallback' | null;
  sortAcknowledgementMs: number | null;
  sortInputCount: number;
}>;

/** Claim key for an owner-less {@link SplatMesh.setUnifiedPickVisibility} call. */
const DEFAULT_UNIFIED_OWNER = {};

/**
 * Renders a set of 3D Gaussians with three.js's WebGPURenderer.
 *
 * Rendering technique: EWA splatting per the 3DGS paper (Kerbl et al.,
 * SIGGRAPH 2023). Each splat is an instanced quad; the vertex stage projects
 * the splat's 3D covariance to a screen-space ellipse (the same math used by
 * antimatter15/splat and PlayCanvas, both MIT) and the fragment stage applies
 * the Gaussian falloff. Shaders are written in TSL, so three.js compiles
 * them to WGSL on WebGPU and to GLSL on the automatic WebGL2 fallback.
 *
 * Splat data lives in pool data textures, indexed through one small
 * per-instance `splatIndex` attribute. Correct alpha blending needs
 * back-to-front ordering, so the indices are depth-sorted whenever the
 * camera moves - only that index buffer is rewritten, never the splat data
 * itself. On the WebGPU backend the sort runs in TSL compute passes
 * (`ComputeSorter`); the WebGL2 fallback uses a Web Worker (`WorkerSorter`).
 * Worker sorting has a deliberately asynchronous visibility boundary: pool
 * changes stay pending until their immutable data snapshot and matching order
 * can publish together. Do not bypass that boundary by uploading a worker-path
 * row or changing its draw count directly; slot reuse can retain the same
 * ranges while replacing every splat.
 *
 * Two construction modes:
 *
 *  - `new SplatMesh(data)` - static: capacity equals the data's count and
 *    the whole scene is resident. Works on WebGPU and the WebGL2 fallback,
 *    including SOG view-dependent color (shN).
 *  - `new SplatMesh({ capacity })` - dynamic: an empty pool for up to
 *    `capacity` splats. Content is managed with {@link appendRange} /
 *    {@link removeRange} (ranges are row-aligned in the pool textures, so
 *    uploads are rectangular). This mode is the substrate for LOD
 *    streaming and works on both backends - the WebGL2 fallback sorts the
 *    active pool spans on the CPU. shN data on appended ranges is ignored
 *    (palettes are per-file and cannot be merged here).
 */
export class SplatMesh extends THREE.Mesh implements SplatPoolTenant, SplatBudgetTenant {
  /**
   * Brand shared by every VLAM splat draw (`SplatMesh` and its subclasses, and
   * both unified meshes), for code that must find them in a scene without
   * importing each class.
   */
  readonly isSplatDraw = true as const;
  private static readonly DATA_TEXTURE_WIDTH = SPLAT_DATA_TEXTURE_WIDTH;

  /**
   * The storage this mesh draws from. Held rather than inlined because a
   * splat's draw identity is already independent of its pool slot (`splatIndex`
   * indirects every instance), so the pool is a separable concern - see
   * {@link SplatPool}.
   */
  private readonly pool: SplatPool;
  /** False when the pool was supplied by the caller, and so outlives this mesh. */
  private readonly ownsPool: boolean;
  /** Packed SH bands this mesh may read or write, independent of the pool. */
  private readonly packedShBandsValue: 0 | 1 | 2 | 3;
  /** True when a supplied pool forced packed SH off for this mesh. */
  private readonly packedShDowngraded: boolean;
  private readonly splatIndexAttribute: THREE.StorageInstancedBufferAttribute;
  private readonly sourceIndexAttribute: THREE.StorageBufferAttribute;
  private dataTextures: readonly THREE.DataTexture[];

  /**
   * Pool index → this mesh's packed active-list slot. Lives on the pool: it is
   * keyed by pool index, so a per-mesh copy would span the whole pool and
   * several meshes sharing one would each pay for all of it. A row has one
   * owner at a time, so the single array is unambiguous.
   */
  private get activeSlotByPoolIndex(): Uint32Array {
    return this.pool.activeSlotByPoolIndex;
  }

  /**
   * Ensures the shared pool has `rows` free rows, asking sibling tenants to
   * shed rows they hold beyond their share. Returns whether they are free.
   */
  protected reclaimSharedPoolRows(rows: number): boolean {
    if (this.pool.freeRows >= rows) return true;
    return this.pool.reclaimRows(this, rows) >= rows;
  }

  /** Rows in the pool backing this mesh. */
  private get poolRows(): number {
    return this.pool.rows;
  }
  private get centersTexture(): THREE.DataTexture {
    return this.pool.centersTexture;
  }
  private get backing(): SplatPoolBacking {
    return this.pool.backing;
  }
  private get freeRowSpans(): { start: number; count: number }[] {
    return this.pool.freeRowSpans;
  }
  private set freeRowSpans(spans: { start: number; count: number }[]) {
    this.pool.freeRowSpans = spans;
  }
  private get poolFloatTextures(): 'float32' | 'float16' {
    return this.pool.floatTextures;
  }
  /** Bands of per-splat (non-palette) SH this mesh stores; 0 when disabled. */
  private get packedShBands(): 0 | 1 | 2 | 3 {
    return this.packedShBandsValue;
  }
  private get shPackedTextures(): readonly THREE.DataTexture[] {
    return this.packedShBands === 0 ? [] : this.pool.shPackedTextures;
  }

  /** True when constructed from a complete SplatData (single fixed range). */
  private readonly isStatic: boolean;
  private readonly storageModeValue: SplatStorageMode;
  private readonly renderingOnlyAttributeMirrors: StorageMirrorReleaser | null;
  private readonly renderingOnlyExtraTextures: readonly THREE.DataTexture[];
  private renderingOnlyExtraTexturesReleased = false;
  private releasedCpuBytesValue = 0;
  private renderingOnlyRenderer: THREE.WebGPURenderer | null = null;
  /** Pick-pipeline validation that must finish before CPU mirrors can be dropped. */
  private renderingOnlyReleasePreparation: Promise<void> | null = null;
  private readonly shEvaluation: NonNullable<SplatMeshOptions['shEvaluation']>;
  private shCache: ShComputeCache | null = null;
  private shCacheSh: SplatShInputs | null = null;
  private shCacheRenderer: THREE.WebGPURenderer | null = null;
  private ShCacheCtor: (typeof import('./sh-compute-cache'))['ShComputeCache'] | null = null;
  private shCacheLoading = false;
  private shCacheFailed = false;
  private readonly shEvaluationState = { reason: 'not-prepared' };
  /** Constructor-created range, retained for static in-place LOD replacement. */
  private staticRange: SplatRange | undefined;
  /**
   * Rows of the static range ranked most visible first, from
   * {@link SplatData.drawOrder}. Retained only for a budgeted load into a plain
   * `SplatMesh` with its own pool, so a scene budget can shrink it to a prefix
   * ({@link shrinkToBudget}). The active list itself stays in pool order: the
   * sorters do not need importance order, it is rebuilt in pool order on
   * several paths, and pool order keeps the unified gather's reads coherent.
   */
  private staticDrawOrder: Uint32Array | null = null;
  /** The scene budget this mesh's data was loaded under, if any. */
  private budgetLink: SplatBudgetLink | null = null;
  private readonly shEnabled: boolean;
  /**
   * Dequantization range for the packed SH, shared by every coefficient.
   * Uniforms rather than constants: the first chunk to arrive supplies it,
   * long after the material is built.
   */
  private readonly shRange: { min: Vec3Uniform; max: Vec3Uniform };
  /** Set once the first packed-SH chunk has supplied {@link shRange}. */
  private shRangeSet = false;
  /** The pool range locks once; weak keys let evicted chunk lookups be collected. */
  private readonly shRequantizationLookups = new WeakMap<ShRange, ShRequantizationLookup>();
  /** Whether SH-less rows were neutral-filled before the scene range locked. */
  private wrotePreLockNeutralSh = false;

  private readonly ranges = new Map<SplatRange, RangeRecord>();
  /** Pool rows held by this mesh's ranges, active or not (see {@link drawableFreeSplatCapacity}). */
  private heldRows = 0;
  private activeCount = 0;
  /** Count in the last atomically published worker snapshot, not pending CPU state. */
  private publishedActiveCount = 0;
  /** WebGL2 and explicit WebGPU worker sorts publish texture rows and order together. */
  private workerPublicationEnabled = false;
  /** Pooled unified owner, if any. */
  private pooledOwner: object | null = null;
  private workerPublicationGeneration = 0;
  private workerSnapshotInFlight: WorkerPublicationSnapshot | null = null;
  private workerPublicationPending: {
    snapshot: WorkerPublicationSnapshot;
    order: Uint32Array;
  } | null = null;
  /**
   * CPU active list changed while a GPU sort still owns `splatIndex`. Keep
   * the previous `instanceCount` and GPU `sourceIndex` until that pass
   * completes and the matching sort can run. Uploading the new list sooner
   * lets the in-flight scatter finish over new indices; advancing the draw
   * count sooner renders a stale permutation (removed splats linger, live
   * ones vanish).
   */
  private gpuDrawListHeld = false;

  /**
   * Bumped whenever the resident splat set or its positions change (activate,
   * deactivate, compact) - the signal the lazy spatial-query grid rebuilds on.
   * A depth re-sort reorders the active list but changes neither, so it does
   * not bump this. See {@link queryNearest}.
   */
  private queryEpoch = 0;
  private queryGrid: UniformGrid | null = null;
  private queryGridEpoch = -1;

  /**
   * True when the shared depth-order buffer holds a *secondary* view's order
   * (left by {@link renderView}), so the next primary {@link update} must
   * re-sort even if its camera has not moved. See {@link renderView}.
   */
  private orderIsForeign = false;
  /**
   * True while the draw list holds a CPU-worker depth permutation rather than
   * the identity active order. Active-list mutations must then resync the
   * whole drawn prefix instead of patching slots: patching a *permutation*
   * with identity active-list values creates duplicates and drops live splats
   * for every frame until the worker's next order lands (the WebGL2 streamed
   * flicker, ROADMAP L5).
   */
  private drawListSorted = false;
  /** CPU timings from the most recent render-preparation update (reset in place per frame). */
  private readonly updateTimings = {
    activeListMs: 0,
    uploadMs: 0,
    sortSubmitMs: 0,
    stagingTextureAllocations: 0,
    textureCopyCount: 0,
    textureCopyBytes: 0,
    activeListUpdateRanges: 0,
    sortSubmissions: 0,
    sortPasses: 0,
    projectionSubmissions: 0,
    projectionPasses: 0,
    sortSerial: 0,
    sortSubmissionFrame: -1,
    sortAction: 'none' as 'none' | 'submitted' | 'coalesced' | 'suppressed',
    sortTracking: null as 'pending' | 'gpu-completion' | 'render-ack-fallback' | null,
    sortAcknowledgementMs: null as number | null,
    sortInputCount: 0,
  };
  // Protected so a unified {@link MergedSplatMesh} subclass can substitute a
  // world-space sort bound (see {@link refreshSortBounds}).
  protected readonly localBounds = new THREE.Box3().makeEmpty();
  protected readonly boundingSphereLocal = new THREE.Sphere();
  protected boundsDirty = true;
  /** See {@link displacementBounds}; a private copy, never the caller's box. */
  private declaredDisplacementBounds: THREE.Box3 | null = null;
  /** Scratch for {@link withDisplacementBounds}, so `localBounds` stays grow-only data bounds. */
  private readonly displacedBoundsScratch = new THREE.Box3();
  /** Cached {@link getUnifiedSourceView} result; see the invalidation checks there. */
  private cachedUnifiedView: UnifiedSourceView | null = null;
  private readonly cachedUnifiedViewMatrixWorld = new THREE.Matrix4().makeScale(0, 0, 0);
  private readonly cachedUnifiedViewLocalBounds = new THREE.Sphere();
  private readonly cachedUnifiedViewWorldBounds = new THREE.Sphere();

  /** Row spans written since the last flush, awaiting GPU upload. */
  private pendingUploadRows: { start: number; count: number }[] = [];
  /**
   * Rows whose core attributes (center, color, covariance) changed but whose
   * packed SH did not ({@link overwriteRangeCore}): uploaded to the core
   * textures only.
   */
  private pendingCoreOnlyRows: { start: number; count: number }[] = [];
  /** Persistent copy sources avoid allocating four temporary textures per upload region. */
  private readonly uploadStaging = new Map<string, Map<number, THREE.DataTexture>>();
  /** Reusable float→half encode buffers keyed like {@link uploadStaging}. */
  private readonly halfEncodeBuffers = new Map<string, Uint16Array>();

  /** Opt-in per-splat channels by name; see {@link defineChannel}. */
  private readonly channels = new Map<string, ChannelRecord>();

  /** Created on the first update, when the renderer backend is known. */
  private sorter: SplatSorter | null = null;
  private projectedSorter: ComputeSorter | null = null;
  private projectedPipeline: ProjectedSplatPipeline | null = null;
  /**
   * State of the most recent projected-list submission. Unlike
   * {@link lastSortedState}, this deliberately includes the projection and
   * raster inputs: the compute projector both culls and writes per-splat
   * screen-space data, so a stationary depth key alone is not enough to reuse
   * it safely.
   */
  private readonly lastProjectedModelView = new THREE.Matrix4().makeScale(0, 0, 0);
  private readonly lastProjectedProjection = new THREE.Matrix4().makeScale(0, 0, 0);
  private projectedActiveListVersion = -1;
  private projectedContentRevision = -1;
  private projectedActiveCount = -1;
  private projectedViewportX = Number.NaN;
  private projectedViewportY = Number.NaN;
  private projectedDofFocusDistance = Number.NaN;
  private projectedDofAperture = Number.NaN;
  private readonly projectionStrategyValue: NonNullable<SplatMeshOptions['projectionStrategy']>;
  /**
   * Auto selection is deliberately made once, never retuned from camera motion.
   * It stays open only while the verdict rests on state the mesh can leave again
   * (see {@link TRANSIENT_AUTO_PROJECTION_REASONS}).
   */
  private automaticProjectionStrategy: 'vertex' | 'compute' | null = null;
  private automaticProjectionReason = 'auto-pending';
  /** Adapter and device signals of the auto policy; read once, they cannot change for a mesh. */
  private automaticProjectionDevice: Pick<
    AutomaticProjectionPolicyInput,
    'isWebGpu' | 'gpuClass' | 'isValidatedDeviceClass' | 'isAppleSiliconMac' | 'isMobile'
  > | null = null;
  private computeProjectionActive = false;
  private readonly projectionStrategyState = {
    effective: 'vertex' as 'vertex' | 'compute',
    reason: 'not-prepared',
  };
  private projectionPipelineFailed = false;

  /**
   * Set by a unified {@link MergedSplatMesh} subclass before the first sort: makes
   * the WebGPU sorter transform each splat's center to world space by its
   * source's matrix before measuring depth. `null` for an ordinary mesh, whose
   * sorter is byte-identical to before. See `source-transform.ts`.
   */
  protected perSourceSort: PerSourceSortTransform | null = null;

  /** Effect hooks folded into the vertex graph; see {@link modifiers}. */
  private modifierList: SplatModifier[] = [];
  /** Increments when a unified gather must rebuild its source graph. */
  private graphRevision = 0;
  /** Version for unified work-buffer caching; source pool writes are observable. */
  private contentRevision = 0;
  /** Material-graph inputs kept for rebuilds when the modifier list changes. */
  private materialInputs!: {
    textures: SplatMaterialTextures;
    sh: SplatShInputs | null;
  };

  /** Projection focal lengths in pixels; updated every frame. */
  private readonly focal = uniform(new THREE.Vector2());
  /** Drawing-buffer size in pixels; updated every frame. */
  private readonly viewport = uniform(new THREE.Vector2());
  private readonly frustumMargin = uniform(new THREE.Vector2());
  /** Camera position in this mesh's local space, for SH view dependence. */
  private readonly localCameraPosition = uniform(new THREE.Vector3());
  /** Mesh-local center to clip space, for conservative SH generation culling. */
  private readonly shViewProjection = uniform(new THREE.Matrix4());
  /**
   * Frontier-cut limit for `foveationMode: 'frontier'` - the maximum
   * `own_size / distance` a splat may have and still draw (Spark's
   * `pixelScaleLimit`). Set each frame to `foveationTargetPx / focalPx` so the
   * cut targets a fixed on-screen size. Unused in `'band'` mode.
   */
  private readonly pixelScaleLimit = uniform(0);
  /** Internal draw multiplier for streamed startup reveal gates. */
  private readonly revealMultiplier = uniform(1);
  /**
   * Core projected-2D depth of field (live uniforms). Aperture `0` disables.
   * Prefer this over the `depthOfFieldPreset` modifier for camera DoF.
   */
  private readonly dofFocusDistance = uniform(10);
  private readonly dofAperture = uniform(0);
  private displayColorModifierValue: DisplayColorModifier | null = null;
  /**
   * Live screen-radius band bounds (px), seeded from
   * {@link SplatMeshOptions.minSplatScreenRadius} / `maxSplatScreenRadius` and
   * moved by {@link setScreenRadiusBand} - so a foveated mesh can widen the band
   * as its LOD cut refines rather than culling the detail the refinement bought.
   */
  private readonly screenBandMin = uniform(0);
  private readonly screenBandMax = uniform(0);

  /** The pick pass and everything it allocates; see `splat-mesh-picking.ts`. */
  private readonly picker: SplatPicker = new SplatPicker({
    mesh: this,
    isDisposed: () => this.disposed,
    getActiveCount: () =>
      this.workerPublicationEnabled ? this.publishedActiveCount : this.activeCount,
    getViewportSize: () => this.viewport.value,
    getPickVisible: () => this.effectiveVisibility,
    hasSorter: () => this.sorter !== null,
    usesUnculledPickList: () => this.computeProjectionActive || this.unifiedPickVisibility !== null,
    updateWorldMatrix: () => this.updateWorldMatrix(true, false),
    prepare: (camera, renderer) => {
      // After render-only CPU release, do not flush or re-sort: both paths can
      // re-read emptied `.array` / texture images and poison the WebGPU device.
      // The last `update()` already left a valid GPU draw list.
      if (!this.cpuStorageReleased) {
        this.prepareWorkerPublication(renderer);
        if (!this.computeProjectionActive && this.sorter !== null) {
          this.requestSortIfNeeded(camera, renderer);
        }
      }
      this.refreshProjectionUniforms(camera, renderer);
    },
    setView: (camera, width, height) => this.writeViewUniforms(camera, width, height),
    captureView: () => {
      const viewport = this.viewport.value.clone();
      const focal = this.focal.value.clone();
      const margin = this.frustumMargin.value.clone();
      const position = this.localCameraPosition.value.clone();
      const projection = this.shViewProjection.value.clone();
      const limit = this.pixelScaleLimit.value;
      return () => {
        this.viewport.value.copy(viewport);
        this.focal.value.copy(focal);
        this.frustumMargin.value.copy(margin);
        this.localCameraPosition.value.copy(position);
        this.shViewProjection.value.copy(projection);
        this.pixelScaleLimit.value = limit;
      };
    },
    applyPickGraph: (material) => {
      const inputs = this.graphInputs(this.materialInputs.textures, this.materialInputs.sh);
      if (this.computeProjectionActive || this.unifiedPickVisibility !== null) {
        // Unified sources have no standalone sorter to refresh a relocated draw list.
        inputs.pickSource = { indices: this.sourceIndexAttribute, capacity: this.capacity };
      }
      applySplatMaterialGraph(material, 'pick', inputs);
    },
  });
  /**
   * One entry per unified mesh that draws this source, with the visibility that
   * mesh gives it. A source may sit in several unified meshes at once (split
   * views, a mesh being replaced), so ownership is counted rather than held by
   * whichever mesh wrote last.
   */
  private readonly unifiedClaims = new Map<object, boolean>();
  /** `Object3D.visible` from before the first unified claim, restored after the last. */
  private visibleBeforeUnified = true;
  /** Set by {@link dispose}; subclasses use it to drop late async results. */
  protected disposed = false;
  /** The renderer this mesh last updated with, so {@link dispose} can free
   * storage-attribute GPU buffers that never sat in a geometry. */
  private lastRenderer: THREE.WebGPURenderer | null = null;

  /**
   * Records the renderer before a streamed reschedule mutates the active list,
   * so WebGPU counting/radix paths do not write an unsorted CPU draw list
   * while {@link sorter} is still null.
   */
  protected noteRenderer(renderer: THREE.WebGPURenderer): void {
    this.lastRenderer = renderer;
  }

  private readonly currentModelView = new THREE.Matrix4();
  /** Pose components that can actually change the selected sort key. */
  private readonly currentSortState = new THREE.Matrix4();
  /** Initialized to an impossible matrix so the first frame always sorts. */
  private readonly lastSortedState = new THREE.Matrix4().makeScale(0, 0, 0);
  private readonly sortScheduler: WebGpuSortScheduler;
  private sortFrameNumber = 0;
  private sortSubmissionMarkedFrame = -1;
  /** One-frame queue-headroom hint used before a staged atomic commit. */
  private deferSortRequestOnce = false;
  /** Bumped by every active-list mutation; identifies a draw list. */
  protected activeListVersion = 0;
  /** The active list the current depth order was built from. */
  private sortedActiveListVersion = -1;
  /** Modifiers whose offset the standalone GPU sort key includes; see {@link sortDisplacement}. */
  private sortDisplacementList: readonly SplatModifier[] = [];
  /** Bumped by {@link invalidateSortDisplacement}; read by a unified owner too. */
  private sortDisplacementRevision = 0;
  /** {@link sortDisplacementRevision} the current standalone order was built from. */
  private sortedDisplacementRevision = 0;
  /** Last active-list version whose matching order reached a real draw. */
  private renderedActiveListVersion = -1;
  /** Active-list version with a post-render notification queued. */
  private renderedActiveListQueuedVersion = -1;
  private sortStrategyValue: SplatSortStrategy;
  private readonly sortMetric: SplatSortMetric;
  private performanceProfileValue: SplatPerformanceProfile;
  /** Gaussian cutoff radius in σ; baked into the material graph. */
  private maxStdDevValue: number;
  /** Screen-space minimum splat radius in px; baked into the material graph. */
  private readonly minSplatSizePx: number;
  /** Optional contribution culls; unset follows the performance profile. */
  private readonly minPixelSizeOption: number | undefined;
  private readonly minContributionOption: number | undefined;
  /** Mip-Splatting 2D antialiasing filter; baked into the material graph. */
  private readonly antialias: boolean;
  /** Format-selected low-pass and opacity-compensation policy. */
  private readonly projectedFilterProfile: ProjectedFilterProfile;
  /** Emit sRGB colors for gamma-space compositing; baked into the material graph. */
  private readonly srgbOutput: boolean;
  /** Screen-radius cull threshold in px (0 = off); baked into the material graph. */
  private readonly maxSplatScreenRadius: number;
  private readonly minSplatScreenRadius: number;
  /** `.rad` foveation cut selector; baked into the material graph. */
  private readonly foveationMode: SplatFoveationMode;
  /** Finest on-screen node size (px) the frontier cut may request. */
  private readonly foveationTargetPx: number;
  /** Target upper bound on the frontier cut's drawn-splat count. */
  private readonly foveationDrawBudget: number;
  /** Rendered major/minor axis-ratio cap (0 = off); baked into the material graph. */
  private readonly maxSplatAspect: number;
  /** Spark LOD alpha encoding + merged-node rendering; baked into the material. */
  private readonly lodAlpha: boolean;
  /** Live frontier limit in px; self-adjusts between `foveationTargetPx` (finest)
   * and coarser to hold `foveationDrawBudget`. Feeds `pixelScaleLimit` each frame. */
  private foveationLimitPx: number;
  /** Throttle timestamp for the adaptive-limit estimate (ms, `performance.now`). */
  private lastFoveationAdaptAt = -Infinity;
  /** Y-up normalization policy; drives the static self-orientation below. */
  readonly orientation: SplatOrientation;
  /** Set once the pool has been checked against the device texture limit. */
  private textureLimitChecked = false;

  constructor(source: SplatData | { capacity: number }, options: SplatMeshOptions = {}) {
    const sortIntervalMs = validateSortIntervalMs(options.sortIntervalMs);
    const shEvaluation = options.shEvaluation ?? 'auto';
    if (!['auto', 'vertex', 'compute'].includes(shEvaluation)) {
      throw new RangeError('SplatMesh: invalid shEvaluation.');
    }
    const projectionStrategy = options.projectionStrategy ?? 'vertex';
    if (projectionStrategy !== 'vertex' && !isComputeProjectionStrategy(projectionStrategy)) {
      throw new RangeError('SplatMesh: invalid projectionStrategy.');
    }
    // Mobile GPUs are fragment-bound, so several defaults below trade detail
    // no one can see for the fill rate they cost. Every one is overridable.
    // The footprint floor addresses the low-resolution mobile coverage case,
    // not every device that benefits from the broader smooth/fill policy.
    // In particular, an integrated desktop remains at the reference 0 px
    // floor unless its host explicitly opts in.
    const isMobile = detectSplatDeviceProfile()?.isMobile === true;
    // Keep the reference cutoff on every device. Raising it grows every splat's
    // quad (and therefore its fragment cost), including the already-large
    // near-camera splats that dominate mobile overdraw.
    const maxStdDev = validateMaxStdDev(options.maxStdDev) ?? 3;
    // Phones need a little extra coverage only where distant splats shrink far
    // enough to leave dark gaps. The shader floor grows those undersized discs
    // without increasing fill for the rest; callers can still disable it with 0.
    const minSplatSizePx = validateMinSplatSizePx(options.minSplatSizePx) ?? (isMobile ? 1.5 : 0);
    const minPixelSize = validateContributionCull(options.minPixelSize, 'minPixelSize');
    const minContribution = validateContributionCull(options.minContribution, 'minContribution');
    const isStatic = !('capacity' in source);
    const capacity = isStatic ? source.count : source.capacity;
    if (capacity <= 0) throw new Error('SplatMesh capacity must be positive.');
    const storageMode = options.storageMode ?? 'editable';
    if (storageMode !== 'editable' && storageMode !== 'render-only') {
      throw new RangeError('SplatMesh: invalid storageMode.');
    }
    if (storageMode === 'render-only') {
      if (!isStatic) {
        throw new Error('SplatMesh: storageMode "render-only" requires a static SplatData source.');
      }
      if (new.target !== SplatMesh) {
        throw new Error('SplatMesh: storageMode "render-only" does not support subclasses.');
      }
      if (options.pool) {
        throw new Error('SplatMesh: storageMode "render-only" does not support a shared pool.');
      }
      if (options.sortStrategy === 'worker') {
        throw new Error('SplatMesh: storageMode "render-only" does not support worker sorting.');
      }
    }
    assertSplatSortStrategy(options.sortStrategy ?? 'counting', 'SplatMesh');

    // Pool data textures (CPU backing arrays kept for partial uploads):
    //   centers      RGBA32F or RGBA16F  x, y, z, (unused)
    //   colors       RGBA8    r, g, b, opacity
    //   covarianceA  RGBA32F or RGBA16F  m00, m01, m02, m11
    //   covarianceB  RGBA32F  m12, m22, shN palette label, frontier parent
    //   shPacked[t]  RGBA32UI per-splat SH coefficients 4t..4t+3, still packed
    //
    // Float16 is opt-in for centers/covA only (VRAM). CPU backing stays
    // float32; covarianceB stays float32 because it packs integer IDs.
    // Spherical harmonics a *static* mesh should actually render.
    //
    // A static mesh carries its SH in the data, and this used to read it
    // blindly: `options.shBands` and the `smooth` performance profile (the
    // mobile default) were both ignored, so no caller and no device could
    // decline it. On a 1.4M-splat band-3 capture that is four RGBA32UI pool
    // textures - 128 B/splat of GPU + CPU backing, ~180 MB - plus four texture
    // fetches and a 15-coefficient evaluation per splat *per frame*. The same
    // defect on `.rad` cost 48% of its pool.
    //
    // Resolved the way `StreamedSplatMesh.fromSource` resolves it, so both
    // paths answer the same request: an explicit `shBands` wins, otherwise the
    // performance profile decides.
    //
    // **All-or-nothing**, exactly as `buildRadScene` is: `writePackedSh` copies
    // packed words only when the counts match exactly, so asking for *fewer*
    // bands than the data carries would allocate the smaller texture set and
    // then fill it with neutral words - paying for SH and rendering flat.
    const staticShWanted =
      (options.shBands ??
        (resolveSplatPerformanceProfile(options.performanceProfile) === 'smooth'
          ? 0
          : MAX_SH_BANDS)) !== 0;
    // The dynamic branch keeps `?? 0`: a dynamic pool has no data to read bands
    // from, so defaulting it to MAX would allocate SH textures for every mesh
    // that never asked for any.
    const packedShBands: 0 | 1 | 2 | 3 = isStatic
      ? staticShWanted
        ? (source.shPacked?.bands ?? 0)
        : 0
      : (options.shBands ?? 0);
    // A supplied pool is shared: this mesh draws from it but never frees it.
    const suppliedPool = options.pool;
    const makeOwnPool = () =>
      new SplatPool({
        capacity,
        floatTextures: options.poolFloatTextures,
        packedShBands,
        packedShTextureCount:
          packedShBands === 0 ? 0 : Math.ceil(shCoefficientCount(packedShBands) / 4),
        ...(options.maxTextureSize === undefined ? {} : { maxTextureSize: options.maxTextureSize }),
      });
    // A supplied pool is authoritative: preserving its memory envelope is more
    // important than retaining higher-order SH for one tenant. The mesh keeps
    // its own effective count so it never reads or writes the pool's SH
    // textures when its request is incompatible.
    // A pool built with `allowLatePackedSh` takes the first SH request instead.
    const shMismatch =
      suppliedPool !== undefined &&
      packedShBands !== 0 &&
      packedShBands !== suppliedPool.packedShBands &&
      !suppliedPool.allocatePackedSh(
        packedShBands,
        Math.ceil(shCoefficientCount(packedShBands) / 4),
      );
    const effectivePackedShBands = shMismatch ? 0 : packedShBands;
    if (shMismatch) {
      const internalOptions = options as SplatMeshOptions & {
        [splatMeshSourceLabel]?: string;
      };
      const sourceLabel =
        internalOptions[splatMeshSourceLabel] ??
        (isStatic ? `${source.format ?? 'SplatData'} source` : 'dynamic-capacity mesh');
      warn(
        `SplatMesh: source ${JSON.stringify(sourceLabel)} requests packed SH${packedShBands}, ` +
          `but the supplied pool provides SH${suppliedPool.packedShBands}; higher-order SH was ` +
          `disabled for this mesh to preserve the shared-pool memory limit.`,
      );
    }
    const ownsPool = suppliedPool === undefined;
    const pool = suppliedPool ?? makeOwnPool();
    if (!isStatic && suppliedPool === undefined && experiments.initialPoolUpload === 'skip-empty') {
      // Only this mesh's new dynamic pool is known to contain no initial data.
      // Keep needsUpdate and all CPU images so three allocates the destination
      // textures while subsequent writes still use the staged row-copy path.
      for (const texture of [
        pool.centersTexture,
        pool.colorsTexture,
        pool.covarianceATexture,
        pool.covarianceBTexture,
        ...pool.shPackedTextures,
      ]) {
        texture.source.dataReady = false;
      }
    }
    // Per-mesh draw state is sized by what *this* mesh can have active, not by
    // the pool: sharing a large pool between many meshes would otherwise give
    // each of them a pool-sized draw list and active list (8 B per pool splat,
    // per mesh). Pool *indices* still range over the whole pool - only the
    // number of slots is bounded here. Identical to `pool.capacity` when the
    // mesh allocated the pool itself.
    const texelCount = Math.min(
      pool.capacity,
      Math.ceil(capacity / SplatMesh.DATA_TEXTURE_WIDTH) * SplatMesh.DATA_TEXTURE_WIDTH,
    );
    const centersTexture = pool.centersTexture;
    const colorsTexture = pool.colorsTexture;
    const covarianceATexture = pool.covarianceATexture;
    const covarianceBTexture = pool.covarianceBTexture;
    // Palette shN (SOG/`.lcc2`) takes the same gate as the packed bands above.
    // Its palette is shared rather than per-splat, so it costs little memory -
    // but the per-frame work is identical: a texture fetch per coefficient plus
    // the full evaluation, on every splat. Leaving this ungated would have made
    // `shBands: 0` silently ineffective for exactly the formats that use it.
    //
    // Gating here also stops `writeSplatRows` storing the per-splat palette
    // labels, since it keys off `shEnabled` (this texture being non-null).
    const shPaletteTexture =
      isStatic && source.sh && staticShWanted
        ? createDataTexture(
            source.sh.palette,
            source.sh.paletteWidth,
            source.sh.paletteHeight,
            THREE.FloatType,
          )
        : null;
    const shPackedTextures = effectivePackedShBands === 0 ? [] : pool.shPackedTextures;

    // One quad, instanced per splat. Corners span [-1, 1]; the vertex stage
    // scales them to ±3σ along the projected ellipse axes.
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.setIndex([0, 1, 2, 0, 2, 3]);
    geometry.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3),
    );
    // A storage attribute so the GPU sorter can rewrite it in compute
    // passes; on the WebGL2 fallback it acts as a plain instanced
    // attribute that the worker sorter updates from the CPU.
    const splatIndexes = new Float32Array(texelCount);
    for (let i = 0; i < texelCount; i++) splatIndexes[i] = i;
    const splatIndexAttribute = new THREE.StorageInstancedBufferAttribute(splatIndexes, 1);
    geometry.setAttribute('splatIndex', splatIndexAttribute);
    geometry.instanceCount = 0;

    super(geometry, new THREE.NodeMaterial());
    this.shEvaluation = shEvaluation;
    this.projectionStrategyValue = projectionStrategy;
    this.pool = pool;
    this.ownsPool = ownsPool;
    this.packedShBandsValue = effectivePackedShBands;
    this.packedShDowngraded = shMismatch;
    pool.register(this);
    this.sortScheduler = new WebGpuSortScheduler(sortIntervalMs, isMobile);
    this.sortStrategyValue = options.sortStrategy ?? 'counting';
    this.sortMetric = options.sortMetric ?? 'depth';
    this.performanceProfileValue = resolveSplatPerformanceProfile(options.performanceProfile);
    this.maxStdDevValue = maxStdDev;
    this.minSplatSizePx = minSplatSizePx;
    this.minPixelSizeOption = minPixelSize;
    this.minContributionOption = minContribution;
    // Explicit option wins; otherwise honor the source scene's flag (SOG meta).
    this.antialias = options.antialias ?? (isStatic ? (source.antialias ?? false) : false);
    this.projectedFilterProfile = options.projectedFilterProfile ?? 'default';
    this.srgbOutput = options.srgbOutput ?? false;
    this.maxSplatScreenRadius = validateMaxSplatScreenRadius(options.maxSplatScreenRadius);
    this.minSplatScreenRadius = validateMaxSplatScreenRadius(options.minSplatScreenRadius);
    this.screenBandMin.value = this.minSplatScreenRadius;
    this.screenBandMax.value = this.maxSplatScreenRadius;
    this.foveationMode = resolveSplatFoveationMode(options.foveationMode);
    this.foveationTargetPx = validateFoveationTargetPx(options.foveationTargetPx);
    this.foveationDrawBudget = validateFoveationDrawBudget(options.foveationDrawBudget);
    this.foveationLimitPx = this.foveationTargetPx;
    this.maxSplatAspect = validateMaxSplatScreenRadius(options.maxSplatAspect); // finite ≥ 0
    this.lodAlpha = options.lodAlpha ?? false;
    this.orientation = options.orientation ?? 'y-up';
    this.splatIndexAttribute = splatIndexAttribute;
    this.sourceIndexAttribute = createActiveIndexAttribute(texelCount);
    this.dataTextures = pool.coreTextures;
    this.isStatic = isStatic;
    this.storageModeValue = storageMode;
    this.renderingOnlyAttributeMirrors =
      storageMode === 'render-only'
        ? new StorageMirrorReleaser([this.splatIndexAttribute, this.sourceIndexAttribute])
        : null;
    this.shEnabled = shPaletteTexture !== null;
    this.shRange = { min: vec3Uniform(), max: vec3Uniform() };
    this.frustumCulled = false; // Culling happens per splat in the shader.
    if (shPaletteTexture) this.dataTextures = [...this.dataTextures, shPaletteTexture];
    if (shPackedTextures.length > 0)
      this.dataTextures = [...this.dataTextures, ...shPackedTextures];
    this.renderingOnlyExtraTextures =
      storageMode === 'render-only'
        ? this.dataTextures.filter((texture) => !this.pool.isPoolTexture(texture))
        : [];
    this.renderingOnlyExtraTexturesReleased = this.renderingOnlyExtraTextures.length === 0;

    this.materialInputs = {
      textures: { centersTexture, colorsTexture, covarianceATexture, covarianceBTexture },
      sh:
        isStatic && source.sh && shPaletteTexture
          ? { mode: 'palette', bands: source.sh.bands, paletteTexture: shPaletteTexture }
          : effectivePackedShBands !== 0
            ? {
                mode: 'packed',
                bands: effectivePackedShBands,
                textures: shPackedTextures,
                range: this.shRange,
              }
            : null,
    };
    this.buildMaterial(this.materialInputs.textures, this.materialInputs.sh);

    if (isStatic) {
      this.staticRange = this.appendRangeWithState(source, true);
      if (source.drawOrder) {
        if (source.drawOrder.length !== source.count) {
          throw new RangeError('SplatMesh: drawOrder must hold one entry per splat.');
        }
        // Subclasses (static LOD, merged) manage their own residency, and a
        // shared or render-only pool cannot be reallocated.
        if (new.target === SplatMesh && ownsPool && storageMode === 'editable') {
          this.staticDrawOrder = source.drawOrder;
        }
      }
      // Constructor-time writes into this mesh's own pool are covered by the
      // textures' initial `needsUpdate` upload - the GPU cannot have seen them
      // earlier. A supplied (shared) pool may already be on the GPU, so its
      // rows stay pending and reach it through the staging-copy path like any
      // post-construction append.
      if (ownsPool) this.pendingUploadRows = [];
      // Float16 GPU images are separate from the float32 backing: pack the
      // constructor write into the texture image before the initial upload.
      if (this.poolFloatTextures === 'float16') this.syncHalfFloatPoolImages();
      // Orient a known-format scene to Y-up (unless in 'source' mode). The
      // correction is a rigid object-level transform, so the GPU rotates each
      // Gaussian's covariance and view-dependent SH consistently - nothing is
      // baked into the splat data. A dynamic pool has no source format, so it
      // is never auto-oriented (its host applies yUpTransformForFormat itself).
      const correction = this.orientation === 'y-up' ? yUpTransformForFormat(source.format) : null;
      if (correction) {
        this.matrix.copy(correction);
        this.matrix.decompose(this.position, this.quaternion, this.scale);
        this.matrixWorldNeedsUpdate = true;
      }
      // Last, so a constructor that throws never leaves the budget holding a
      // mesh that does not exist.
      this.budgetLink = takeSplatBudgetLink(source) ?? null;
      this.budgetLink?.attach(this);
    }
  }

  /**
   * Higher-order SH bands this mesh actually renders (0 when it has none),
   * whatever the source: a static mesh's palette shN, or per-splat SH in a
   * dynamic pool. Reflects what was resolved at construction, not what was
   * asked for - useful for a debug readout.
   */
  get shBands(): number {
    return this.materialInputs.sh?.bands ?? 0;
  }

  /** CPU scene-storage lifetime selected at construction. */
  get storageMode(): SplatStorageMode {
    return this.storageModeValue;
  }

  /** Bytes of mesh-owned CPU scene storage released after WebGPU upload. */
  get releasedCpuBytes(): number {
    return this.releasedCpuBytesValue;
  }

  /** Whether a render-only mesh has released every eligible CPU mirror. */
  get cpuStorageReleased(): boolean {
    return (
      this.storageModeValue === 'render-only' &&
      this.pool.cpuMirrorsReleased &&
      this.renderingOnlyExtraTexturesReleased &&
      this.renderingOnlyAttributeMirrors?.settled === true
    );
  }

  /**
   * The contribution-culling profile currently in effect (resolved at
   * construction, or the last {@link setPerformanceProfile} value).
   */
  get performanceProfile(): SplatPerformanceProfile {
    return this.performanceProfileValue;
  }

  /** Resolved on-screen diameter cull in px (0 = off). */
  get minPixelSize(): number {
    return this.resolvedContributionCulls().minPixelSize;
  }

  /** Resolved opacity × major × minor cull (0 = off). */
  get minContribution(): number {
    return this.resolvedContributionCulls().minContribution;
  }

  private resolvedContributionCulls(): { minPixelSize: number; minContribution: number } {
    return resolveProjectedContributionCulls({
      minPixelSize: this.minPixelSizeOption,
      minContribution: this.minContributionOption,
      performanceProfile: this.performanceProfileValue,
    });
  }

  /** Selected sorting strategy. WebGL2 always uses the worker fallback. */
  get sortStrategy(): SplatSortStrategy {
    return this.sortStrategyValue;
  }

  /** Requested experimental projection strategy. */
  get projectionStrategy(): NonNullable<SplatMeshOptions['projectionStrategy']> {
    return this.projectionStrategyValue;
  }

  /** Resolved strategy and fallback reason after the most recent update. */
  get projectionStrategyStatus(): Readonly<{
    effective: 'vertex' | 'compute';
    reason: string;
  }> {
    return this.projectionStrategyState;
  }

  /** Additional projected-list and projected-sorter memory, excluding SH cache storage. */
  get projectionMemoryBytes(): Readonly<{ steadyGpu: number; peakCpuAndGpu: number }> {
    if (
      this.projectionStrategyValue === 'vertex' ||
      (isAutomaticProjectionStrategy(this.projectionStrategyValue) &&
        this.automaticProjectionStrategy !== 'compute')
    ) {
      return { steadyGpu: 0, peakCpuAndGpu: 0 };
    }
    return this.projectionStrategyValue.estimateMemoryBytes(this.capacity);
  }

  /** Asynchronously reads the last GPU-visible count for benchmark diagnostics. */
  async readGpuVisibleSplatCount(): Promise<number | null> {
    const pipeline = this.projectedPipeline;
    return pipeline ? await pipeline.readVisibleCount() : null;
  }

  /** GPU submission counters for projection benchmark attribution. */
  get projectionDispatchCounts(): Readonly<{
    projection: number;
    cull: number;
    sort: number;
  }> {
    const projection = this.projectedPipeline?.projectionDispatches ?? 0;
    const sort = this.projectedSorter?.submissionCount ?? 0;
    return { projection, cull: projection, sort };
  }

  /**
   * Replaces the sorter without reloading scene data. The latest request wins.
   * Resolves once selected, with the new sort submitted on the next update,
   * even at rest.
   */
  async setSortStrategy(strategy: SplatSortStrategy): Promise<void> {
    assertSplatSortStrategy(strategy, 'SplatMesh.setSortStrategy');
    if (this.storageModeValue === 'render-only' && strategy === 'worker') {
      throw new Error('SplatMesh.setSortStrategy: worker sorting requires editable CPU storage.');
    }
    if (this.disposed || strategy === this.sortStrategyValue) return;
    this.invalidateWorkerPublications();
    const wasCpu = this.usesCpuDrawList();
    this.setComputeProjectionActive(false);
    this.sorter?.dispose();
    this.sorter = null;
    this.projectedSorter?.dispose();
    this.projectedSorter = null;
    this.projectedPipeline?.dispose();
    this.projectedPipeline = null;
    this.sortStrategyValue = strategy;
    const isWebGPU =
      (this.lastRenderer?.backend as { isWebGPUBackend?: boolean } | undefined)?.isWebGPUBackend ===
      true;
    if (isWebGPU && strategy !== 'worker') this.workerPublicationEnabled = false;
    if (wasCpu !== this.usesCpuDrawList()) {
      this.drawListSorted = false;
      this.rebuildActiveList();
    }
    this.invalidateSort();
  }

  /**
   * Changes contribution culling without changing scene data or persisted
   * settings.
   *
   * Mutator convention: state that is plain data is a property (get/set pair);
   * a `setX` method exists where the write has behavior - this one rebuilds the
   * material graph, {@link StreamedSplatMesh.setBudget} returns its clamp.
   * Every mutator has a matching readable property.
   */
  setPerformanceProfile(profile: SplatPerformanceProfile): void {
    if (profile === this.performanceProfileValue) return;
    this.performanceProfileValue = profile;
    this.resetProjectedPipeline();
    // `rebuildGraph`, not a bare `buildMaterial`: three's render-object cache
    // only recompiles when `material.version` changes, so the new culls would
    // otherwise never reach the GPU after the first draw.
    this.rebuildGraph();
  }

  /**
   * Gaussian cutoff radius currently in effect, in standard deviations.
   * Resolved at construction, or the last {@link setMaxStdDev} value.
   */
  get maxStdDev(): number {
    return this.maxStdDevValue;
  }

  /**
   * Changes the Gaussian cutoff without changing scene data.
   *
   * Lowering it shrinks every quad and is the main fill-rate lever in a busy
   * view; raising it restores the faint outer tail. Rebuilds the material
   * graph, same convention as {@link setPerformanceProfile}.
   */
  setMaxStdDev(value: number): void {
    const next = validateMaxStdDev(value);
    if (next === undefined || next === this.maxStdDevValue) return;
    this.maxStdDevValue = next;
    this.resetProjectedPipeline();
    this.cachedUnifiedView = null;
    // See `setPerformanceProfile`: the cutoff lives in the compiled shader.
    this.rebuildGraph();
  }

  /**
   * Copies a decoded scene (or chunk) into the pool and activates it.
   * Ranges are row-aligned in the pool textures, so each allocation may
   * round up to the next multiple of the texture width internally.
   *
   * @returns A handle to pass to {@link removeRange}.
   * @throws {Error} when the remaining pool capacity cannot fit the range, or
   *   when the range would push this mesh past its own `capacity` of active
   *   splats. A mesh on a shared pool sizes its draw list by its own
   *   `{ capacity }`, not by the pool, so the latter can fail long before the
   *   pool runs out of rows. Either way nothing is allocated.
   */
  appendRange(data: SplatData): SplatRange {
    this.assertEditableStorage('appendRange');
    return this.appendRangeWithState(data, true);
  }

  /** Appends uploaded data without exposing it to draw/sort until activated. */
  protected appendInactiveRange(data: SplatData): SplatRange {
    return this.appendRangeWithState(data, false);
  }

  /** Appends data into a fixed-capacity inactive range. */
  protected appendInactivePage(data: SplatData, capacity: number): SplatRange {
    return this.appendRangeWithState(data, false, capacity);
  }

  /** Reserves an inactive pool range whose data can be filled over multiple frames. */
  protected reserveInactiveRange(count: number): SplatRange {
    if (!Number.isInteger(count) || count < 0) {
      throw new RangeError('SplatMesh.reserveInactiveRange: count must be a non-negative integer.');
    }
    if (count === 0) {
      const empty: SplatRange = Object.freeze({ count: 0 });
      this.ranges.set(empty, { startRow: 0, rowCount: 0, start: 0, count: 0, active: false });
      return empty;
    }
    // Inactive rows take no draw slots yet, but a range wider than the whole
    // draw list could never be activated: refuse it before touching the pool.
    this.assertDrawCapacity('reserveInactiveRange', count, 0);
    const width = SplatMesh.DATA_TEXTURE_WIDTH;
    const rowCount = Math.ceil(count / width);
    const startRow = allocateRowSpan(this.freeRowSpans, rowCount, this.poolRows);
    const start = startRow * width;
    const handle: SplatRange = Object.freeze({ count });
    this.ranges.set(handle, { startRow, rowCount, start, count, active: false });
    this.heldRows += rowCount;

    // A reused row may retain channel values from its previous occupant.
    for (const channel of this.channels.values()) {
      channel.backing.fill(channel.fill, start, start + rowCount * width);
      channel.pendingRows.push({ start: startRow, count: rowCount });
    }
    return handle;
  }

  /** Writes one contiguous segment of a reserved inactive range. */
  protected writeInactiveRange(handle: SplatRange, data: SplatData, offset: number): void {
    const record = this.ranges.get(handle);
    if (!record) throw new Error('SplatMesh.writeInactiveRange: unknown range handle.');
    if (record.active) throw new Error('SplatMesh.writeInactiveRange: range is already active.');
    if (!Number.isInteger(offset) || offset < 0 || offset + data.count > record.count) {
      throw new RangeError('SplatMesh.writeInactiveRange: write exceeds the reserved range.');
    }
    if (data.count === 0) return;
    this.warnOnIgnoredSh(data, 'writeInactiveRange');

    const destination = record.start + offset;
    this.writeSplatRows(destination, data);

    const width = SplatMesh.DATA_TEXTURE_WIDTH;
    const firstRow = Math.floor(destination / width);
    const lastRow = Math.floor((destination + data.count - 1) / width);
    this.markRowsWritten(firstRow, lastRow - firstRow + 1);
    _appendBox.setFromArray(data.positions);
    this.localBounds.union(_appendBox);
    this.boundsDirty = true;
  }

  /**
   * Overwrites splats at `offset` within a range **in place** - unlike
   * {@link writeInactiveRange} this allows an *active* range, so the frontier
   * page table can page individual slots of its always-active slab. Queues the
   * touched rows for upload; the caller must {@link invalidateSort} once per
   * batch since splat depths changed.
   */
  protected overwriteRangeData(handle: SplatRange, data: SplatData, offset: number): void {
    const record = this.ranges.get(handle);
    if (!record) throw new Error('SplatMesh.overwriteRangeData: unknown range handle.');
    if (!Number.isInteger(offset) || offset < 0 || offset + data.count > record.count) {
      throw new RangeError('SplatMesh.overwriteRangeData: write exceeds the range.');
    }
    if (data.count === 0) return;
    this.warnOnIgnoredSh(data, 'overwriteRangeData');
    const destination = record.start + offset;
    this.writeSplatRows(destination, data);
    const width = SplatMesh.DATA_TEXTURE_WIDTH;
    const firstRow = Math.floor(destination / width);
    const lastRow = Math.floor((destination + data.count - 1) / width);
    this.markRowsWritten(firstRow, lastRow - firstRow + 1);
    // Sparse pager runs are often just one splat. Accumulate scalars instead
    // of rebuilding a temporary box through Vector3 calls for every run.
    const min = this.localBounds.min;
    const max = this.localBounds.max;
    let minX = min.x;
    let minY = min.y;
    let minZ = min.z;
    let maxX = max.x;
    let maxY = max.y;
    let maxZ = max.z;
    const positions = data.positions;
    for (let i = 0; i < positions.length; i += 3) {
      const x = positions[i] as number;
      const y = positions[i + 1] as number;
      const z = positions[i + 2] as number;
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      minZ = Math.min(minZ, z);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);
      maxZ = Math.max(maxZ, z);
    }
    min.set(minX, minY, minZ);
    max.set(maxX, maxY, maxZ);
    this.boundsDirty = true;
    // Only writes to the selected cut invalidate unified gather/sort. RAD
    // stages new candidates in inactive slots over many batches; invalidating
    // here for those writes repeatedly gathers and sorts the unchanged display.
    // replaceActiveIndices invalidates when the completed candidate is selected.
    // Active survivor rewrites still invalidate even when the count is unchanged.
    if (this.tracksActivePoolSlots()) {
      for (let index = destination; index < destination + data.count; index++) {
        if (this.activeSlotByPoolIndex[index] !== 0xffffffff) {
          this.contentRevision++;
          break;
        }
      }
    }
  }

  /**
   * {@link overwriteRangeData} for the core attributes only: centers, colors
   * (with opacity) and covariances are written in place and their rows queued
   * for the core textures, while the splats' packed SH words stay as they are
   * and are not re-uploaded. For animated content whose view-dependent color
   * is fixed while it moves (a 4DGS clip within one section), this saves the
   * larger half of every frame's upload. `data.shPacked` is ignored. The
   * caller must {@link invalidateSort} once per batch.
   */
  protected overwriteRangeCore(handle: SplatRange, data: SplatData, offset: number): void {
    const record = this.ranges.get(handle);
    if (!record) throw new Error('SplatMesh.overwriteRangeCore: unknown range handle.');
    if (!Number.isInteger(offset) || offset < 0 || offset + data.count > record.count) {
      throw new RangeError('SplatMesh.overwriteRangeCore: write exceeds the range.');
    }
    if (data.count === 0) return;
    const destination = record.start + offset;
    this.writeSplatRows(destination, data, false);
    const width = SplatMesh.DATA_TEXTURE_WIDTH;
    const firstRow = Math.floor(destination / width);
    const rowCount = Math.floor((destination + data.count - 1) / width) - firstRow + 1;
    // The CPU-ordered worker path snapshots whole rows; it gains nothing here.
    if (this.workerPublicationEnabled) this.markRowsWritten(firstRow, rowCount);
    else this.pendingCoreOnlyRows.push({ start: firstRow, count: rowCount });
    _appendBox.setFromArray(data.positions);
    this.localBounds.union(_appendBox);
    this.boundsDirty = true;
    if (record.active) this.contentRevision++;
  }

  /**
   * Existing CPU mirrors and absolute pool start for an owned range.
   * @internal
   */
  protected poolRangeBacking(handle: SplatRange): {
    readonly start: number;
    readonly backing: SplatPoolBacking;
  } {
    const record = this.ranges.get(handle);
    if (!record) throw new Error('SplatMesh.poolRangeBacking: unknown range handle.');
    return { start: record.start, backing: this.backing };
  }

  /**
   * Zeros splats `[offset, offset + count)` of a range so they draw nothing
   * (zero covariance → degenerate quad, zero color). Used to free frontier slab
   * slots that leave the frontier. Queues the rows for upload.
   */
  protected degenerateRange(handle: SplatRange, offset: number, count: number): void {
    const record = this.ranges.get(handle);
    if (!record) throw new Error('SplatMesh.degenerateRange: unknown range handle.');
    if (count <= 0) return;
    if (!Number.isInteger(offset) || offset < 0 || offset + count > record.count) {
      throw new RangeError('SplatMesh.degenerateRange: range out of bounds.');
    }
    const start = record.start + offset;
    const { centers, colors, covarianceA, covarianceB } = this.backing;
    centers.fill(0, start * 4, (start + count) * 4);
    colors.fill(0, start * 4, (start + count) * 4);
    covarianceA.fill(0, start * 4, (start + count) * 4);
    covarianceB.fill(0, start * 4, (start + count) * 4);
    const width = SplatMesh.DATA_TEXTURE_WIDTH;
    const firstRow = Math.floor(start / width);
    const lastRow = Math.floor((start + count - 1) / width);
    this.markRowsWritten(firstRow, lastRow - firstRow + 1);
    this.contentRevision++;
  }

  /**
   * Copies one chunk's splats into the pool's backing arrays at `destination`.
   * Shared by the append and staged-write paths, which differ only in where
   * the rows come from and when they are activated.
   */
  private writeSplatRows(destination: number, data: SplatData, withPackedSh = true): void {
    const { centers, colors, covarianceA, covarianceB } = this.backing;
    writeSplatColors(this.centersTexture, colors, destination, data.colors, data.count);
    // Everything loop-invariant is hoisted into locals, including the two
    // optional arrays. `data` reaches here from several construction sites with
    // different shapes (sliced chunks, worker paging plans, whole SplatData), so
    // reading `data.positions` / `data.frontierParent` *inside* the loop makes
    // those megamorphic property loads - measured at ~5k splats/ms, where a
    // 600k-splat paging plan cost ~139 ms of one frame. The body below touches
    // only locals and typed arrays.
    const count = data.count;
    const positions = data.positions;
    const covariances = data.covariances;
    const labels = this.shEnabled && data.sh ? data.sh.labels : null;
    // covarianceB.w is otherwise unused; the frontier cut packs each splat's
    // signed `parent_size` here (0 = unwritten, treated as a root).
    const frontierParent = data.frontierParent ?? null;
    for (let i = 0; i < count; i++) {
      const p = (destination + i) * 4;
      const p3 = i * 3;
      const p6 = i * 6;
      centers[p + 0] = positions[p3 + 0] as number;
      centers[p + 1] = positions[p3 + 1] as number;
      centers[p + 2] = positions[p3 + 2] as number;
      covarianceA[p + 0] = covariances[p6 + 0] as number;
      covarianceA[p + 1] = covariances[p6 + 1] as number;
      covarianceA[p + 2] = covariances[p6 + 2] as number;
      covarianceA[p + 3] = covariances[p6 + 3] as number;
      covarianceB[p + 0] = covariances[p6 + 4] as number;
      covarianceB[p + 1] = covariances[p6 + 5] as number;
      covarianceB[p + 2] = labels ? (labels[i] as number) : 0;
      covarianceB[p + 3] = frontierParent ? (frontierParent[i] as number) : 0;
    }
    if (withPackedSh) this.writePackedSh(destination, data);
  }

  /**
   * Scatters a chunk's packed SH words into the per-group pool textures.
   *
   * A chunk without SH still writes: pool rows are reused, so leaving the
   * previous occupant's words behind would give a DC-only chunk somebody
   * else's view-dependent color. Zero is not neutral (the range is signed and
   * rarely symmetric), so the code for "0.0" in this scene's range is.
   */
  private writePackedSh(destination: number, data: SplatData): void {
    if (this.packedShBands === 0) return;
    const groups = this.backing.shPacked;
    const wanted = shCoefficientCount(this.packedShBands);
    const source = data.shPacked;

    if (source && source.bands === this.packedShBands) {
      this.applyShRange(source);
      // A chunk quantized against a different range than the scene's (a SOG
      // chunk measures its own extent) is requantized into the scene
      // range word-by-word, so every splat decodes through the one pool
      // uniform. When the ranges already match (LCC/`.rad`, or the range-setting
      // first chunk) this is a verbatim copy.
      const target = this.currentShRange();
      const requantize = target !== null && !packedRangesEqual(source.range, target);
      let lookup = requantize ? this.shRequantizationLookups.get(source.range) : undefined;
      if (requantize && !lookup) {
        lookup = createShRequantizationLookup(source.range, target);
        this.shRequantizationLookups.set(source.range, lookup);
      }
      for (let i = 0; i < data.count; i++) {
        for (let c = 0; c < wanted; c++) {
          const word = source.packed[i * wanted + c] as number;
          (groups[c >> 2] as Uint32Array)[(destination + i) * 4 + (c & 3)] = lookup
            ? (lookup[0][word & 0x7ff] as number) |
              (lookup[1][(word >>> 11) & 0x3ff] as number) |
              (lookup[2][word >>> 21] as number)
            : word;
        }
      }
      return;
    }
    // Before the range locks, the neutral word is unknowable (word 0 decodes
    // to `range.min` once a range exists - not 0.0). Write 0 for now and
    // remember to backfill every pre-lock row when the first SH chunk arrives.
    if (!this.shRangeSet) this.wrotePreLockNeutralSh = true;
    const neutral = this.neutralShWord();
    for (let i = 0; i < data.count; i++) {
      for (let c = 0; c < wanted; c++) {
        (groups[c >> 2] as Uint32Array)[(destination + i) * 4 + (c & 3)] = neutral;
      }
    }
  }

  /**
   * Adopts the first packed-SH chunk's dequantization range as the scene's one
   * pool uniform. LCC/`.rad` chunks already share one range; a streamed SOG
   * chunk measures its own extent, so later chunks are requantized into this
   * one at write time ({@link writePackedSh}) rather than ignored.
   */
  private applyShRange(source: NonNullable<SplatData['shPacked']>): void {
    if (this.shRangeSet) return;
    this.shRange.min.value.set(source.range.min[0], source.range.min[1], source.range.min[2]);
    this.shRange.max.value.set(source.range.max[0], source.range.max[1], source.range.max[2]);
    this.shRangeSet = true;

    // SH-less chunks appended before this lock were filled with word 0, which
    // now decodes to `range.min` in every channel - garbage view-dependent
    // color. Every pre-lock write was such a fill (an SH chunk would have
    // locked the range itself), so refilling the whole pool with the real
    // neutral word is correct even across compactions; the range-setting
    // chunk overwrites its own rows right after this. One-time, and only in
    // mixed captures where an SH-less chunk lands first.
    if (this.wrotePreLockNeutralSh) {
      const neutral = this.neutralShWord();
      for (const group of this.backing.shPacked) group.fill(neutral);
      this.markRowsWritten(0, this.poolRows);
      this.wrotePreLockNeutralSh = false;
    }
  }

  /** The scene's locked packed-SH range as a plain tuple, or null if unset. */
  protected currentShRange(): ShRange | null {
    if (!this.shRangeSet) return null;
    const { min, max } = this.shRange;
    return {
      min: [min.value.x, min.value.y, min.value.z],
      max: [max.value.x, max.value.y, max.value.z],
    };
  }

  /** The packed word decoding to 0 in every channel under the scene's range. */
  private neutralShWord(): number {
    const range = this.currentShRange();
    if (!range) return 0;
    return neutralShWordFor(range);
  }

  /** Warns once per call site when a source's SH cannot be stored. */
  private warnOnIgnoredSh(data: SplatData, method: string): void {
    if (data.sh && !this.isStatic) {
      warn(
        `SplatMesh.${method}: palette shN data on appended ranges is ignored in dynamic-capacity mode ` +
          '(per-file palettes cannot be merged into a shared pool).',
      );
    }
    if (data.shPacked && this.packedShBands === 0 && !this.packedShDowngraded) {
      warn(
        `SplatMesh.${method}: per-splat SH was supplied but the pool has none allocated ` +
          (this.isStatic
            ? '(the static source had no `shPacked` at construction).'
            : '(construct the mesh with `shBands` to store it).'),
      );
    }
  }

  /** Atomically includes or excludes a resident range on the next active-list rebuild. */
  protected setRangeActive(handle: SplatRange, active: boolean): void {
    const record = this.ranges.get(handle);
    if (!record) throw new Error('SplatMesh.setRangeActive: unknown range handle.');
    if (record.active === active) return;
    // `activateRecord` validates draw capacity before touching anything, so
    // flip the flag only once it has succeeded.
    if (active) this.activateRecord(record);
    else this.deactivateRecord(record);
    record.active = active;
    this.contentRevision++;
  }

  /**
   * Activates only the first `prefix` splats of a range (see
   * {@link RangeRecord.activePrefix}). The page-table slab keeps its used slots
   * densely packed at the front, so this bounds per-frame sorting and vertex
   * work to the *drawn* frontier instead of the whole pool-sized slab. Write
   * APIs (`overwriteRangeData` / `degenerateRange`) still address the full range.
   */
  protected setRangeActivePrefix(handle: SplatRange, prefix: number): void {
    const record = this.ranges.get(handle);
    if (!record) throw new Error('SplatMesh.setRangeActivePrefix: unknown range handle.');
    const next = Math.max(0, Math.min(record.count, Math.floor(prefix)));
    const current = record.active ? (record.activePrefix ?? record.count) : 0;
    if (next === current) return;
    // The old prefix leaves the active list before the new one joins it, so
    // validate the resulting count up front: a failure here must leave the
    // record exactly as it was.
    this.assertDrawCapacity('setRangeActivePrefix', next, this.activeCount - current);
    // Remove the old prefix from the active list, then re-add at the new length.
    if (record.active) {
      this.deactivateRecord(record);
      record.active = false;
    }
    record.activePrefix = next;
    if (next > 0) {
      record.active = true;
      this.activateRecord(record);
    }
    this.contentRevision++;
  }

  /**
   * Replaces the drawn pool indices for an immutable static hierarchy.
   *
   * This is intentionally narrower than the range API: subclasses may select
   * an arbitrary hierarchy frontier, but the referenced pool rows must remain
   * resident for the lifetime of the mesh.
   */
  protected replaceActiveIndices(indices: Uint32Array): number {
    const source = this.sourceIndexAttribute.array as Uint32Array;
    if (indices.length > source.length) {
      throw new RangeError('SplatMesh.replaceActiveIndices: frontier exceeds pool capacity.');
    }

    const previousCount = this.activeCount;
    let updateRanges = activeListChangedRanges(source, indices, previousCount);
    const changedBytes = updateRanges.reduce(
      (bytes, range) => bytes + range.count * Uint32Array.BYTES_PER_ELEMENT,
      0,
    );
    const useFullRange =
      updateRanges.length > MAX_ACTIVE_LIST_UPDATE_RANGES ||
      changedBytes > MAX_ACTIVE_LIST_UPDATE_BYTES;
    if (useFullRange) {
      updateRanges =
        Math.max(previousCount, indices.length) > 0
          ? [{ start: 0, count: Math.max(previousCount, indices.length) }]
          : [];
    }

    const trackActivePoolSlots = this.tracksActivePoolSlots();
    if (!trackActivePoolSlots) {
      source.set(indices);
      this.activeCount = indices.length;
      if (useFullRange) {
        this.sourceIndexAttribute.clearUpdateRanges();
        this.splatIndexAttribute.clearUpdateRanges();
      }
      this.commitActiveListMutationRanges(updateRanges);
      this.queryEpoch++;
      this.contentRevision++;
      return this.activeListVersion;
    }
    this.clearActiveSlotMap(source, previousCount);
    for (let slot = 0; slot < indices.length; slot++) {
      const poolIndex = indices[slot] as number;
      if (poolIndex >= this.pool.capacity) {
        throw new RangeError(
          'SplatMesh.replaceActiveIndices: frontier contains an invalid pool index.',
        );
      }
      if (trackActivePoolSlots && this.activeSlotByPoolIndex[poolIndex] !== 0xffffffff) {
        throw new Error(
          'SplatMesh.replaceActiveIndices: frontier contains duplicate pool indices.',
        );
      }
      source[slot] = poolIndex;
      if (trackActivePoolSlots) this.activeSlotByPoolIndex[poolIndex] = slot;
    }

    this.activeCount = indices.length;
    if (useFullRange) {
      this.sourceIndexAttribute.clearUpdateRanges();
      this.splatIndexAttribute.clearUpdateRanges();
    }
    this.commitActiveListMutationRanges(updateRanges);
    this.queryEpoch++;
    this.contentRevision++;
    return this.activeListVersion;
  }

  /** Whether arbitrary active-index replacements need a reverse pool-slot map. */
  protected tracksActivePoolSlots(): boolean {
    return true;
  }

  /** @internal Hands the worker publication to `unified/pooled`. */
  adoptPooledPublication(owner: object): PooledPublication {
    // The owner captures this mesh's pending rows (without indices: it reads
    // the live list itself), queues or restores them around its combined
    // worker sort, and publishes them in the frame it installs that order.
    if (this.pooledOwner && this.pooledOwner !== owner) {
      throw new Error('SplatMesh: already drawn by another pooled unified mesh.');
    }
    this.pooledOwner = owner;
    this.invalidateWorkerPublications();
    this.enableWorkerPublicationBoundary();
    return {
      capture: () => this.captureWorkerPublication(false),
      queue: (id) => {
        this.queueWorkerPublication(id, EMPTY_INDICES);
        return this.workerPublicationPending?.snapshot.generation === id;
      },
      restore: (id) => this.restoreWorkerPublication(id),
      discard: () => this.invalidateWorkerPublications(),
      publish: (renderer) => {
        const pending = this.workerPublicationPending !== null;
        this.prepareWorkerPublication(renderer, true);
        // The owner draws these rows; this mesh's own list stays empty.
        (this.geometry as THREE.InstancedBufferGeometry).instanceCount = 0;
        return pending;
      },
      release: () => {
        if (this.pooledOwner !== owner) return;
        this.pooledOwner = null;
        this.invalidateWorkerPublications();
        this.publishedActiveCount = 0;
        (this.geometry as THREE.InstancedBufferGeometry).instanceCount = 0;
        this.sortedActiveListVersion = -1;
        this.invalidateSort();
      },
    };
  }

  /** Called when a matching order has been installed and is ready to draw. */
  protected onActiveListReady(_activeListVersion: number): void {}

  /** Called from a microtask after the matching order has actually rendered. */
  protected onActiveListRendered(_activeListVersion: number): void {}

  /**
   * Called when unified rendering tried to publish an older active list.
   * The in-flight candidate stays queued; a later matching gather/sort acks it.
   */
  protected onActiveListSuperseded(_activeListVersion: number): void {}

  /**
   * Unified rendering has submitted this mesh's current indices with a matching
   * sort. Receipt of a source view is not, by itself, publication.
   *
   * A token that does not match the live active list is ignored. Subclasses
   * must not drop the in-flight candidate: the next matching unified frame
   * still has to acknowledge that live generation.
   */
  notifyUnifiedPublication(activeListVersion = this.activeListVersion): void {
    if (this.disposed) return;
    if (activeListVersion !== this.activeListVersion) {
      this.onActiveListSuperseded(activeListVersion);
      return;
    }
    this.onActiveListRendered(activeListVersion);
  }

  /** Fast identity-frontier variant that avoids allocating a large index array. */
  protected replaceActivePrefix(count: number): void {
    const source = this.sourceIndexAttribute.array as Uint32Array;
    const next = Math.max(0, Math.min(source.length, Math.floor(count)));
    const previousCount = this.activeCount;
    this.clearActiveSlotMap(source, previousCount);
    for (let index = 0; index < next; index++) {
      source[index] = index;
      this.activeSlotByPoolIndex[index] = index;
    }
    this.activeCount = next;
    this.commitActiveListMutation(0, Math.max(previousCount, next));
    this.queryEpoch++;
    this.contentRevision++;
  }

  /** Replaces a static mesh's resident cut without increasing its fixed pool allocation. */
  protected replaceStaticData(data: SplatData): void {
    if (!this.isStatic || !this.staticRange) {
      throw new Error('SplatMesh.replaceStaticData: mesh was not constructed from static data.');
    }
    if (data.count > this.capacity) {
      throw new RangeError('SplatMesh.replaceStaticData: cut exceeds pool capacity.');
    }
    this.overwriteRangeData(this.staticRange, data, 0);
    this.setRangeActivePrefix(this.staticRange, data.count);
    this.invalidateSort();
  }

  private appendRangeWithState(
    data: SplatData,
    active: boolean,
    reservedCount = data.count,
  ): SplatRange {
    if (!Number.isInteger(reservedCount) || reservedCount < data.count) {
      throw new RangeError('SplatMesh.appendRange: reserved capacity must fit the data.');
    }
    if (data.count === 0) {
      // Zero rows must not touch the free list: allocateRows(0) would return
      // a span start without consuming it, and the matching removeRange would
      // push a degenerate zero-count span.
      const empty: SplatRange = Object.freeze({ count: 0 });
      this.ranges.set(empty, { startRow: 0, rowCount: 0, start: 0, count: 0, active });
      return empty;
    }
    // The pool's row allocator only knows about rows. Draw slots are per mesh,
    // so a shared-pool mesh can run out of them while the pool still has room;
    // `activateRecord` would then overflow `sourceIndex` after the rows, the
    // range record and the channel fills were already committed. Fail here,
    // before any of that, so a rejected append leaves no orphan record.
    this.assertDrawCapacity('appendRange', reservedCount, active ? this.activeCount : 0);
    const width = SplatMesh.DATA_TEXTURE_WIDTH;
    const rowCount = Math.ceil(reservedCount / width);
    const startRow = allocateRowSpan(this.freeRowSpans, rowCount, this.poolRows);
    const start = startRow * width;

    this.warnOnIgnoredSh(data, 'appendRange');
    this.writeSplatRows(start, data);
    // Rows shared with removed ranges may hold stale splats past
    // data.count; they are inactive (not in sourceIndex), so harmless.

    const handle: SplatRange = Object.freeze({ count: reservedCount });
    const record: RangeRecord = { startRow, rowCount, start, count: reservedCount, active };
    this.ranges.set(handle, record);
    this.heldRows += rowCount;
    this.markRowsWritten(startRow, rowCount);

    // Reset per-splat channels for the allocated rows. Rows reused from a
    // removed range still hold the previous occupant's channel values, and
    // nothing else clears them - without this, a new chunk landing on old rows
    // renders wearing the old chunk's mask ("ghost paint").
    for (const channel of this.channels.values()) {
      channel.backing.fill(channel.fill, start, start + rowCount * width);
      channel.pendingRows.push({ start: startRow, count: rowCount });
    }

    _appendBox.setFromArray(data.positions);
    this.localBounds.union(_appendBox);
    this.boundsDirty = true;

    if (active) this.activateRecord(record);
    if (active) this.contentRevision++;
    return handle;
  }

  /**
   * Deactivates a previously appended range and frees its pool rows for
   * reuse. The bounding sphere used for depth quantization stays a
   * conservative superset until new ranges grow it again.
   */
  removeRange(handle: SplatRange): void {
    this.assertEditableStorage('removeRange');
    const record = this.ranges.get(handle);
    if (!record) throw new Error('SplatMesh.removeRange: unknown range handle.');
    if (record.active) this.deactivateRecord(record);
    this.ranges.delete(handle);
    if (record.rowCount > 0) {
      this.freeRowSpans = releaseRowSpan(this.freeRowSpans, record.startRow, record.rowCount);
      this.heldRows -= record.rowCount;
    }
    if (record.active) this.contentRevision++;
  }

  /** Maximum number of splats the pool can hold (row-aligned internally). */
  get capacity(): number {
    return this.poolRows * SplatMesh.DATA_TEXTURE_WIDTH;
  }

  /** Number of splats currently active (drawn and depth-sorted). */
  get activeSplatCount(): number {
    return this.activeCount;
  }

  /** @internal {@link SplatBudgetTenant}: the splats this mesh holds for its scene budget. */
  get budgetedSplatCount(): number {
    return this.staticRange ? (this.ranges.get(this.staticRange)?.count ?? 0) : 0;
  }

  /** @internal {@link SplatBudgetTenant}: whether {@link shrinkToBudget} can free splats. */
  get budgetShrinkable(): boolean {
    const record = this.staticRange ? this.ranges.get(this.staticRange) : undefined;
    return (
      this.staticDrawOrder !== null &&
      record !== undefined &&
      record.start === 0 &&
      !this.disposed &&
      this.pooledOwner === null &&
      this.pool.tenantCount === 1 &&
      !this.pool.cpuMirrorsReleased
    );
  }

  /**
   * @internal {@link SplatBudgetTenant}: shrinks a budgeted static mesh to its
   * `count` most visible splats - a prefix of its {@link SplatData.drawOrder} -
   * and reallocates its pool textures and CPU backing at the smaller size.
   * Returns the count it now holds, unchanged when it cannot shrink (no draw
   * order, a shared or render-only pool, a subclass). Lossy and synchronous;
   * the per-mesh draw-list attributes keep their original size.
   */
  shrinkToBudget(count: number): number {
    const current = this.budgetedSplatCount;
    const target = Math.max(0, Math.min(current, Math.floor(count)));
    const order = this.staticDrawOrder;
    const record = this.staticRange ? this.ranges.get(this.staticRange) : undefined;
    if (target >= current || !this.budgetShrinkable || !order || !record) return current;

    // Kept rows keep their pool order, packed to the front: neighbours stay
    // neighbours for the gather, and the importance order survives as a
    // re-indexed prefix for the next shrink.
    const rank = new Uint32Array(current).fill(0xffffffff);
    for (let i = 0; i < target; i++) rank[order[i] as number] = 0;
    let kept = 0;
    for (let row = 0; row < current; row++) if (rank[row] === 0) rank[row] = kept++;
    const packRows = (array: Float32Array | Uint8Array | Uint32Array, stride: number): void => {
      for (let row = 0; row < current; row++) {
        const to = rank[row] as number;
        if (to === 0xffffffff || to === row) continue;
        const from = row * stride;
        const dest = to * stride;
        for (let k = 0; k < stride; k++) array[dest + k] = array[from + k] as number;
      }
    };
    const backing = this.backing;
    packRows(backing.centers, 4);
    packRows(backing.colors, 4);
    packRows(backing.covarianceA, 4);
    packRows(backing.covarianceB, 4);
    for (const group of backing.shPacked) packRows(group, 4);
    for (const channel of this.channels.values()) packRows(channel.backing, 1);
    const nextOrder = new Uint32Array(target);
    for (let i = 0; i < target; i++) nextOrder[i] = rank[order[i] as number] as number;

    // Reallocate: the pool (and each channel) keeps only the rows still used.
    const width = SplatMesh.DATA_TEXTURE_WIDTH;
    const rows = Math.max(1, Math.ceil(target / width));
    this.pool.shrinkRows(rows);
    for (const channel of this.channels.values()) {
      channel.backing = channel.backing.slice(0, rows * width);
      resizeDataTexture(channel.texture, channel.backing, width, rows);
      channel.pendingRows = [];
    }
    if (this.poolFloatTextures === 'float16') this.syncHalfFloatPoolImages();
    record.count = target;
    // The record keeps the pool's last row even when empty, so every row
    // stays accounted to a tenant.
    record.rowCount = rows;
    this.staticDrawOrder = nextOrder;

    // Every image was replaced and re-uploads whole; queued row copies and
    // in-flight worker snapshots describe the old layout.
    this.invalidateWorkerPublications(false);
    this.pendingUploadRows = [];
    this.pendingCoreOnlyRows = [];
    // The worker sorter mirrors centers by pool index; resend the new rows.
    if (this.workerPublicationEnabled && target > 0) this.markRowsWritten(0, rows);
    this.shCache?.invalidate();
    this.invalidateProjectedSortCache();
    this.rebuildActiveList();
    // The order currently drawn indexes the old layout. Draw nothing until a
    // sort over the new list lands, rather than the wrong splats.
    if (this.gpuDrawListHeld || this.workerPublicationEnabled) {
      this.publishedActiveCount = 0;
      (this.geometry as THREE.InstancedBufferGeometry).instanceCount = 0;
    }
    this.queryEpoch++;
    this.contentRevision++;
    return target;
  }

  /**
   * Draw slots this mesh owns: the most splats it can have active at once.
   * Sized from the `{ capacity }` the mesh was constructed with (rounded up to
   * whole rows), which on a shared pool is smaller than {@link capacity}.
   * Subclasses that decide whether data can ever fit must check this, not
   * {@link capacity}: appends past it throw.
   */
  protected get drawCapacity(): number {
    return this.sourceIndexAttribute.array.length;
  }

  /**
   * Throws before any state changes when `count` more active splats on top of
   * `activeCount` would overflow this mesh's draw list. Validation only: the
   * per-mesh `sourceIndex` / `splatIndex` attributes never grow after
   * construction.
   */
  private assertDrawCapacity(method: string, count: number, activeCount = this.activeCount): void {
    const limit = this.drawCapacity;
    if (activeCount + count <= limit) return;
    const pool = this.capacity;
    throw new Error(
      `SplatMesh.${method}: capacity exceeded - ${count} splats on top of ${activeCount} ` +
        `already active would overflow this mesh's capacity of ${limit}.` +
        (pool !== limit
          ? ` The limit is the \`{ capacity }\` this mesh was constructed with, ` +
            `not the ${pool}-splat shared pool it draws from.`
          : ''),
    );
  }

  /**
   * Returns this mesh's current pool state for an internal unified gather.
   * Call {@link update} first for streamed sources so the active list reflects
   * the current LOD cut. Consumers must treat the returned GPU resources as
   * read-only; range lifecycle remains owned by this mesh.
   *
   * @experimental The raw GPU resource layout may change in a minor release.
   */
  getUnifiedSourceView(): UnifiedSourceView {
    this.updateWorldMatrix(true, false);
    this.refreshSortBounds();
    // The view is rebuilt only when something it reflects actually changed;
    // a steady frame returns the cached object (and its world-bounds sphere)
    // instead of re-deriving both per source per frame. Identity checks on the
    // GPU resources keep the cache safe against texture/graph replacement even
    // if a future mutation path forgets to bump a revision.
    const cached = this.cachedUnifiedView;
    if (
      cached !== null &&
      cached.contentRevision === this.contentRevision &&
      cached.graphRevision === this.graphRevision &&
      cached.activeCount === this.activeCount &&
      cached.activeListVersion === this.activeListVersion &&
      cached.sh === this.materialInputs.sh &&
      cached.modifiers === this.modifierList &&
      cached.hasSourcePlacement === (this.perSourceSort !== null) &&
      cached.centersTexture === this.centersTexture &&
      cached.colorsTexture === this.materialInputs.textures.colorsTexture &&
      cached.minPixelSize === this.minPixelSize &&
      cached.minContribution === this.minContribution &&
      cached.revealMultiplier === this.revealMultiplier.value &&
      this.cachedUnifiedViewMatrixWorld.equals(this.matrixWorld) &&
      this.cachedUnifiedViewLocalBounds.equals(this.boundingSphereLocal)
    ) {
      return cached;
    }
    this.cachedUnifiedViewMatrixWorld.copy(this.matrixWorld);
    this.cachedUnifiedViewLocalBounds.copy(this.boundingSphereLocal);
    this.cachedUnifiedViewWorldBounds.copy(this.boundingSphereLocal).applyMatrix4(this.matrixWorld);
    this.cachedUnifiedView = {
      capacity: this.capacity,
      sourceIndex: this.sourceIndexAttribute,
      activeCount: this.activeCount,
      activeListVersion: this.activeListVersion,
      centersTexture: this.centersTexture,
      colorsTexture: this.materialInputs.textures.colorsTexture,
      covarianceATexture: this.materialInputs.textures.covarianceATexture,
      covarianceBTexture: this.materialInputs.textures.covarianceBTexture,
      dataTextureWidth: SplatMesh.DATA_TEXTURE_WIDTH,
      matrixWorld: this.matrixWorld,
      worldBounds: this.cachedUnifiedViewWorldBounds,
      sh: this.materialInputs.sh,
      modifiers: this.modifierList,
      hasSourcePlacement: this.perSourceSort !== null,
      channels: this.channels,
      localCameraPosition: this.localCameraPosition,
      graphRevision: this.graphRevision,
      srgbOutput: this.srgbOutput,
      maxStdDev: this.maxStdDev,
      minSplatSizePx: this.minSplatSizePx,
      minPixelSize: this.minPixelSize,
      minContribution: this.minContribution,
      antialias: this.antialias,
      projectedFilterProfile: this.projectedFilterProfile,
      // Fixed at construction, so it needs no cache-invalidation key.
      lodAlpha: this.lodAlpha,
      revealMultiplier: this.revealMultiplier.value,
      contentRevision: this.contentRevision,
    };
    return this.cachedUnifiedView;
  }

  /**
   * Marks this mesh as a source drawn by a unified mesh. The source stays
   * invisible to the regular scene draw, while its own picker (and
   * {@link effectiveVisibility}) follows the visibility the unified meshes give
   * it: shown when any of them shows it.
   *
   * Called by the unified meshes with themselves as `owner`: `null` releases
   * that owner's claim, and when the last claim goes the source's standalone
   * `visible` is restored to its value from before the first claim. Without an
   * `owner`, a boolean overrides every current claim (creating one when there is
   * none) and `null` releases them all.
   */
  setUnifiedPickVisibility(visible: boolean | null, owner?: object): void {
    if (visible !== null && this.storageModeValue === 'render-only') {
      throw new Error(
        'SplatMesh.setUnifiedPickVisibility: storageMode "render-only" does not support UnifiedSplatMesh sources.',
      );
    }
    const claims = this.unifiedClaims;
    const wasOwned = claims.size > 0;
    if (visible === null) {
      if (owner === undefined) claims.clear();
      else claims.delete(owner);
    } else {
      if (!wasOwned) this.visibleBeforeUnified = this.visible;
      if (owner !== undefined) claims.set(owner, visible);
      else if (wasOwned) for (const key of claims.keys()) claims.set(key, visible);
      else claims.set(DEFAULT_UNIFIED_OWNER, visible);
    }
    const owned = claims.size > 0;
    if (owned === wasOwned) return;
    this.picker.rebuildMaterial();
    this.picker.markNeedsUpdate();
    if (!owned) {
      this.visible = this.visibleBeforeUnified;
      // The unified renderer ordered this mesh while it owned the draw; the
      // standalone order is stale (or was never built), and an unmoved camera
      // alone would not re-sort it. Force one, like a pooled release does.
      this.sortedActiveListVersion = -1;
      this.invalidateSort();
    }
  }

  /** The unified meshes' combined visibility for this source, or `null` when none owns it. */
  private get unifiedPickVisibility(): boolean | null {
    if (this.unifiedClaims.size === 0) return null;
    for (const visible of this.unifiedClaims.values()) if (visible) return true;
    return false;
  }

  /**
   * The visibility that actually decides whether this mesh's splats reach the
   * screen: the owning {@link UnifiedSplatMesh}'s per-source visibility
   * while one owns the draw, else `Object3D.visible`. Consumers that gate on
   * "is this mesh showing" - the picker, `CameraBudgetGovernor` - must read
   * this rather than `visible`, which a unified renderer forces to `false` on
   * every source it owns purely to keep the regular scene draw from
   * double-drawing them.
   */
  get effectiveVisibility(): boolean {
    return this.unifiedPickVisibility ?? this.visible;
  }

  /** True while a CPU-order worker sorter owns the draw-list publication boundary. */
  protected isWorkerPublicationEnabled(): boolean {
    return this.workerPublicationEnabled;
  }

  /** True while an owning UnifiedSplatMesh is responsible for publication. */
  protected isUnifiedSource(): boolean {
    return this.unifiedPickVisibility !== null;
  }

  /** True when the live active list already has a matching accepted sort. */
  protected hasMatchingPublishedSort(): boolean {
    return this.sortedActiveListVersion === this.activeListVersion;
  }

  /** Keeps a staged active list from changing the standalone draw count before publication. */
  protected retainVisibleInstanceCount(count: number): void {
    if (!this.workerPublicationEnabled) {
      (this.geometry as THREE.InstancedBufferGeometry).instanceCount = count;
    }
  }

  /** Sets an internal visual multiplier without changing the active draw list. */
  protected setRevealMultiplier(value: number): void {
    if (!Number.isFinite(value) || value < 0 || value > 1) {
      throw new RangeError('SplatMesh reveal multiplier must be a finite number in [0, 1].');
    }
    this.revealMultiplier.value = value;
    // Keep the draw submitted so post-render publication can acknowledge and
    // refine hidden generations, but make the suppression independent of the
    // fragment-alpha path. Some WebGPU material variants can preserve a stale
    // alpha output while a graph is rebuilding; disabling color writes keeps
    // those staged generations out of the user's framebuffer as well.
    const material = Array.isArray(this.material) ? this.material[0] : this.material;
    if (material) material.colorWrite = value !== 0;
  }

  /**
   * Pool splats still allocatable, in whole rows. Because allocation is
   * row-aligned, an append of n splats fits when
   * `ceil(n / rowWidth) · rowWidth ≤ freeSplatCapacity` *and* a contiguous
   * span exists; callers use this for conservative pre-checks before
   * falling back to {@link compact}.
   */
  get freeSplatCapacity(): number {
    let rows = 0;
    for (const span of this.freeRowSpans) rows += span.count;
    return rows * SplatMesh.DATA_TEXTURE_WIDTH;
  }

  /**
   * Splats this mesh can still stage *and later draw*: {@link freeSplatCapacity}
   * capped by its own draw list. A mesh on a shared {@link SplatPool} sizes its
   * draw list by its `{ capacity }`, so the pool can have rows this mesh may
   * never activate. Streaming admits staged replacements against this number;
   * admitting them against the pool's free rows let a pooled mesh stage past its
   * draw list, and every commit then threw (a classic `.lcc` main on a WebGL2
   * pooled scene). Counts every held row, active or staged, so an admitted
   * swap always fits once its removals land. Equals {@link freeSplatCapacity}
   * for a mesh that owns its pool.
   */
  get drawableFreeSplatCapacity(): number {
    const poolFree = this.freeSplatCapacity;
    if (this.ownsPool) return poolFree;
    const width = SplatMesh.DATA_TEXTURE_WIDTH;
    const drawRows = Math.floor(this.drawCapacity / width);
    return Math.min(poolFree, Math.max(0, drawRows - this.heldRows) * width);
  }

  /**
   * Declares a named per-splat data channel - one extra value per pool slot,
   * in its own pool-aligned data texture. Channels are opt-in: nothing is
   * allocated until you call this. Read a channel from a modifier with
   * `ctx.channel(name)` and write values per range with {@link writeChannel}.
   *
   * Because a splat keeps its pool row for its whole residency, a channel
   * value follows the splat across depth re-sorts and pool {@link compact}ion
   * - the persistent per-splat label the SDF/selection effects build on. Call
   * this **before** assigning a modifier that reads the channel; a modifier
   * that reads an undeclared channel is a material-build error.
   *
   * @throws {Error} if a channel of this name already exists.
   */
  defineChannel(name: string, options: SplatChannelOptions = {}): void {
    this.assertEditableStorage('defineChannel');
    if (this.channels.has(name)) {
      throw new Error(`SplatMesh.defineChannel: channel "${name}" already defined.`);
    }
    const type = options.type ?? 'float';
    const width = SplatMesh.DATA_TEXTURE_WIDTH;
    const texelCount = width * this.poolRows;
    const backing = type === 'byte' ? new Uint8Array(texelCount) : new Float32Array(texelCount);
    const fill = options.fill ?? 0;
    if (fill) backing.fill(fill);
    const textureType = type === 'byte' ? THREE.UnsignedByteType : THREE.FloatType;
    const texture = new THREE.DataTexture(
      backing,
      width,
      this.poolRows,
      THREE.RedFormat,
      textureType,
    );
    texture.needsUpdate = true;
    this.channels.set(name, { type, fill, backing, texture, textureType, pendingRows: [] });
    // No material rebuild here: a modifier that reads this channel cannot have
    // been assigned yet (assigning one before its channel exists throws at
    // build time), so no live graph references the new texture.
  }

  /**
   * Writes channel values for a resident range, at `[offset, offset + data.length)`
   * splats within it (default `offset` 0). Values ride the same staging-upload
   * path as pool data, flushed on the next {@link update}. `byte` channels take
   * raw `0..255`; `float` channels take the value verbatim.
   *
   * @throws {Error} for an unknown channel or range, or a write past the range.
   */
  writeChannel(range: SplatRange, name: string, data: ArrayLike<number>, offset = 0): void {
    this.assertEditableStorage('writeChannel');
    const channel = this.channels.get(name);
    if (!channel) throw new Error(`SplatMesh.writeChannel: channel "${name}" is not defined.`);
    const record = this.ranges.get(range);
    if (!record) throw new Error('SplatMesh.writeChannel: unknown range handle.');
    if (offset < 0 || offset + data.length > record.count) {
      throw new Error(
        `SplatMesh.writeChannel: write of ${data.length} at offset ${offset} exceeds ` +
          `range count ${record.count}.`,
      );
    }
    if (data.length === 0) return;
    const width = SplatMesh.DATA_TEXTURE_WIDTH;
    const first = record.start + offset;
    // Both Uint8Array and Float32Array `set` accept any ArrayLike<number>;
    // values are coerced to the backing type (bytes are truncated to 0..255).
    (channel.backing as { set(a: ArrayLike<number>, o: number): void }).set(data, first);
    const startRow = Math.floor(first / width);
    const endRow = Math.floor((first + data.length - 1) / width);
    channel.pendingRows.push({ start: startRow, count: endRow - startRow + 1 });
    this.contentRevision++;
    // Worker-backed views publish channel rows only with a completed snapshot.
    // A stationary camera still needs a request to make this edit visible.
    if (this.workerPublicationEnabled) this.invalidateSort();
  }

  /**
   * Effect hooks, folded into the vertex stage in array order - each
   * modifier sees the running result of the ones before it. Assigning a
   * changed list rebuilds the material (a pipeline recompile); animating a
   * modifier's own uniforms or storage buffers never does. With an empty
   * list the material is exactly the unhooked renderer.
   * See `docs/guide/effects-and-modifiers.md`.
   */
  get modifiers(): readonly SplatModifier[] {
    return this.modifierList;
  }

  set modifiers(value: readonly SplatModifier[]) {
    const unchanged =
      value.length === this.modifierList.length &&
      value.every((modifier, i) => modifier === this.modifierList[i]);
    if (unchanged) return;
    const previous = this.modifierList;
    this.modifierList = [...value];
    try {
      this.rebuildGraph();
    } catch (error) {
      // A modifier threw at build time (e.g. reading an undeclared channel).
      // Roll back so the same list can be re-assigned after the caller fixes
      // the cause - otherwise the identity diff above would short-circuit it.
      // Deliberately `buildMaterial`, not `rebuildGraph`: restoring the graph
      // that was already compiled is not a structural change, so it must not
      // bump `graphRevision` (see modifier-slots.test.ts).
      this.modifierList = previous;
      this.buildMaterial(this.materialInputs.textures, this.materialInputs.sh);
      throw error;
    }
  }

  /**
   * Modifiers whose `offset` the standalone WebGPU sorter applies before it
   * measures each splat's depth, so splats a modifier carries elsewhere sort
   * where they are drawn instead of at their pool position. Opt-in and empty
   * by default: with an empty list the sort pass is the original graph.
   *
   * List modifiers that move splats (a transform or carry volume): usually
   * the displacing members of {@link modifiers}, or a cheaper stand-in that
   * computes only their offset (a clip's position curve without its color
   * and shape), which need not be in {@link modifiers}. The sort folds just these, starting
   * from a zero offset, with a context that has `index`, `localCenter`,
   * `sourceCenter`, `cameraLocal`, `baseColor` (before SH), `normal` and
   * channels; `worldCenter`, `viewCenter`, `localToView` and `cameraWorld` throw there.
   * Only the offset is used. Each extra modifier adds its arithmetic to every
   * sort, so keep the list to the ones that need it.
   *
   * After changing these modifiers' uniforms, call
   * {@link invalidateSortDisplacement}, or the order waits for camera motion.
   * Assigning a changed list rebuilds the sorter (not the material).
   *
   * Not applied by the WebGL2 worker sorter, which sorts CPU centers, nor by
   * a per-source placement pool. A unified draw already sorts gathered,
   * displaced centers and ignores this list, but still honours
   * {@link invalidateSortDisplacement}. Splats carried outside the mesh
   * bounds clamp to the nearest or farthest sort key: set
   * {@link displacementBounds} to where the modifiers can carry them.
   */
  get sortDisplacement(): readonly SplatModifier[] {
    return this.sortDisplacementList;
  }

  set sortDisplacement(value: readonly SplatModifier[]) {
    const unchanged =
      value.length === this.sortDisplacementList.length &&
      value.every((modifier, i) => modifier === this.sortDisplacementList[i]);
    if (unchanged) return;
    this.sortDisplacementList = [...value];
    // The adapter is compiled into the sorter's key pass. The worker sorter
    // never uses it, so it keeps its CPU mirror and pending requests.
    if (this.sorter !== null && this.sorter.kind !== 'worker') {
      this.sorter.dispose();
      this.sorter = null;
    }
    this.sortDisplacementRevision++;
    this.invalidateSort();
  }

  /**
   * Marks the displaced positions as moved (a transform volume animated), so
   * the next sort the cadence admits re-sorts with a stationary camera. Unlike
   * a content change it does not bypass the cadence: an animation re-sorts at
   * the rate camera motion does, not on every frame. Cheap; call it on every
   * uniform write of a displacing modifier.
   */
  invalidateSortDisplacement(): void {
    this.sortDisplacementRevision++;
  }

  /**
   * Mesh-local box that every splat stays inside while {@link modifiers} move
   * it (an animation's reach: a clip's every pose, a rig's every limb), or
   * `null` (default) for the appended data alone.
   *
   * The sort quantizes depth over the mesh bounds, and a splat carried outside
   * them clamps to the nearest or farthest key, so a modifier that moves
   * splats away from where they were written declares here how far. The box
   * is united with the data bounds for every sort path and for a unified
   * draw's view of this mesh, and {@link computeSplatBounds} reports the union.
   *
   * The box is copied: assign again after changing it. Setting it re-sorts.
   *
   * @experimental The API may change in a minor release.
   */
  get displacementBounds(): THREE.Box3 | null {
    return this.declaredDisplacementBounds?.clone() ?? null;
  }

  set displacementBounds(value: THREE.Box3 | null) {
    const current = this.declaredDisplacementBounds;
    if (value === null ? current === null : current !== null && current.equals(value)) return;
    this.declaredDisplacementBounds = value === null || value.isEmpty() ? null : value.clone();
    this.invalidateSort();
  }

  /**
   * `bounds` united with {@link displacementBounds}, in a scratch box the
   * next call overwrites. Subclasses that build their own sort bound call it
   * (or {@link includeDisplacementBounds}) so the declared reach is kept.
   */
  protected withDisplacementBounds(bounds: THREE.Box3): THREE.Box3 {
    const box = this.displacedBoundsScratch.copy(bounds);
    if (this.declaredDisplacementBounds) box.union(this.declaredDisplacementBounds);
    return box;
  }

  /** Grows a sort sphere (in the same frame as {@link displacementBounds}) to contain it. */
  protected includeDisplacementBounds(sphere: THREE.Sphere): THREE.Sphere {
    const declared = this.declaredDisplacementBounds;
    if (declared) sphere.union(declared.getBoundingSphere(new THREE.Sphere()));
    return sphere;
  }

  /**
   * Recompiles the material graph from the mesh's current inputs and publishes
   * the rebuild (`needsUpdate`, `graphRevision`, picker invalidation).
   *
   * A seam rather than inline code because a subclass can change a *build
   * input* without changing the modifier list - `MergedSplatMesh` installs its
   * per-source placement in the constructor, after the base class has already
   * built a placement-free graph. Note `defineChannel` deliberately does *not*
   * rebuild; only structural graph changes come through here.
   *
   * @internal
   */
  protected rebuildGraph(): void {
    this.buildMaterial(this.materialInputs.textures, this.materialInputs.sh);
    (this.material as THREE.Material).needsUpdate = true;
    this.graphRevision++;
    this.picker.markNeedsUpdate();
  }

  /**
   * Core projected-2D depth of field. Adds an isotropic screen-space CoC disc
   * after EWA projection (not the stylized scale modifier). Live uniforms
   * - no material rebuild. Pass `aperture: 0` to disable.
   */
  setDepthOfField(settings: Partial<DepthOfFieldSettings>): void {
    const next = clampDepthOfFieldSettings(settings, this.getDepthOfField());
    this.dofFocusDistance.value = next.focusDistance;
    this.dofAperture.value = next.aperture;
  }

  /**
   * Optional RGB transform in the display fragment, before alpha
   * premultiplication. Replacing it rebuilds only the display material graph;
   * it never changes picking, covariance, sorting, or unified gathering.
   */
  get displayColorModifier(): DisplayColorModifier | null {
    return this.displayColorModifierValue;
  }

  set displayColorModifier(modifier: DisplayColorModifier | null) {
    if (modifier === this.displayColorModifierValue) return;
    this.displayColorModifierValue = modifier;
    this.rebuildGraph();
  }

  /**
   * Moves the screen-radius band (px) without rebuilding the material.
   *
   * Only meaningful on a mesh constructed *with* a band - the graph decides at
   * build time whether to cull on radius at all, from
   * {@link SplatMeshOptions.minSplatScreenRadius} / `maxSplatScreenRadius`.
   *
   * A foveated mesh uses this to keep the band aligned with its LOD cut: the
   * band spans roughly one level, so refining the cut to spend spare budget
   * selects smaller splats, and a band left where it was would cull precisely
   * the detail that refinement bought.
   */
  protected setScreenRadiusBand(minPx: number, maxPx: number): void {
    this.screenBandMin.value = Math.max(0, minPx);
    this.screenBandMax.value = Math.max(0, maxPx);
  }

  /** Current core DoF uniforms (`aperture === 0` means off). */
  getDepthOfField(): DepthOfFieldSettings {
    return {
      focusDistance: this.dofFocusDistance.value,
      aperture: this.dofAperture.value,
    };
  }

  /**
   * Packs the resident ranges toward the start of the pool, removing the
   * gaps that add/remove churn leaves behind and restoring a single
   * contiguous free span. Use this when {@link appendRange} throws despite
   * enough total free rows (row-alignment fragmentation).
   *
   * The CPU backing arrays are authoritative, so no data is re-fetched;
   * moved rows are re-uploaded to the GPU on the next {@link update}.
   */
  compact(): void {
    this.assertEditableStorage('compact');
    this.pool.compact(this.lastRenderer);
  }

  /** {@link SplatPoolTenant}: the ranges this mesh holds in the pool. */
  poolRanges(): Iterable<SplatPoolRange> {
    return this.ranges.values();
  }

  /**
   * {@link SplatPoolTenant}: follow one range to its new rows. The pool has
   * already moved the splat data (on the GPU too when `movedOnGpu`); this
   * moves what the mesh keys by pool row.
   */
  relocatePoolRange(range: SplatPoolRange, targetRow: number, movedOnGpu = false): void {
    const record = range as RangeRecord;
    const width = SplatMesh.DATA_TEXTURE_WIDTH;
    // Channels are single-component and pool-row-aligned, so a range's channel
    // data relocates alongside its splats - this is what keeps a painted mask
    // attached to the splat across compaction.
    for (const channel of this.channels.values()) {
      const cFrom = record.startRow * width;
      const cTo = targetRow * width;
      const cLength = record.rowCount * width;
      channel.backing.copyWithin(cTo, cFrom, cFrom + cLength);
      channel.pendingRows.push({ start: targetRow, count: record.rowCount });
    }
    record.startRow = targetRow;
    record.start = targetRow * width;
    if (!movedOnGpu) this.markRowsWritten(targetRow, record.rowCount);
  }

  /**
   * {@link SplatPoolTenant}: whether the GPU textures hold these rows' current
   * data. Worker publication defers uploads behind captured snapshots keyed by
   * row, so that path always re-uploads.
   */
  poolRowsResidentOnGpu(startRow: number, rowCount: number): boolean {
    if (
      this.workerPublicationEnabled ||
      this.workerSnapshotInFlight ||
      this.workerPublicationPending
    ) {
      return false;
    }
    const end = startRow + rowCount;
    const overlaps = (row: { start: number; count: number }): boolean =>
      row.start < end && startRow < row.start + row.count;
    return !this.pendingUploadRows.some(overlaps) && !this.pendingCoreOnlyRows.some(overlaps);
  }

  /** Obsolete addresses were cleared centrally before this tenant rebuilds. */
  private rebuildingCompactedPool = false;

  /** {@link SplatPoolTenant}: rebuild everything keyed by pool index. */
  onPoolCompacted(): void {
    this.queryEpoch++; // rows moved, so pool-index → position changed
    // Pool indices changed, so rebuild immediately before another public pool
    // mutation can consult the reverse active-slot map.
    this.rebuildingCompactedPool = true;
    try {
      this.rebuildActiveList();
    } finally {
      this.rebuildingCompactedPool = false;
    }
    this.contentRevision++;
  }

  /**
   * Per-frame update: uploads pending pool writes, refreshes the projection
   * uniforms and requests a depth re-sort when the camera or the content
   * has changed. Call this every frame, before `renderer.render`.
   */
  update(
    camera: THREE.PerspectiveCamera,
    renderer: THREE.WebGPURenderer,
    options: SplatUpdateOptions = {},
  ): void {
    // A render loop can outlive the mesh by a frame; updating after dispose
    // would recreate a sorter and upload into disposed textures.
    if (this.disposed) return;
    this.bindRenderingOnlyRenderer(renderer, 'update');
    this.lastRenderer = renderer;
    // A pooled tenant is ordered by its owner only. Its own sort would queue a
    // publication the owner never releases, and the owner cannot capture past it.
    if (this.pooledOwner && options.sort !== false) options = { ...options, sort: false };
    if (this.pooledOwner) {
      this.enableWorkerPublicationBoundary();
    } else if (options.sort === false && this.unifiedPickVisibility !== null) {
      // A registered unified source is gathered through its textures and the
      // unified renderer owns ordering. XR can also skip a standalone sort;
      // that must keep its existing worker publication boundary intact.
      if (this.workerPublicationEnabled) {
        this.invalidateWorkerPublications();
        this.workerPublicationEnabled = false;
        this.rebuildActiveList();
      }
    } else if (this.usesCpuDrawList()) {
      this.enableWorkerPublicationBoundary();
    }
    this.assertPoolFitsDevice(renderer);
    camera.updateMatrixWorld();
    this.updateWorldMatrix(true, false);
    this.updateTimings.activeListMs = 0;
    this.updateTimings.uploadMs = 0;
    this.updateTimings.sortSubmitMs = 0;
    this.updateTimings.stagingTextureAllocations = 0;
    this.updateTimings.textureCopyCount = 0;
    this.updateTimings.textureCopyBytes = 0;
    this.updateTimings.activeListUpdateRanges = 0;
    this.updateTimings.sortSubmissions = 0;
    this.updateTimings.sortPasses = 0;
    this.updateTimings.projectionSubmissions = 0;
    this.updateTimings.projectionPasses = 0;
    const sortFrameNumber = ++this.sortFrameNumber;
    this.sortSubmissionMarkedFrame = -1;
    if (
      this.workerPublicationEnabled &&
      !this.pooledOwner &&
      this.activeCount === 0 &&
      !this.workerSnapshotInFlight &&
      !this.workerPublicationPending
    ) {
      this.workerPublicationPending = {
        snapshot: {
          generation: ++this.workerPublicationGeneration,
          activeCount: 0,
          activeListVersion: this.activeListVersion,
          spans: new Uint32Array(0),
          activeIndices: new Uint32Array(0),
          coreRows: [],
          channels: new Map(),
        },
        order: new Uint32Array(0),
      };
    }
    const uploadStartedAt = performance.now();
    this.prepareWorkerPublication(renderer);
    this.updateTimings.uploadMs = performance.now() - uploadStartedAt;
    // Resolve the drawn view once: XR gives a per-eye viewport and a separate
    // head pose, everything else the whole canvas. Both consumers below must
    // agree on the size - `adaptFoveationLimit` and `writeViewUniforms` share
    // `foveationLimitPx` through a px→normalized conversion that each does
    // with its own focal length, so a size mismatch makes that loop diverge.
    const xrView = resolveXrView(camera, renderer);
    this.sortScheduler.setXrJitterTolerance(xrView !== null);
    let projectionCamera: THREE.Camera = camera;
    let sortCamera: THREE.Camera = camera;
    let viewWidth: number;
    let viewHeight: number;
    if (xrView) {
      // Per-eye projection reaches the shader through three's per-render-view
      // TSL nodes; the hand-managed uniforms take the eye's focal/viewport and
      // the head's position (cyclopean - at a ~63 mm IPD the per-eye SH/order
      // difference is imperceptible). One sort from the head serves both eyes;
      // a per-eye re-sort would double the frame's dominant cost.
      projectionCamera = xrView.eye;
      sortCamera = xrView.head;
      viewWidth = xrView.width;
      viewHeight = xrView.height;
    } else {
      renderer.getDrawingBufferSize(_viewSize);
      viewWidth = _viewSize.x;
      viewHeight = _viewSize.y;
    }
    this.adaptFoveationLimit(projectionCamera, viewHeight);
    this.writeViewUniforms(projectionCamera, viewWidth, viewHeight, sortCamera);
    this.currentModelView.multiplyMatrices(sortCamera.matrixWorldInverse, this.matrixWorld);
    this.writeSortState(sortCamera);
    // One GPU counting sort owns `splatIndex` until it completes. Dispatching a
    // replacement while that pass is in flight lets the older scatter finish
    // over a newer cut (unsorted flashes while walking LCC2/SOG, worse with
    // relighting occupying the same queue). Content changes coalesce and
    // re-sort when the buffer is free; camera-only motion keeps cadence on
    // the vertex path and re-projects at once under compute projection.
    // Streamed LOD delays the visible swap instead of overlapping. Generic
    // meshes keep the previous `instanceCount` / GPU `sourceIndex` until that
    // matching sort can run, so a compact or `StaticLodSplatMesh` cut cannot
    // draw the new list through the previous permutation.
    // Unified ownership can hide this mesh before its standalone draw. Drain
    // that sort through the queue fence even though onAfterRender will not run.
    const unifiedSource = this.unifiedPickVisibility !== null;
    if (options.sort === false && unifiedSource) this.acknowledgeSortSubmission(renderer);
    const sortHold =
      (options.sort !== false || unifiedSource) &&
      this.sortScheduler.beginSubmissionFrame(sortFrameNumber, performance.now());
    const projectionSubmissionsBefore = this.projectedPipeline?.projectionDispatches ?? 0;
    const sortSubmissionsBefore =
      (this.sorter?.submissionCount ?? 0) + (this.projectedSorter?.submissionCount ?? 0);
    if (options.sort !== false && sortHold) {
      const contentNeedsSort =
        this.sortScheduler.hasPendingForce() ||
        this.activeListVersion !== this.sortedActiveListVersion ||
        this.orderIsForeign;
      this.sortScheduler.markSubmissionSuppressed(contentNeedsSort);
      if (this.orderIsForeign)
        this.restorePrimaryOrderWhileHeld(projectionCamera, sortCamera, renderer);
      else if (!contentNeedsSort) this.reprojectWhileHeld(projectionCamera, sortCamera, renderer);
    }
    this.updateTimings.activeListUpdateRanges = this.sourceIndexAttribute.updateRanges.length;
    let sortAccepted = false;
    if (options.sort !== false && !sortHold) {
      const sortStartedAt = performance.now();
      sortAccepted = this.prepareProjectedSort(
        projectionCamera,
        sortCamera,
        renderer,
        this.orderIsForeign,
      );
      // A live compute projector may intentionally have nothing new to
      // submit. Its cached projected list remains valid; do not immediately
      // replace it with the vertex path's full depth sort.
      if (!sortAccepted && !this.computeProjectionActive) {
        sortAccepted = this.requestSortIfNeeded(sortCamera, renderer);
      }
      this.updateTimings.sortSubmitMs = performance.now() - sortStartedAt;
    } else if (options.sort === false) {
      // Unified sources skip standalone sorting. A sort-hold keeps the
      // already-prepared projection status instead of claiming unified-source.
      this.setComputeProjectionActive(false);
      if (
        isComputeProjectionStrategy(this.projectionStrategyValue) &&
        this.projectionStrategyValue.mode === 'explicit'
      ) {
        this.projectionStrategyState.reason = 'unified-source';
      }
    }
    // Counted after both branches: a held frame can still dispatch the
    // compute projector (see reprojectWhileHeld) or a primary-order restore.
    const projectionSubmissionsAfter = this.projectedPipeline?.projectionDispatches ?? 0;
    const sortSubmissionsAfter =
      (this.sorter?.submissionCount ?? 0) + (this.projectedSorter?.submissionCount ?? 0);
    this.updateTimings.projectionSubmissions = Math.max(
      0,
      projectionSubmissionsAfter - projectionSubmissionsBefore,
    );
    this.updateTimings.projectionPasses =
      this.updateTimings.projectionSubmissions > 0 ? (this.computeProjectionActive ? 4 : 0) : 0;
    this.updateTimings.sortSubmissions = Math.max(0, sortSubmissionsAfter - sortSubmissionsBefore);
    this.updateTimings.sortPasses =
      this.updateTimings.sortSubmissions > 0
        ? (this.projectedSorter?.passCount ?? this.sorter?.passCount ?? 1)
        : 0;
    const submission = this.sortScheduler.submissionDiagnostics();
    this.updateTimings.sortSerial = submission.serial;
    this.updateTimings.sortSubmissionFrame = submission.frame;
    this.updateTimings.sortAction = submission.action;
    this.updateTimings.sortTracking = submission.tracking;
    this.updateTimings.sortAcknowledgementMs = submission.acknowledgementMs;
    this.updateTimings.sortInputCount = submission.inputCount;
    // Compute projection sorts every frame for culling; pool-indexed SH does
    // not. Reuse the vertex-path sort cadence so the cache still refreshes on
    // camera motion rather than every projector dispatch.
    let refreshShForSort = sortAccepted;
    if (this.computeProjectionActive && options.sort !== false) {
      const now = performance.now();
      this.writeSortState(sortCamera);
      refreshShForSort = this.sortScheduler.shouldSubmit(
        this.currentSortState,
        this.lastSortedState,
        this.activeCount,
        now,
      );
      if (refreshShForSort) {
        this.lastSortedState.copy(this.currentSortState);
        this.sortScheduler.markAccepted(now);
      }
    }
    this.prepareShEvaluation(renderer, false, refreshShForSort, options.sort !== false);
  }

  /** Returns the render-preparation CPU timings for the current update. */
  protected getUpdateTimings(): SplatUpdateTimings {
    return this.updateTimings;
  }

  /**
   * CPU timings and counters of the most recent {@link update}, for host
   * diagnostics. The record is reused between updates: copy what must outlive
   * the frame. Subclasses add their own stages.
   */
  get lastUpdateTimings(): SplatUpdateTimings {
    return this.getUpdateTimings();
  }

  /**
   * Revision of the draw list, bumped by every active-list mutation. Two equal
   * readings mean the same set of splats is active; it says nothing about
   * whether that list has been sorted or drawn yet.
   */
  get activeListRevision(): number {
    return this.activeListVersion;
  }

  /** True while a GPU sort still owns the shared order buffer. */
  protected hasInFlightSortSubmission(): boolean {
    return this.sortScheduler.hasSubmissionInFlight();
  }

  /**
   * GPU `splatIndex` still describes the previous active list. Mutating the
   * CPU list is fine; publishing it (or the new instance count) is not.
   */
  private shouldRetainGpuDrawList(): boolean {
    return !this.usesCpuDrawList() && this.sortScheduler.hasSubmissionInFlight();
  }

  /** Uploads a held CPU active list immediately before the matching GPU sort. */
  private flushHeldGpuActiveList(): void {
    if (!this.gpuDrawListHeld) return;
    this.sourceIndexAttribute.needsUpdate = true;
  }

  /** Drops a speculative `sourceIndex` upload when that GPU sort did not run. */
  private abandonHeldGpuActiveListUpload(): void {
    if (!this.gpuDrawListHeld) return;
    this.sourceIndexAttribute.needsUpdate = false;
  }

  /**
   * Advances the drawn instance count once a GPU sort has been accepted for
   * the held list. Page-table sources may overwrite this in
   * {@link onActiveListReady} with the same pending count.
   */
  private publishHeldGpuDrawCount(): void {
    if (!this.gpuDrawListHeld) return;
    if (!this.workerPublicationEnabled) {
      (this.geometry as THREE.InstancedBufferGeometry).instanceCount = this.activeCount;
    }
    this.gpuDrawListHeld = false;
  }

  private markSortSubmission(inputCount: number): void {
    if (this.sortSubmissionMarkedFrame === this.sortFrameNumber) return;
    this.sortScheduler.markSubmission(this.sortFrameNumber, inputCount);
    this.sortSubmissionMarkedFrame = this.sortFrameNumber;
  }

  /**
   * Skips one otherwise ordinary sort request, but only while the active list
   * is unchanged since the last sort. Streamed staging uses this immediately
   * before a forced commit sort so the GPU queue has a frame to drain; a
   * concurrent swap group that mutates the active list revokes the request,
   * because the depth order must always describe the list being drawn.
   */
  protected deferNextSortRequest(): void {
    this.deferSortRequestOnce = true;
  }

  /**
   * Once, on the first update (when the backend is known), fails loudly if the
   * pool's `2048 × poolRows` data textures exceed the device's maximum texture
   * dimension - otherwise the upload fails with a cryptic backend error and a
   * frozen canvas. Streamed scenes stay under the limit (budget-bounded); this
   * guards very large *static* scenes, especially on mobile (≈8192 max → about
   * 16.7 M splats). If the limit can't be read, the check is skipped rather
   * than risk a false rejection.
   */
  private assertPoolFitsDevice(renderer: THREE.WebGPURenderer): void {
    if (this.textureLimitChecked) return;
    this.textureLimitChecked = true;
    const maxSize = deviceMaxTextureSize(renderer);
    if (maxSize > 0 && this.poolRows > maxSize) {
      const width = SplatMesh.DATA_TEXTURE_WIDTH;
      throw new Error(
        `SplatMesh: this scene needs a ${width}×${this.poolRows} data texture, but this ` +
          `device caps texture dimensions at ${maxSize} (about ` +
          `${(maxSize * width).toLocaleString('en-US')} splats). Stream it with ` +
          `StreamedSplatMesh, or reduce the splat count.`,
      );
    }
  }

  /**
   * Bounding box of the appended splats, in this mesh's local space, united
   * with {@link displacementBounds} when one is set.
   */
  computeSplatBounds(): THREE.Box3 {
    return this.withDisplacementBounds(this.localBounds).clone();
  }

  /**
   * Asynchronously picks the frontmost visible splat under an NDC coordinate.
   *
   * Renders a one-pixel GPU depth pass (shared projection/Gaussian math with
   * the display material), reads the encoded view depth, and reconstructs a
   * world-space point on the splat's rendered center plane. Concurrent calls
   * on this mesh are serialized. Returns `null` for misses, empty meshes,
   * out-of-canvas coordinates, or after {@link dispose}.
   *
   * Does not return a persistent splat id - LOD streaming and pool reuse make
   * identity unstable across frames.
   */
  pick(
    ndc: THREE.Vector2,
    camera: THREE.Camera,
    renderer: THREE.WebGPURenderer,
    options?: SplatPickOptions,
  ): Promise<SplatPickResult | null> {
    if (this.disposed) return Promise.resolve(null);
    this.bindRenderingOnlyRenderer(renderer, 'pick');
    const pick = () => this.picker.pick(ndc, camera, renderer, options);
    // A render-only first pick must not race the post-draw queue barrier. Apart
    // from making "pick after release" literal, this prevents the pick pass
    // from adding new submissions while mirror retirement is waiting for the
    // display upload to finish. Failed preparation retains the mirrors, so the
    // ordinary GPU pick remains safe to attempt.
    return this.renderingOnlyReleasePreparation
      ? this.renderingOnlyReleasePreparation.then(pick, pick)
      : pick();
  }

  /**
   * Batched form of {@link pick}. One bounded depth pass covers every input
   * coordinate and returns results in the same order. Camera and viewport state
   * are captured when called, so a queued brush stroke cannot drift to a later
   * camera frame.
   */
  pickMany(
    ndcs: readonly THREE.Vector2[],
    camera: THREE.Camera,
    renderer: THREE.WebGPURenderer,
    options?: SplatPickOptions,
  ): Promise<readonly (SplatPickResult | null)[]> {
    if (this.disposed) return Promise.resolve(ndcs.map(() => null));
    this.bindRenderingOnlyRenderer(renderer, 'pickMany');
    const pick = () => this.picker.pickMany(ndcs, camera, renderer, options);
    return this.renderingOnlyReleasePreparation
      ? this.renderingOnlyReleasePreparation.then(pick, pick)
      : pick();
  }

  /**
   * The resident splat center nearest a world point, within `radius` (world
   * units), or `null` if none. A synchronous CPU query over the pool's decoded
   * centers - no GPU round-trip - backed by a uniform grid rebuilt only when
   * the resident set changes. The primitive behind measurement markers and
   * proximity tests.
   *
   * **Resident-only:** a {@link StreamedSplatMesh} searches only the splats
   * currently in the pool (the LOD the camera has resolved), so the answer is
   * the nearest *loaded* splat - coarser far from the camera, absent where no
   * chunk has streamed in. A static mesh searches its whole scene.
   *
   * World-correct under any rotation + per-axis (including non-uniform) scale:
   * candidates are gathered in local space with a conservative radius
   * (`radius / min axis scale`) and then ranked by **world** distance, so the
   * nearest-in-world splat wins even when the axes stretch differently. Shear
   * in an ancestor transform is not supported. Splats displaced by GPU
   * modifiers are queried at their undisplaced CPU positions.
   */
  queryNearest(worldPoint: THREE.Vector3, radius: number): SplatNearestResult | null {
    this.assertEditableStorage('queryNearest');
    if (this.activeCount === 0 || !(radius >= 0)) return null;
    this.updateWorldMatrix(true, false);
    _queryLocal.copy(worldPoint);
    this.worldToLocal(_queryLocal);
    const grid = this.ensureQueryGrid();
    // A world sphere of `radius` maps into local space within
    // radius / minAxisScale of the local query point; gather that superset,
    // then rank each candidate by its true world distance.
    const gather = radius / this.queryWorldMinScale();
    const r2 = radius * radius;
    let bestIndex = -1;
    let bestSq = Infinity;
    grid.forEachWithin(_queryLocal.x, _queryLocal.y, _queryLocal.z, gather, (poolIndex) => {
      this.splatWorldPosition(poolIndex, _queryWorld);
      const d2 = _queryWorld.distanceToSquared(worldPoint);
      if (d2 <= r2 && d2 < bestSq) {
        bestSq = d2;
        bestIndex = poolIndex;
      }
    });
    if (bestIndex < 0) return null;
    const point = this.splatWorldPosition(bestIndex, new THREE.Vector3());
    return { point, distance: Math.sqrt(bestSq) };
  }

  /**
   * Returns the first resident splat center inside a world-space ray cone.
   * This is a synchronous CPU query, intended for interactions that cannot
   * wait for (or rely on) a GPU readback. `radiusAtUnitDistance` is the cone's
   * world-space radius one unit from the origin; `minimumRadius` keeps nearby
   * point-like splats practical to target.
   *
   * Like {@link queryNearest}, this searches resident, undisplaced CPU centers.
   */
  queryRay(
    ray: THREE.Ray,
    radiusAtUnitDistance = 0.025,
    minimumRadius = 0.05,
  ): SplatRayResult | null {
    this.assertEditableStorage('queryRay');
    if (
      this.activeCount === 0 ||
      !(radiusAtUnitDistance >= 0) ||
      !(minimumRadius >= 0) ||
      ray.direction.lengthSq() === 0
    ) {
      return null;
    }
    this.updateWorldMatrix(true, false);
    const active = (this.sourceIndexAttribute.array as Uint32Array).subarray(0, this.activeCount);
    let bestIndex = -1;
    let bestDistance = Infinity;
    for (const poolIndex of active) {
      this.splatWorldPosition(poolIndex, _queryWorld);
      _queryLocal.subVectors(_queryWorld, ray.origin);
      const distance = _queryLocal.dot(ray.direction);
      if (distance < 0 || distance >= bestDistance) continue;
      _queryLocal.addScaledVector(ray.direction, -distance);
      const radius = Math.max(minimumRadius, distance * radiusAtUnitDistance);
      if (_queryLocal.lengthSq() <= radius * radius) {
        bestIndex = poolIndex;
        bestDistance = distance;
      }
    }
    if (bestIndex < 0) return null;
    return {
      point: this.splatWorldPosition(bestIndex, new THREE.Vector3()),
      distance: bestDistance,
    };
  }

  /**
   * The supporting surface beneath a world point: the highest resident splat
   * that lies no more than `maxDrop` below it (world −Y) and within `radius`
   * horizontally, or `null` if none. A downward probe over splat centers - the
   * primitive behind floor-following and teleport validation - without a GPU
   * pick or a collision mesh, so it works for every format, not only the
   * `.lcc2` captures that ship collision geometry.
   *
   * `radius` (default `maxDrop / 2`) is the horizontal tolerance: splats are
   * points, so an exact vertical hit is unlikely and a small disc is searched.
   * Resident-only semantics and the world-correctness contract (rotation +
   * per-axis scale supported, shear not) are the same as {@link queryNearest};
   * every candidate is judged in world space, where the −Y probe direction is
   * defined, so the vertical test never assumes local axis alignment.
   */
  queryHeight(
    worldPoint: THREE.Vector3,
    maxDrop: number,
    radius = maxDrop / 2,
  ): SplatHeightResult | null {
    this.assertEditableStorage('queryHeight');
    if (this.activeCount === 0 || !(maxDrop >= 0) || !(radius >= 0)) return null;
    this.updateWorldMatrix(true, false);
    _queryLocal.copy(worldPoint);
    this.worldToLocal(_queryLocal);
    const grid = this.ensureQueryGrid();
    // A supporting splat is at most `maxDrop` below and `radius` aside, so it
    // lies within (maxDrop + radius) of the query in world units - gather that
    // sphere mapped conservatively to local space (divide by the smallest axis
    // scale), then judge each candidate in world space where "down" is
    // unambiguous.
    const gatherLocal = (maxDrop + radius) / this.queryWorldMinScale();
    const r2 = radius * radius;
    let bestY = -Infinity;
    let bestIndex = -1;
    grid.forEachWithin(_queryLocal.x, _queryLocal.y, _queryLocal.z, gatherLocal, (poolIndex) => {
      this.splatWorldPosition(poolIndex, _queryWorld);
      const drop = worldPoint.y - _queryWorld.y;
      if (drop < 0 || drop > maxDrop) return; // above the point, or too far below
      const dx = _queryWorld.x - worldPoint.x;
      const dz = _queryWorld.z - worldPoint.z;
      if (dx * dx + dz * dz > r2) return; // outside the horizontal disc
      if (_queryWorld.y > bestY) {
        bestY = _queryWorld.y;
        bestIndex = poolIndex;
      }
    });
    if (bestIndex < 0) return null;
    const point = this.splatWorldPosition(bestIndex, new THREE.Vector3());
    return { point, drop: worldPoint.y - point.y };
  }

  /**
   * Renders this mesh from a second camera - into `target`, or the canvas when
   * omitted - with depth order **and** projection correct for *that* camera
   * The primitive behind mirrors, portals, split panes, and thumbnails.
   *
   * Depth order is view-dependent, but a mesh keeps one sorted order buffer:
   * `update()` sorts it for the single camera it is given, so a second view
   * drawn with that order shows transparency/pop errors. `renderView` re-sorts
   * for `camera` into the shared buffer, sets the view-dependent uniforms
   * (viewport from `target`), draws, and marks the primary order stale so the
   * next `update()` re-sorts for the main camera. GPU submissions execute in
   * order, so each view's draw reads the order and uniforms it just wrote.
   *
   * Call once per extra view per frame, before or after the primary
   * `update()` + render - both are correct. On the WebGL2 fallback the sorter
   * is an asynchronous worker owned by the primary view, so `renderView` does
   * not sort at all there: the secondary view draws with the primary view's
   * order (projection is still per-camera correct) - a documented single-view
   * ordering limitation; WebGPU gets exact per-view order.
   *
   * @param target - Destination render target, or `null`/omitted for the canvas.
   * @param options.reuseShColor - Draw with the primary view's cached SH color
   *   instead of re-evaluating SH for `camera`. The cache stays valid, so the
   *   next `update()` does not pay a full pool-wide SH refresh. Only affects a
   *   mesh whose SH compute cache is active; vertex SH is always per-view. If
   *   the pool changed since the cache last refreshed (e.g. `appendRange`
   *   before any `update()`), this view re-evaluates SH as without the option.
   *   Suits low-resolution or distorted views (water, minimaps) where the
   *   view-dependent color shift is not visible.
   */
  renderView(
    camera: THREE.PerspectiveCamera,
    renderer: THREE.WebGPURenderer,
    target: THREE.RenderTarget | null = null,
    options: { reuseShColor?: boolean } = {},
  ): void {
    if (this.disposed) return;
    this.bindRenderingOnlyRenderer(renderer, 'renderView');
    this.lastRenderer = renderer;
    camera.updateMatrixWorld();
    this.updateWorldMatrix(true, false);
    if (this.usesCpuDrawList()) this.enableWorkerPublicationBoundary();
    this.prepareWorkerPublication(renderer);
    if (target) _viewSize.set(target.width, target.height);
    else renderer.getDrawingBufferSize(_viewSize);
    this.writeViewUniforms(camera, _viewSize.x, _viewSize.y);
    const reuseShColor =
      options.reuseShColor === true &&
      this.shCache?.isCurrentFor(this.activeCount, this.contentRevision, this.graphRevision) ===
        true;
    if (!reuseShColor) this.prepareShEvaluation(renderer, true);
    const sorted = this.sortForView(camera, renderer);

    const previousTarget = renderer.getRenderTarget();
    try {
      renderer.setRenderTarget(target);
      renderer.render(this, camera);
    } finally {
      renderer.setRenderTarget(previousTarget);
      // The shared order buffer now holds this view's order; force the primary
      // view to re-sort even when the secondary draw throws. Only when a sort
      // actually ran: WebGL2 still holds the primary order and must not fight
      // its asynchronous worker for a redundant re-sort.
      if (sorted) this.orderIsForeign = true;
      if (!reuseShColor) this.shCache?.invalidate();
    }
  }

  /**
   * Sorts the shared order buffer for a secondary view's camera, bypassing the
   * primary view's sort scheduler and its last-sorted pose record (that
   * state belongs to `update()`'s camera). WebGPU dispatches synchronously into
   * the render queue, so the following draw reads this order.
   */
  private sortForView(camera: THREE.Camera, renderer: THREE.WebGPURenderer): boolean {
    if (this.activeCount === 0) return false;
    // The WebGL2 worker sorter is asynchronous and shared with the primary
    // view: submitting the secondary camera here would land the *secondary*
    // order between frames and claim the worker every frame ahead of the
    // primary's request - permanently starving the main view of its own sort.
    // Skip instead; the secondary view draws with the primary order (the
    // documented WebGL2 limitation).
    const isWebGPU = (renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend === true;
    if (!isWebGPU || this.sortStrategy === 'worker' || this.sorter?.kind === 'worker') return false;
    if (this.prepareProjectedSort(camera, camera, renderer)) return true;
    // The secondary view already owns the current projected order. Avoid a
    // redundant vertex sort when its projector submission was safely skipped.
    if (this.computeProjectionActive) return false;
    this.currentModelView.multiplyMatrices(camera.matrixWorldInverse, this.matrixWorld);
    this.refreshSortBounds();
    this.sorter ??= this.createSorter(renderer);
    if (!this.sorter) return false;
    this.sorter.sort(this.currentModelView, this.activeCount, this.boundingSphereLocal);
    return true;
  }

  /**
   * A held gate must not leave a secondary view's order under the primary
   * draw. Like {@link sortForView}, the vertex-path sort here is not a tracked
   * submission, so the in-flight one still releases the gate and its coalesced
   * work proceeds. The compute path re-projects through
   * {@link prepareProjectedSort}, which re-marks the gate for its replacement
   * dispatch. A held draw list is left to the tracked sort to publish.
   */
  private restorePrimaryOrderWhileHeld(
    projectionCamera: THREE.Camera,
    sortCamera: THREE.Camera,
    renderer: THREE.WebGPURenderer,
  ): void {
    if (this.activeCount === 0 || this.gpuDrawListHeld) return;
    if (this.computeProjectionActive) {
      this.prepareProjectedSort(projectionCamera, sortCamera, renderer, true);
      return;
    }
    if (!this.sorter || this.sorter.kind === 'worker') return;
    this.refreshSortBounds();
    if (
      this.sorter.sort(
        this.currentModelView,
        this.activeCount,
        this.boundingSphereLocal,
        cameraVisibleSortRange(sortCamera, this.sortMetric, this.viewport.value),
      )
    ) {
      this.orderIsForeign = false;
    }
  }

  /**
   * Compute projection draws from cached clip-space centers and axes, so a
   * camera move cannot wait out a held gate the way a vertex-path sort can
   * (there only the blend order lags a frame). Dropping it draws the previous
   * pose under the new camera until the gate releases - on a real adapter the
   * acknowledged `onSubmittedWorkDone` often lands after the next frame's
   * update, so every such frame rendered the camera one pose behind. Content
   * is unchanged here (callers keep coalescing content changes), so the
   * replacement projection and sort read the same inputs as the queued pass
   * and simply supersede it; {@link prepareProjectedSort} re-marks the gate so
   * it follows the newer dispatch. A held draw list still waits for the sort
   * that publishes it, and {@link needsProjectedSort} keeps stationary frames
   * from dispatching.
   *
   * The hold was also the compute path's only throttle: a free frame always
   * re-projects a moved camera, so once the fence outlasts a frame this path
   * decides the dispatch rate. It therefore follows the adaptive sort cadence
   * (the clock the SH refresh below already advances), not every held frame:
   * an 8.7M-splat overview orbit on an RTX 3090 went from ~73% to 100% of
   * frames dispatching and doubled its frame p95 when every held frame
   * re-projected. A skipped held frame draws one pose behind, as the vertex
   * path's blend order does, until the gate releases or the cadence is due.
   */
  private reprojectWhileHeld(
    projectionCamera: THREE.Camera,
    sortCamera: THREE.Camera,
    renderer: THREE.WebGPURenderer,
  ): void {
    if (!this.computeProjectionActive || this.activeCount === 0 || this.gpuDrawListHeld) return;
    if (!this.sortScheduler.isCadenceDue(this.activeCount, performance.now())) return;
    this.prepareProjectedSort(projectionCamera, sortCamera, renderer, false);
  }

  /** Rebuilds the query grid if the resident set changed since it was built. */
  private ensureQueryGrid(): UniformGrid {
    if (this.queryGrid && this.queryGridEpoch === this.queryEpoch) return this.queryGrid;
    const active = (this.sourceIndexAttribute.array as Uint32Array).subarray(0, this.activeCount);
    this.queryGrid = new UniformGrid(this.backing.centers, active, this.activeCount);
    this.queryGridEpoch = this.queryEpoch;
    return this.queryGrid;
  }

  /** World-space position of pool splat `poolIndex`, written into `out`. */
  private splatWorldPosition(poolIndex: number, out: THREE.Vector3): THREE.Vector3 {
    const base = poolIndex * 4;
    out.set(
      this.backing.centers[base] as number,
      this.backing.centers[base + 1] as number,
      this.backing.centers[base + 2],
    );
    return out.applyMatrix4(this.matrixWorld);
  }

  /**
   * The smallest world axis scale, for conservatively mapping a world radius
   * into local space: a world sphere of radius `r` fits inside a local sphere
   * of `r / minAxisScale`, for any per-axis (non-uniform) scale.
   */
  private queryWorldMinScale(): number {
    this.getWorldScale(_queryScale);
    // decompose() negates scale.x for mirrored (negative-determinant)
    // transforms; a mirror preserves distances, but a negative radius would
    // silently null every query.
    return Math.min(Math.abs(_queryScale.x), Math.abs(_queryScale.y), Math.abs(_queryScale.z)) || 1;
  }

  private assertEditableStorage(method: string): void {
    if (this.storageModeValue !== 'render-only') return;
    throw new Error(
      `SplatMesh.${method}: unavailable with storageMode "render-only"; ` +
        'construct an editable mesh to retain CPU scene data.',
    );
  }

  private bindRenderingOnlyRenderer(renderer: THREE.WebGPURenderer, method: string): void {
    if (this.storageModeValue !== 'render-only') return;
    const backend = renderer.backend as { isWebGPUBackend?: boolean };
    if (backend.isWebGPUBackend !== true) {
      throw new Error(
        `SplatMesh.${method}: storageMode "render-only" requires a WebGPU backend; ` +
          'WebGL2 worker sorting requires retained CPU scene data.',
      );
    }
    if (this.renderingOnlyRenderer && this.renderingOnlyRenderer !== renderer) {
      throw new Error(
        `SplatMesh.${method}: storageMode "render-only" is bound to its first WebGPU renderer; ` +
          'construct a new mesh to use another renderer.',
      );
    }
    this.renderingOnlyRenderer = renderer;
  }

  /** Releases render-only mirrors once every display and pick GPU consumer exists. */
  private releaseRenderingOnlyCpuStorage(renderer: THREE.WebGPURenderer): void {
    if (this.disposed || this.storageModeValue !== 'render-only' || this.cpuStorageReleased) return;
    this.bindRenderingOnlyRenderer(renderer, 'releaseCpuStorage');
    this.releasedCpuBytesValue += this.pool.releaseCpuMirrors(renderer);
    if (
      !this.renderingOnlyExtraTexturesReleased &&
      dataTexturesUploaded(renderer, this.renderingOnlyExtraTextures)
    ) {
      this.releasedCpuBytesValue += releaseDataTextureMirrors(this.renderingOnlyExtraTextures);
      this.renderingOnlyExtraTexturesReleased = true;
    }
    this.releasedCpuBytesValue += this.renderingOnlyAttributeMirrors?.release(renderer) ?? 0;
  }

  /** Waits until WebGPU has consumed every upload backed by the CPU mirrors. */
  private async waitForRenderingOnlyGpuIdle(renderer: THREE.WebGPURenderer): Promise<void> {
    const queue = (
      renderer.backend as unknown as {
        device?: { queue?: { onSubmittedWorkDone?: () => Promise<void> } };
      }
    ).device?.queue;
    if (typeof queue?.onSubmittedWorkDone !== 'function') {
      throw new Error('the WebGPU queue does not expose onSubmittedWorkDone().');
    }
    await queue.onSubmittedWorkDone();
  }

  private acknowledgeSortSubmission(renderer: THREE.WebGPURenderer | WebGLRenderer): void {
    if (this.sortScheduler.hasSubmissionAwaitingRender()) {
      const queue = (
        renderer as unknown as {
          backend?: { device?: { queue?: { onSubmittedWorkDone?: () => Promise<void> } } };
        }
      ).backend?.device?.queue;
      let completion: Promise<void> | undefined;
      if (typeof queue?.onSubmittedWorkDone === 'function') {
        try {
          completion = queue.onSubmittedWorkDone();
        } catch {
          completion = undefined;
        }
      }
      this.sortScheduler.acknowledgeSubmission(this.sortFrameNumber, performance.now(), completion);
    }
  }

  /**
   * Marks the first successful draw. The lazy pick pipeline is compiled before
   * mirrors drop: three captures storage binding arrays during material
   * compilation, and an empty post-release array can poison SwiftShader.
   */
  override onAfterRender(renderer: WebGLRenderer, _scene: THREE.Scene, camera: THREE.Camera): void {
    this.acknowledgeSortSubmission(renderer);
    const activeListVersion = this.activeListVersion;
    if (
      !this.disposed &&
      !this.orderIsForeign &&
      this.sortedActiveListVersion === activeListVersion &&
      this.renderedActiveListVersion !== activeListVersion &&
      this.renderedActiveListQueuedVersion !== activeListVersion
    ) {
      this.renderedActiveListQueuedVersion = activeListVersion;
      queueMicrotask(() => {
        if (this.renderedActiveListQueuedVersion === activeListVersion) {
          this.renderedActiveListQueuedVersion = -1;
        }
        if (
          this.disposed ||
          this.activeListVersion !== activeListVersion ||
          this.sortedActiveListVersion !== activeListVersion ||
          this.orderIsForeign ||
          this.renderedActiveListVersion === activeListVersion
        )
          return;
        this.renderedActiveListVersion = activeListVersion;
        this.onActiveListRendered(activeListVersion);
      });
    }
    if (
      this.storageModeValue !== 'render-only' ||
      this.cpuStorageReleased ||
      this.renderingOnlyReleasePreparation
    )
      return;
    const webgpu = renderer as unknown as THREE.WebGPURenderer;
    this.bindRenderingOnlyRenderer(webgpu, 'releaseCpuStorage');
    // onAfterRender runs inside three's render traversal. Start on a microtask
    // so compileAsync cannot re-enter the renderer's active pass.
    const preparation = Promise.resolve()
      .then(() => this.picker.prepareForCpuRelease(camera, webgpu))
      // `onAfterRender` runs before three submits the current command buffer.
      // This continuation starts after render() returns, so the queue barrier
      // covers both that display upload and any earlier sorter dispatches.
      .then(() => this.waitForRenderingOnlyGpuIdle(webgpu));
    this.renderingOnlyReleasePreparation = preparation;
    void preparation
      .then(() => this.releaseRenderingOnlyCpuStorage(webgpu))
      .catch((error: unknown) => {
        // Fail safe: retained mirrors cost memory but remain valid. A later
        // successful frame may retry preparation instead of losing the device.
        warn(
          `SplatMesh: retaining render-only CPU storage because pick preparation failed: ${String(error)}`,
        );
      })
      .finally(() => {
        if (!this.cpuStorageReleased) this.renderingOnlyReleasePreparation = null;
      });
  }

  /**
   * Releases every GPU resource and worker this mesh owns. Idempotent: a
   * second call is a no-op, and a render loop that outlives the mesh by a
   * frame is safe - {@link update}, {@link renderView} and {@link pick} all
   * become no-ops after dispose.
   */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.budgetLink?.detach(this);
    this.budgetLink = null;
    this.pooledOwner = null;
    this.invalidateWorkerPublications(false);
    super.dispose();
    if (this.shCacheRenderer) this.shCache?.dispose(this.shCacheRenderer);
    this.shCache = null;
    this.shCacheRenderer = null;
    this.sorter?.dispose();
    this.sorter = null;
    this.projectedSorter?.dispose();
    this.projectedSorter = null;
    this.projectedPipeline?.dispose();
    this.projectedPipeline = null;
    this.geometry.dispose();
    (this.material as THREE.Material).dispose();
    this.picker.dispose();
    // Leaving the pool releases this mesh's rows: `compact` accounts for every
    // row against a registered tenant, so a departing one must take its
    // allocations with it. Empty ranges hold no rows, and releasing their
    // `[0, 0)` placeholder would collide with a real free span at row 0.
    for (const record of this.ranges.values()) {
      if (record.rowCount > 0) this.pool.releaseRows(record.startRow, record.rowCount);
    }
    this.pool.unregister(this);
    // The pool's textures are disposed only by whoever owns the pool. A mesh
    // that built its own pool owns it; one handed a shared pool does not.
    if (this.ownsPool) this.pool.dispose();
    for (const texture of this.dataTextures) {
      if (!this.ownsPool && this.pool.isPoolTexture(texture)) continue;
      texture.dispose();
    }
    for (const channel of this.channels.values()) channel.texture.dispose();
    this.channels.clear();
    for (const cache of this.uploadStaging.values()) {
      for (const texture of cache.values()) texture.dispose();
    }
    this.uploadStaging.clear();
    this.halfEncodeBuffers.clear();
    // `sourceIndex` never sits in a geometry, so `geometry.dispose()` cannot
    // free its GPU buffer - release it through the renderer that uploaded it
    // (4 B/splat leaked per scene swap otherwise).
    if (this.lastRenderer) {
      releaseRendererAttributes(this.lastRenderer, [this.sourceIndexAttribute]);
      this.lastRenderer = null;
    }
    this.renderingOnlyRenderer = null;
    // Drop queued CPU work and cached references so nothing uploads or
    // rebuilds after teardown, and large arrays are unreachable promptly.
    this.pendingUploadRows = [];
    this.pendingCoreOnlyRows = [];
    this.queryGrid = null;
    this.ranges.clear();
    this.heldRows = 0;
  }

  /** Matches the viewport / focal / local-camera uniforms written by {@link update}. */
  private refreshProjectionUniforms(camera: THREE.Camera, renderer: THREE.WebGPURenderer): void {
    renderer.getDrawingBufferSize(_viewSize);
    this.writeViewUniforms(camera, _viewSize.x, _viewSize.y);
  }

  /**
   * Writes the three view-dependent uniforms - viewport, focal (splat screen
   * size), and the camera position in mesh-local space (SH view direction +
   * screen-radius math) - for a camera drawing into a viewport of the given
   * pixel size. {@link update} passes the canvas size (or, while an XR session
   * presents, the per-eye viewport); {@link renderView} passes its render
   * target's size.
   *
   * @param positionCamera - Camera whose world position seeds the SH view
   * direction and screen-radius math. Defaults to `camera`; in XR it is the
   * head, so both eyes shade from one cyclopean point while each still
   * projects through its own eye.
   */
  private writeViewUniforms(
    camera: THREE.Camera,
    viewportX: number,
    viewportY: number,
    positionCamera: THREE.Camera = camera,
  ): void {
    this.viewport.value.set(viewportX, viewportY);
    updateSplatFrustumMargin(this.viewport.value, this.frustumMargin.value, this.minSplatSizePx);
    const projection = camera.projectionMatrix.elements;
    const focalY = (projection[5] * viewportY) / 2;
    this.focal.value.set((projection[0] * viewportX) / 2, focalY);
    positionCamera.getWorldPosition(this.localCameraPosition.value);
    this.worldToLocal(this.localCameraPosition.value);
    this.shViewProjection.value
      .multiplyMatrices(camera.matrixWorldInverse, this.matrixWorld)
      .premultiply(camera.projectionMatrix);
    // Frontier cut: a splat draws while its projected node size ≈ target px, i.e.
    // own_size · focalY / distance ≤ targetPx ⇔ own_size / distance ≤ targetPx / focalY.
    // focalY is the vertical focal length in px, matching the view-space depth the
    // material uses as `distance`.
    if (this.foveationMode === 'frontier' && focalY > 0) {
      this.pixelScaleLimit.value = this.foveationLimitPx / focalY;
    }
  }

  /**
   * Self-adjusts {@link foveationLimitPx} so the frontier cut's drawn-splat count
   * tracks {@link foveationDrawBudget} (Spark's `maxSplats` feedback). Estimates
   * the drawn count by replaying the cut on a strided sample of the pool, then
   * coarsens (grows the limit) when over budget and refines (shrinks toward the
   * finest {@link foveationTargetPx}) when comfortably under. Throttled; a no-op
   * outside `'frontier'` mode.
   *
   * `viewportY` must be the **same** height {@link writeViewUniforms} is given
   * for this frame - the two share `foveationLimitPx` in pixels and each
   * converts it with its own `focalY`, so a mismatch (the full drawing buffer
   * here against a per-eye viewport there) makes the estimator judge a cut the
   * shader is not applying, and the ratchet runs away toward the maximum.
   */
  private adaptFoveationLimit(camera: THREE.Camera, viewportY: number): void {
    if (this.foveationMode !== 'frontier') return;
    const now = performance.now();
    if (now - this.lastFoveationAdaptAt < FOVEATION_ADAPT_MS) return;
    this.lastFoveationAdaptAt = now;

    const focalY = (camera.projectionMatrix.elements[5] * viewportY) / 2;
    if (!(focalY > 0)) return;
    const limit = this.foveationLimitPx / focalY;
    camera.getWorldPosition(_camLocal);
    this.worldToLocal(_camLocal);
    // model-view-projection into mesh-local space, so the estimate can frustum-
    // cull exactly like the material's `isVisible` - the budget is about splats
    // actually *on screen*, not the whole resident set (most of which sits behind
    // or beside the camera). Without this the limit over-coarsens ~6× and blurs.
    _adaptView.copy(camera.matrixWorld).invert();
    _adaptMvp.multiplyMatrices(_adaptView, this.matrixWorld).premultiply(camera.projectionMatrix);
    const m = _adaptMvp.elements;

    // Replay the material's frontier test (own_size from covariance trace,
    // signed parent_size in covarianceB.w) on every Nth in-frustum slot.
    const { covarianceA: cA, covarianceB: cB, centers } = this.backing;
    const slots = cB.length / 4;
    let sampled = 0;
    let drawn = 0;
    for (let i = 0; i < slots; i += FOVEATION_ADAPT_STRIDE) {
      const base = i * 4;
      const packedParent = cB[base + 3] as number;
      if (packedParent === 0) continue; // empty slot or non-frontier splat
      sampled++;
      const cx = centers[base] as number;
      const cy = centers[base + 1] as number;
      const cz = centers[base + 2] as number;
      // Frustum cull (clip-space, margin 1.2·w to match the material).
      const clipW = m[3] * cx + m[7] * cy + m[11] * cz + m[15];
      const margin = clipW * 1.2;
      const clipZ = m[2] * cx + m[6] * cy + m[10] * cz + m[14];
      if (clipZ <= -margin) continue;
      const clipX = m[0] * cx + m[4] * cy + m[8] * cz + m[12];
      if (clipX > margin || clipX < -margin) continue;
      const clipY = m[1] * cx + m[5] * cy + m[9] * cz + m[13];
      if (clipY > margin || clipY < -margin) continue;

      const trace = (cA[base] as number) + (cA[base + 3] as number) + (cB[base + 1] as number);
      const ownSize = 2 * Math.sqrt(Math.max(trace, 0) / 3);
      const isLeaf = packedParent < 0;
      const parentSize = Math.abs(packedParent);
      const dx = cx - _camLocal.x;
      const dy = cy - _camLocal.y;
      const dz = cz - _camLocal.z;
      const limitDist = limit * Math.sqrt(dx * dx + dy * dy + dz * dz);
      const ownCut = isLeaf ? 0 : ownSize;
      if (parentSize > limitDist && ownCut <= limitDist) drawn++;
    }
    if (sampled === 0) return;

    const estimatedDrawn = drawn * FOVEATION_ADAPT_STRIDE;
    const budget = this.foveationDrawBudget;
    if (estimatedDrawn > budget * 1.1) {
      this.foveationLimitPx = Math.min(this.foveationLimitPx * 1.15, FOVEATION_LIMIT_MAX_PX);
    } else if (estimatedDrawn < budget * 0.7) {
      this.foveationLimitPx = Math.max(this.foveationLimitPx / 1.12, this.foveationTargetPx);
    }
  }

  /** Records a written row span for GPU upload and the sort-worker mirror. */
  private markRowsWritten(start: number, count: number): void {
    // Sparse indexed writes often revisit the same row. Merge the latest span
    // before allocating another record; the flush still merges unordered spans.
    const last = this.pendingUploadRows[this.pendingUploadRows.length - 1];
    const end = start + count;
    if (last && start <= last.start + last.count && end >= last.start) {
      const mergedStart = Math.min(start, last.start);
      last.count = Math.max(end, last.start + last.count) - mergedStart;
      last.start = mergedStart;
      return;
    }
    this.pendingUploadRows.push({ start, count });
  }

  /** Enables atomic worker publication once the renderer has selected that path. */
  private enableWorkerPublicationBoundary(): void {
    if (this.workerPublicationEnabled) return;
    this.workerPublicationEnabled = true;
    // Nothing has been depth-sorted for this backend yet. Do not expose an
    // identity prefix merely because the CPU active list was already built.
    this.publishedActiveCount = 0;
    (this.geometry as THREE.InstancedBufferGeometry).instanceCount = 0;
  }

  /**
   * The sole worker-path publication point. Keep texture rows, depth order,
   * and count in this order: changing any one earlier visibly combines two
   * scenes (the historical streamed WebGL flash). This is deliberately not
   * folded into `flushPendingUploads` as a performance shortcut.
   */
  private prepareWorkerPublication(renderer: THREE.WebGPURenderer, byOwner = false): void {
    if (!this.workerPublicationEnabled) {
      this.flushPendingUploads(renderer);
      return;
    }
    const publication = this.workerPublicationPending;
    // A pooled owner publishes in step with its combined order, never earlier.
    if (!publication || (this.pooledOwner && !byOwner)) return;
    this.uploadCapturedPublication(renderer, publication.snapshot);
    // Rows land here, frames after the pool write that bumped
    // `contentRevision`. A SH cache refreshed in between read the old
    // textures and recorded that revision as current; force a full refresh.
    this.shCache?.invalidate();
    const draw = this.splatIndexAttribute.array as Float32Array;
    draw.set(publication.order, 0);
    this.splatIndexAttribute.clearUpdateRanges();
    if (publication.order.length > 0) {
      this.splatIndexAttribute.addUpdateRange(0, publication.order.length);
    }
    this.splatIndexAttribute.needsUpdate = true;
    (this.geometry as THREE.InstancedBufferGeometry).instanceCount =
      publication.snapshot.activeCount;
    this.publishedActiveCount = publication.snapshot.activeCount;
    this.drawListSorted = true;
    this.sortedActiveListVersion = publication.snapshot.activeListVersion;
    this.workerPublicationPending = null;
    this.onActiveListReady(publication.snapshot.activeListVersion);
  }

  /**
   * Captures the current CPU scene into the sole worker request allowed in flight.
   * These copies are bounded by merged dirty rows, never a duplicate pool; they
   * must nevertheless remain immutable until the reply publishes.
   */
  private captureWorkerPublication(withIndices = true): WorkerSortSnapshot | null {
    if (this.workerSnapshotInFlight || this.workerPublicationPending) return null;
    // The snapshot carries whole rows; core-only rows marked before the
    // worker boundary was enabled travel as whole rows too.
    if (this.pendingCoreOnlyRows.length > 0) {
      this.pendingUploadRows.push(...this.pendingCoreOnlyRows);
      this.pendingCoreOnlyRows = [];
    }
    const width = SplatMesh.DATA_TEXTURE_WIDTH;
    const coreRows = mergeUploadRows(this.pendingUploadRows).map((row) => {
      const offset = row.start * width * 4;
      const length = row.count * width * 4;
      return {
        ...row,
        centers: this.backing.centers.slice(offset, offset + length),
        colors: this.backing.colors.slice(offset, offset + length),
        covarianceA: this.backing.covarianceA.slice(offset, offset + length),
        covarianceB: this.backing.covarianceB.slice(offset, offset + length),
        shPacked:
          this.packedShBands === 0
            ? []
            : this.backing.shPacked.map((data) => data.slice(offset, offset + length)),
      };
    });
    this.pendingUploadRows = [];
    const channels = new Map<string, readonly CapturedChannelRows[]>();
    for (const [name, channel] of this.channels) {
      const rows = mergeUploadRows(channel.pendingRows).map((row) => {
        const offset = row.start * width;
        const length = row.count * width;
        return { ...row, data: channel.backing.slice(offset, offset + length) };
      });
      channel.pendingRows = [];
      if (rows.length > 0) channels.set(name, rows);
    }
    const spans = this.currentWorkerSpans();
    const activeIndices = withIndices
      ? (this.sourceIndexAttribute.array as Uint32Array).slice(0, this.activeCount)
      : EMPTY_INDICES;
    const snapshot: WorkerPublicationSnapshot = {
      generation: ++this.workerPublicationGeneration,
      activeCount: this.activeCount,
      activeListVersion: this.activeListVersion,
      spans,
      activeIndices,
      coreRows,
      channels,
    };
    this.workerSnapshotInFlight = snapshot;
    return {
      requestId: snapshot.generation,
      spans,
      indices: activeIndices,
      centerWrites: coreRows.map((row) => ({
        start: row.start * width,
        centers: row.centers,
        sourceIds: this.perSourceSort?.sourceIds.slice(
          row.start * width,
          (row.start + row.count) * width,
        ),
      })),
    };
  }

  private currentWorkerSpans(): Uint32Array {
    const spans = new Uint32Array(this.ranges.size * 2);
    let cursor = 0;
    for (const record of this.ranges.values()) {
      if (!record.active) continue;
      const count = record.activePrefix ?? record.count;
      if (count === 0) continue;
      spans[cursor++] = record.start;
      spans[cursor++] = count;
    }
    return spans.subarray(0, cursor);
  }

  private queueWorkerPublication(requestId: number, order: Uint32Array): void {
    const snapshot = this.workerSnapshotInFlight;
    if (!snapshot || snapshot.generation !== requestId || this.disposed) return;
    this.workerSnapshotInFlight = null;
    // The generation, rather than the current span layout, identifies this
    // result: a RAD replacement may reuse every pool slot while changing all
    // of its contents.
    this.workerPublicationPending = { snapshot, order };
  }

  private restoreWorkerPublication(requestId: number): void {
    const snapshot = this.workerSnapshotInFlight;
    if (!snapshot || snapshot.generation !== requestId) return;
    this.workerSnapshotInFlight = null;
    // Requeue coverage, not old bytes. A later CPU mutation may already own a
    // row; the retry must capture that latest backing rather than overwrite it.
    this.pendingUploadRows.push(...snapshot.coreRows.map(({ start, count }) => ({ start, count })));
    for (const [name, rows] of snapshot.channels) {
      const channel = this.channels.get(name);
      if (channel) channel.pendingRows.push(...rows.map(({ start, count }) => ({ start, count })));
    }
    this.invalidateSort();
  }

  /** Invalidates replies owned by a discarded sorter and releases their copies. */
  private invalidateWorkerPublications(requeue = true): void {
    const snapshots = [
      this.workerSnapshotInFlight,
      this.workerPublicationPending?.snapshot ?? null,
    ];
    this.workerSnapshotInFlight = null;
    this.workerPublicationPending = null;
    if (!requeue) return;
    for (const snapshot of snapshots) {
      if (!snapshot) continue;
      this.pendingUploadRows.push(
        ...snapshot.coreRows.map(({ start, count }) => ({ start, count })),
      );
      for (const [name, rows] of snapshot.channels) {
        const channel = this.channels.get(name);
        if (channel)
          channel.pendingRows.push(...rows.map(({ start, count }) => ({ start, count })));
      }
    }
  }

  /** Uploads exact snapshot bytes; never read mutable CPU backing during publication. */
  private uploadCapturedPublication(
    renderer: THREE.WebGPURenderer,
    snapshot: WorkerPublicationSnapshot,
  ): void {
    const floatType = this.poolFloatTextures === 'float16' ? THREE.HalfFloatType : THREE.FloatType;
    for (const row of snapshot.coreRows) {
      this.uploadCapturedRow(renderer, row.start, row.count, 4, [
        {
          key: 'centers',
          texture: this.centersTexture,
          data: splatCenterUploadData(this.centersTexture, row.centers),
          type: this.centersTexture.type,
          encodeHalf: this.poolFloatTextures === 'float16',
        },
        {
          key: 'colors',
          texture: this.dataTextures[1] as THREE.DataTexture,
          data: row.colors,
          type: THREE.UnsignedByteType,
        },
        {
          key: 'covarianceA',
          texture: this.dataTextures[2] as THREE.DataTexture,
          data: row.covarianceA,
          type: floatType,
          encodeHalf: this.poolFloatTextures === 'float16',
        },
        {
          key: 'covarianceB',
          texture: this.dataTextures[3] as THREE.DataTexture,
          data: row.covarianceB,
          type: THREE.FloatType,
        },
      ]);
      if (this.shPackedTextures.length > 0) {
        this.uploadCapturedRow(
          renderer,
          row.start,
          row.count,
          4,
          this.shPackedTextures.map((texture, group) => ({
            key: `shPacked${group}`,
            texture,
            data: row.shPacked[group] as Uint32Array,
            type: THREE.UnsignedIntType,
          })),
        );
      }
    }
    for (const [name, rows] of snapshot.channels) {
      const channel = this.channels.get(name);
      if (!channel) continue;
      for (const row of rows) {
        this.uploadCapturedRow(renderer, row.start, row.count, 1, [
          {
            key: `channel:${name}`,
            texture: channel.texture,
            data: row.data,
            type: channel.textureType,
          },
        ]);
      }
    }
  }

  private uploadCapturedRow(
    renderer: THREE.WebGPURenderer,
    start: number,
    count: number,
    components: number,
    entries: {
      key: string;
      texture: THREE.DataTexture;
      data: Float32Array | Uint8Array | Uint32Array;
      type: THREE.TextureDataType;
      encodeHalf?: boolean;
    }[],
  ): void {
    const width = SplatMesh.DATA_TEXTURE_WIDTH;
    for (const { key, texture, data, type, encodeHalf } of entries) {
      let stagingData: Float32Array | Uint8Array | Uint32Array | Uint16Array = data;
      if (encodeHalf) {
        const half = this.acquireHalfEncodeBuffer(key, data.length);
        encodeFloat32ToHalf(data as Float32Array, half, 0, data.length);
        stagingData = half;
      }
      const staging = this.acquireUploadStaging(
        key,
        stagingData,
        width,
        count,
        texture.format,
        type,
        components,
      );
      _uploadSrcRegion.min.set(0, 0);
      _uploadSrcRegion.max.set(width, count);
      renderer.copyTextureToTexture(
        staging,
        texture,
        _uploadSrcRegion,
        _uploadPosition.set(0, start),
      );
      this.updateTimings.textureCopyCount++;
      this.updateTimings.textureCopyBytes +=
        count * width * components * stagingData.BYTES_PER_ELEMENT;
    }
  }

  /** Appends one newly active pool range to the packed source-index list. */
  private activateRecord(record: RangeRecord): void {
    const count = record.activePrefix ?? record.count;
    if (count === 0) return;
    // Defensive: callers pre-check, but a `TypedArray.set` overflow below would
    // land after `queryEpoch` and the active count had already moved.
    this.assertDrawCapacity('activateRecord', count);
    this.queryEpoch++;
    const source = this.sourceIndexAttribute.array as Uint32Array;
    const identity = this.getPoolIndexTemplate();
    const activeStart = this.activeCount;
    source.set(identity.subarray(record.start, record.start + count), activeStart);
    this.activeSlotByPoolIndex.set(
      identity.subarray(activeStart, activeStart + count),
      record.start,
    );
    this.activeCount += count;
    this.commitActiveListMutation(activeStart, count);
  }

  /**
   * Removes one active range and backfills its holes from the packed tail.
   * The common contiguous case uses one native block copy; the fallback
   * handles a range split by earlier tail backfills in O(record.count).
   */
  private deactivateRecord(record: RangeRecord): void {
    const activeLen = record.activePrefix ?? record.count;
    if (activeLen === 0) return;
    this.queryEpoch++;
    const source = this.sourceIndexAttribute.array as Uint32Array;
    const firstSlot = this.activeSlotByPoolIndex[record.start] as number;
    let contiguous = true;
    for (let index = 1; index < activeLen; index++) {
      if (this.activeSlotByPoolIndex[record.start + index] !== firstSlot + index) {
        contiguous = false;
        break;
      }
    }

    let dirtyStart = this.activeCount;
    let dirtyEnd = 0;
    if (contiguous) {
      const nextActiveCount = this.activeCount - activeLen;
      const copyCount = Math.min(activeLen, Math.max(0, nextActiveCount - firstSlot));
      if (copyCount > 0) {
        source.copyWithin(firstSlot, this.activeCount - copyCount, this.activeCount);
        for (let index = 0; index < copyCount; index++) {
          const movedPoolIndex = source[firstSlot + index] as number;
          this.activeSlotByPoolIndex[movedPoolIndex] = firstSlot + index;
        }
        dirtyStart = firstSlot;
        dirtyEnd = firstSlot + copyCount;
      }
      this.activeCount = nextActiveCount;
    } else {
      for (let poolIndex = record.start; poolIndex < record.start + activeLen; poolIndex++) {
        const slot = this.activeSlotByPoolIndex[poolIndex] as number;
        const lastSlot = this.activeCount - 1;
        if (slot !== lastSlot) {
          const movedPoolIndex = source[lastSlot] as number;
          source[slot] = movedPoolIndex;
          this.activeSlotByPoolIndex[movedPoolIndex] = slot;
          dirtyStart = Math.min(dirtyStart, slot);
          dirtyEnd = Math.max(dirtyEnd, slot + 1);
        }
        this.activeCount--;
      }
      dirtyEnd = Math.min(dirtyEnd, this.activeCount);
    }

    this.commitActiveListMutation(dirtyStart, Math.max(0, dirtyEnd - dirtyStart));
  }

  /** Uploads only the changed packed slots and invalidates the current depth order. */
  private commitActiveListMutation(start: number, count: number): void {
    this.commitActiveListMutationRanges(count > 0 ? [{ start, count }] : []);
  }

  private commitActiveListMutationRanges(ranges: readonly UploadRowSpan[]): void {
    for (const range of ranges) {
      addMergedUpdateRange(this.sourceIndexAttribute, range.start, range.count);
    }
    const retainGpuDraw = this.shouldRetainGpuDrawList();
    if (retainGpuDraw) {
      this.gpuDrawListHeld = true;
      this.sourceIndexAttribute.needsUpdate = false;
    } else if (ranges.length > 0) this.sourceIndexAttribute.needsUpdate = true;

    // Until the asynchronous WebGL worker returns, keep its draw list on a
    // valid unsorted active permutation. WebGPU compute sorters overwrite
    // the draw storage themselves and do not need this CPU mirror — including
    // the first commit, before {@link sorter} exists, otherwise the following
    // `needsUpdate` upload clobbers the GPU sort and the first frames draw
    // pool order (the noisy "unsorted" picture).
    if (this.usesCpuDrawList() && !this.workerPublicationEnabled) {
      const source = this.sourceIndexAttribute.array as Uint32Array;
      const draw = this.splatIndexAttribute.array as Float32Array;
      if (this.drawListSorted) {
        // The draw list holds a depth permutation; a slot-wise patch (or a
        // bare instanceCount truncation on removal, count === 0 here) would
        // draw removed splats twice and drop live ones until the worker's
        // next order arrives. Resync the whole drawn prefix to the identity
        // active order instead - one frame unsorted beats frames of garbage.
        // Later mutations in the same tick take the cheap patch path below.
        draw.set(source.subarray(0, this.activeCount));
        if (this.activeCount > 0) {
          addMergedUpdateRange(this.splatIndexAttribute, 0, this.activeCount);
        }
        this.splatIndexAttribute.needsUpdate = true;
        this.drawListSorted = false;
      } else if (ranges.length > 0) {
        for (const range of ranges) {
          draw.set(source.subarray(range.start, range.start + range.count), range.start);
          addMergedUpdateRange(this.splatIndexAttribute, range.start, range.count);
        }
        this.splatIndexAttribute.needsUpdate = true;
      }
    }
    if (!this.workerPublicationEnabled && !retainGpuDraw) {
      (this.geometry as THREE.InstancedBufferGeometry).instanceCount = this.activeCount;
    }
    this.activeListVersion++;
    this.sortScheduler.invalidateContent();
  }

  /**
   * WebGL / explicit `sortStrategy: 'worker'` draw through a CPU permutation
   * that must stay a valid active-list identity until the worker returns.
   * WebGPU counting/radix scatter into `splatIndex` themselves — even on the
   * first commit, before {@link sorter} is constructed.
   */
  private usesCpuDrawList(): boolean {
    if (this.sorter?.kind === 'worker') return true;
    if (this.sorter !== null) return false;
    if (this.sortStrategy === 'worker') return true;
    const backend = this.lastRenderer?.backend as { isWebGPUBackend?: boolean } | undefined;
    return backend?.isWebGPUBackend !== true;
  }

  /** Rewrites the active-splat list (pool indices, range by range). */
  protected rebuildActiveList(): void {
    const source = this.sourceIndexAttribute.array as Uint32Array;
    const identity = this.getPoolIndexTemplate();
    this.clearActiveSlotMap(source, this.activeCount);
    let cursor = 0;
    for (const record of this.ranges.values()) {
      if (!record.active) continue;
      // Honor a partial activation: only the used prefix of a page-table slab
      // participates (matching activateRecord), never the whole allocation.
      const count = record.activePrefix ?? record.count;
      source.set(identity.subarray(record.start, record.start + count), cursor);
      this.activeSlotByPoolIndex.set(identity.subarray(cursor, cursor + count), record.start);
      cursor += count;
    }
    this.activeCount = cursor;
    this.sourceIndexAttribute.clearUpdateRanges();
    if (cursor > 0) this.sourceIndexAttribute.addUpdateRange(0, cursor);
    const retainGpuDraw = this.shouldRetainGpuDrawList();
    if (retainGpuDraw) {
      this.gpuDrawListHeld = true;
      this.sourceIndexAttribute.needsUpdate = false;
    } else this.sourceIndexAttribute.needsUpdate = true;

    // Without a GPU sorter the draw list must hold the active pool indices
    // itself, or the first instances would render pool slots 0..n-1
    // regardless of where the active ranges live. The CPU sorter then
    // replaces this identity order asynchronously.
    if (this.usesCpuDrawList() && !this.workerPublicationEnabled) {
      const draw = this.splatIndexAttribute.array as Float32Array;
      draw.set(source.subarray(0, cursor));
      this.splatIndexAttribute.clearUpdateRanges();
      if (cursor > 0) this.splatIndexAttribute.addUpdateRange(0, cursor);
      this.splatIndexAttribute.needsUpdate = true;
      this.drawListSorted = false;
    }
    if (!this.workerPublicationEnabled && !retainGpuDraw) {
      (this.geometry as THREE.InstancedBufferGeometry).instanceCount = cursor;
    }

    // Pool-index changes invalidate the current draw order. Force the next
    // sort instead of displaying a stale permutation during a streaming swap.
    this.activeListVersion++;
    this.sortScheduler.invalidateContent();
  }

  /** Clears only the pool indices that were active, not the whole pool map. */
  private clearActiveSlotMap(source: Uint32Array, count: number): void {
    if (this.rebuildingCompactedPool) return;
    const end = Math.min(count, source.length);
    for (let slot = 0; slot < end; slot++) {
      this.activeSlotByPoolIndex[source[slot] as number] = 0xffffffff;
    }
  }

  /** The pool's reusable index ramp; shared by every mesh drawing from it. */
  private getPoolIndexTemplate(): Uint32Array {
    return this.pool.indexTemplate();
  }

  /**
   * Uploads rows written since the last flush by copying only those rows
   * through a staging texture. (Constructor-time writes never appear here;
   * they ride the textures' initial full upload instead.)
   */
  private flushPendingUploads(renderer: THREE.WebGPURenderer): void {
    // The four core pool textures share one dirty-row set (they are written
    // together), each RGBA (4 components); core-only rows join it, and only
    // the whole rows reach the packed SH below.
    if (this.pendingUploadRows.length > 0 || this.pendingCoreOnlyRows.length > 0) {
      const coreOnly = this.pendingCoreOnlyRows.length > 0;
      const rows = mergeUploadRows(
        coreOnly
          ? [...this.pendingUploadRows, ...this.pendingCoreOnlyRows]
          : this.pendingUploadRows,
      );
      const shRows = coreOnly ? mergeUploadRows(this.pendingUploadRows) : rows;
      const floatType =
        this.poolFloatTextures === 'float16' ? THREE.HalfFloatType : THREE.FloatType;
      this.uploadRows(renderer, rows, 4, [
        {
          key: 'centers',
          texture: this.centersTexture,
          data: splatCenterUploadData(this.centersTexture, this.backing.centers),
          type: this.centersTexture.type,
          encodeHalf: this.poolFloatTextures === 'float16',
        },
        {
          key: 'colors',
          texture: this.dataTextures[1] as THREE.DataTexture,
          data: this.backing.colors,
          type: THREE.UnsignedByteType,
        },
        {
          key: 'covarianceA',
          texture: this.dataTextures[2] as THREE.DataTexture,
          data: this.backing.covarianceA,
          type: floatType,
          encodeHalf: this.poolFloatTextures === 'float16',
        },
        {
          key: 'covarianceB',
          texture: this.dataTextures[3] as THREE.DataTexture,
          data: this.backing.covarianceB,
          type: THREE.FloatType,
        },
      ]);
      // Packed SH is written by the same calls and so shares the whole rows
      // (not the core-only ones), but it is an integer format and cannot ride
      // the same copy.
      if (this.shPackedTextures.length > 0 && shRows.length > 0) {
        this.uploadRows(
          renderer,
          shRows,
          4,
          this.shPackedTextures.map((texture, group) => ({
            key: `shPacked${group}`,
            texture,
            data: this.backing.shPacked[group] as Uint32Array,
            type: THREE.UnsignedIntType,
          })),
        );
      }
      this.pendingUploadRows = [];
      this.pendingCoreOnlyRows = [];
    }
    // Each channel is single-component (Red) and tracks its own dirty rows.
    for (const [name, channel] of this.channels.entries()) {
      if (channel.pendingRows.length === 0) continue;
      const rows = mergeUploadRows(channel.pendingRows);
      this.uploadRows(renderer, rows, 1, [
        {
          key: `channel:${name}`,
          texture: channel.texture,
          data: channel.backing,
          type: channel.textureType,
        },
      ]);
      channel.pendingRows = [];
    }
  }

  /**
   * Packs float32 CPU backing into the half GPU images for centers/covA.
   * Used once after a static constructor write so the initial `needsUpdate`
   * upload carries half bits (staging is skipped for that path).
   */
  private syncHalfFloatPoolImages(): void {
    const centersTex = this.dataTextures[0] as THREE.DataTexture;
    const covATex = this.dataTextures[2] as THREE.DataTexture;
    const centersImg = centersTex.image.data as Uint16Array;
    const covAImg = covATex.image.data as Uint16Array;
    encodeFloat32ToHalf(this.backing.centers, centersImg);
    encodeFloat32ToHalf(this.backing.covarianceA, covAImg);
    centersTex.needsUpdate = true;
    covATex.needsUpdate = true;
  }

  /**
   * Uploads the given row spans of one or more same-layout pool textures via
   * per-region staging copies. Callers provide normalized spans so shared core
   * and packed-SH rows use one merge. The copyTextureToTexture call count, not
   * pixel volume, dominates. Staging textures are sized to a power-of-two
   * height bucket and reused; only the live row count is copied into the pool.
   */
  private uploadRows(
    renderer: THREE.WebGPURenderer,
    rows: readonly UploadRowSpan[],
    components: number,
    entries: {
      key: string;
      texture: THREE.DataTexture;
      data: Float32Array | Uint8Array | Uint32Array;
      type: THREE.TextureDataType;
      /** When set, `data` is float32 backing encoded to half bits for staging. */
      encodeHalf?: boolean;
    }[],
  ): void {
    const width = SplatMesh.DATA_TEXTURE_WIDTH;
    for (const region of rows) {
      for (const { key, texture, data, type, encodeHalf } of entries) {
        const view = data.subarray(
          region.start * width * components,
          (region.start + region.count) * width * components,
        );
        let stagingData: Float32Array | Uint8Array | Uint32Array | Uint16Array = view;
        if (encodeHalf) {
          const half = this.acquireHalfEncodeBuffer(key, view.length);
          encodeFloat32ToHalf(view as Float32Array, half, 0, view.length);
          stagingData = half;
        }
        const staging = this.acquireUploadStaging(
          key,
          stagingData,
          width,
          region.count,
          texture.format,
          type,
          components,
        );
        _uploadSrcRegion.min.set(0, 0);
        _uploadSrcRegion.max.set(width, region.count);
        renderer.copyTextureToTexture(
          staging,
          texture,
          _uploadSrcRegion,
          _uploadPosition.set(0, region.start),
        );
        this.updateTimings.textureCopyCount++;
        this.updateTimings.textureCopyBytes +=
          region.count * width * components * stagingData.BYTES_PER_ELEMENT;
      }
    }
  }

  /** Reuses a same-length half encode buffer for one staging key. */
  private acquireHalfEncodeBuffer(key: string, length: number): Uint16Array {
    const existing = this.halfEncodeBuffers.get(key);
    if (existing && existing.length >= length) return existing.subarray(0, length);
    // Bucket half buffers the same way as staging heights so alternating RAD
    // row counts do not allocate a new encode scratch every flush.
    const bucketLength = uploadStagingBucketHeight(length);
    const buffer = new Uint16Array(bucketLength);
    this.halfEncodeBuffers.set(key, buffer);
    return buffer.subarray(0, length);
  }

  /**
   * Reuses a power-of-two-height staging texture for this upload. WebGPU
   * texture dimensions are immutable, so each cached entry is a height bucket;
   * {@link uploadRows} copies only the live row count via `srcRegion`. Keeping
   * a small LRU per channel avoids recreating staging resources when a stream
   * alternates among many exact row counts.
   */
  private acquireUploadStaging(
    key: string,
    data: Float32Array | Uint8Array | Uint32Array | Uint16Array,
    width: number,
    height: number,
    format: THREE.AnyPixelFormat,
    type: THREE.TextureDataType,
    components: number,
  ): THREE.DataTexture {
    const bucketHeight = uploadStagingBucketHeight(height);
    let cache = this.uploadStaging.get(key);
    if (!cache) {
      cache = new Map();
      this.uploadStaging.set(key, cache);
    }
    const existing = cache.get(bucketHeight);
    if (existing) {
      const imageData = existing.image.data as
        Float32Array | Uint8Array | Uint32Array | Uint16Array;
      imageData.set(data);
      existing.needsUpdate = true;
      // Map insertion order supplies a tiny LRU without another allocation.
      cache.delete(bucketHeight);
      cache.set(bucketHeight, existing);
      return existing;
    }
    const bucketSamples = width * bucketHeight * components;
    let stagingData: Float32Array | Uint8Array | Uint32Array | Uint16Array;
    if (data instanceof Uint16Array) {
      stagingData = new Uint16Array(bucketSamples);
    } else if (data instanceof Uint8Array) {
      stagingData = new Uint8Array(bucketSamples);
    } else if (data instanceof Uint32Array) {
      stagingData = new Uint32Array(bucketSamples);
    } else {
      stagingData = new Float32Array(bucketSamples);
    }
    stagingData.set(data);
    // These are uncompressed pool/channel DataTextures; three's base Texture
    // type also permits compressed formats, which this staging path never uses.
    const texture = new THREE.DataTexture(
      stagingData,
      width,
      bucketHeight,
      format as THREE.PixelFormat,
      type,
    );
    // An integer texture cannot be filtered; a staging texture that says
    // otherwise is rejected when its GPU descriptor is built.
    if (format === THREE.RGBAIntegerFormat) {
      texture.magFilter = THREE.NearestFilter;
      texture.minFilter = THREE.NearestFilter;
    }
    texture.needsUpdate = true;
    cache.set(bucketHeight, texture);
    if (cache.size > UPLOAD_STAGING_CACHE_SIZE) {
      const oldestHeight = cache.keys().next().value as number;
      cache.get(oldestHeight)?.dispose();
      cache.delete(oldestHeight);
    }
    this.updateTimings.stagingTextureAllocations++;
    return texture;
  }

  /** Gathers everything the material graph reads. See `splat-mesh-material.ts`. */
  private graphInputs(
    textures: SplatMaterialTextures,
    sh: SplatShInputs | null,
  ): SplatMaterialBuildInputs {
    return {
      textures,
      sh,
      ...(this.shCache ? { shFinalColor: this.shCache.finalColor } : {}),
      sourcePlacement: this.perSourceSort,
      displayColorModifier: this.displayColorModifierValue,
      // The uniform node instances, shared with the pick graph on purpose: one
      // per-frame write then reaches both.
      uniforms: {
        focal: this.focal,
        viewport: this.viewport,
        frustumMargin: this.frustumMargin,
        localCameraPosition: this.localCameraPosition,
        pixelScaleLimit: this.pixelScaleLimit,
        revealMultiplier: this.revealMultiplier,
        dofFocusDistance: this.dofFocusDistance,
        dofAperture: this.dofAperture,
        screenBandMin: this.screenBandMin,
        screenBandMax: this.screenBandMax,
      },
      pick: this.picker.uniforms,
      settings: {
        maxStdDev: this.maxStdDev,
        minSplatSizePx: this.minSplatSizePx,
        antialias: this.antialias,
        projectedFilterProfile: this.projectedFilterProfile,
        srgbOutput: this.srgbOutput,
        performanceProfile: this.performanceProfileValue,
        maxScreenRadiusPx: this.maxSplatScreenRadius,
        minScreenRadiusPx: this.minSplatScreenRadius,
        foveationMode: this.foveationMode,
        maxAspect: this.maxSplatAspect,
        lodAlpha: this.lodAlpha,
        minPixelSize: this.resolvedContributionCulls().minPixelSize,
        minContribution: this.resolvedContributionCulls().minContribution,
      },
      // The live map: a rebuild after defineChannel must see the new entry.
      channels: this.channels,
      modifiers: this.modifierList,
    };
  }

  private buildMaterial(textures: SplatMaterialTextures, sh: SplatShInputs | null): void {
    const inputs = this.graphInputs(textures, sh);
    if (this.computeProjectionActive && this.projectedPipeline) {
      inputs.projected = {
        clipCenters: this.projectedPipeline.buffers.clipCenters,
        axes: this.projectedPipeline.buffers.axes,
        parameters: this.projectedPipeline.buffers.parameters,
        capacity: this.capacity,
        packedColor: this.projectedPipeline.packedColor,
      };
    }
    applySplatMaterialGraph(this.material as THREE.NodeMaterial, 'display', inputs);
    // Keeps the two graphs in step; a no-op until the first pick builds one.
    this.picker.rebuildMaterial();
  }

  private clearShCache(): void {
    if (!this.shCache) return;
    if (this.shCacheRenderer) this.shCache.dispose(this.shCacheRenderer);
    this.shCache = null;
    this.shCacheSh = null;
    this.shCacheRenderer = null;
    this.buildMaterial(this.materialInputs.textures, this.materialInputs.sh);
    (this.material as THREE.Material).needsUpdate = true;
  }

  private webGpuBackend(renderer: THREE.WebGPURenderer): {
    isWebGPUBackend?: boolean;
    device?: {
      adapterInfo?: {
        vendor?: string;
        architecture?: string;
        device?: string;
        description?: string;
        isFallbackAdapter?: boolean;
      };
      limits?: {
        maxTextureDimension2D?: number;
      };
    };
  } {
    return renderer.backend as unknown as {
      isWebGPUBackend?: boolean;
      device?: {
        adapterInfo?: {
          vendor?: string;
          architecture?: string;
          device?: string;
          description?: string;
          isFallbackAdapter?: boolean;
        };
        limits?: {
          maxTextureDimension2D?: number;
        };
      };
    };
  }

  /** Reads the adapter and device signals of the auto projection policy. */
  private readAutomaticProjectionDevice(
    renderer: THREE.WebGPURenderer,
  ): NonNullable<SplatMesh['automaticProjectionDevice']> {
    const backend = this.webGpuBackend(renderer);
    const adapterInfo = backend.device?.adapterInfo;
    const hasAdapterIdentity =
      adapterInfo !== undefined &&
      (adapterInfo.isFallbackAdapter === true ||
        [
          adapterInfo.vendor,
          adapterInfo.architecture,
          adapterInfo.device,
          adapterInfo.description,
        ].some((value) => typeof value === 'string' && value.length > 0));
    const adapterText = [
      adapterInfo?.vendor,
      adapterInfo?.architecture,
      adapterInfo?.device,
      adapterInfo?.description,
    ]
      .join(' ')
      .toLowerCase();
    return {
      isWebGpu: backend.isWebGPUBackend === true,
      gpuClass: hasAdapterIdentity ? classifySplatGpuClass(adapterInfo) : undefined,
      // Only NVIDIA Ampere has the full measured static-SH corpus so far.
      // A generic discrete adapter is not evidence that this policy will win.
      isValidatedDeviceClass:
        /nvidia/.test(adapterText) && /ampere|ga10[2-9]|rtx\s*30/.test(adapterText),
      isAppleSiliconMac: this.isAppleSiliconMac(renderer),
      isMobile: detectSplatDeviceProfile()?.isMobile === true,
    };
  }

  /** Resolves and locks the auto projection decision from reusable scene and device signals. */
  private resolvedProjectionStrategy(renderer: THREE.WebGPURenderer): 'vertex' | 'compute' {
    if (this.projectionStrategyValue === 'vertex') return 'vertex';
    if (this.projectionStrategyValue.mode === 'explicit') return 'compute';
    if (this.automaticProjectionStrategy !== null) return this.automaticProjectionStrategy;
    this.automaticProjectionDevice ??= this.readAutomaticProjectionDevice(renderer);
    const culls = this.resolvedContributionCulls();
    const result = this.projectionStrategyValue.resolveAutomatic({
      capacity: this.capacity,
      hasSh: this.materialInputs.sh !== null,
      hasBalancedContributionCulls: culls.minPixelSize >= 2 && culls.minContribution >= 3,
      isStatic: this.isStatic,
      ownsPool: this.ownsPool,
      isXr: renderer.xr?.isPresenting === true,
      isUnifiedSource: this.unifiedPickVisibility !== null,
      hasSourcePlacement: this.perSourceSort !== null,
      hasModifiers: this.modifierList.length > 0,
      usesCountingSort: this.sortStrategy === 'counting',
      usesFoveation:
        this.foveationMode === 'frontier' ||
        (this.foveationMode === 'band' &&
          (this.minSplatScreenRadius > 0 || this.maxSplatScreenRadius > 0)),
      ...this.automaticProjectionDevice,
    });
    this.automaticProjectionReason = result.reason;
    // A reveal that ends, a released unified owner or a finished XR session must not
    // leave the mesh on vertex projection for good: ask again on the next prepare.
    if (result.strategy === 'vertex' && TRANSIENT_AUTO_PROJECTION_REASONS.has(result.reason)) {
      return 'vertex';
    }
    this.automaticProjectionStrategy = result.strategy;
    return result.strategy;
  }

  /** Apple Silicon and auto-selected desktop compute paths use generated final color. */
  private appleMacAutoSmallWorkload(renderer: THREE.WebGPURenderer): boolean {
    if (this.shEvaluation !== 'auto' || this.capacity >= APPLE_MAC_AUTO_SH_MIN_SPLATS) return false;
    return this.isAppleSiliconMac(renderer);
  }

  /** macOS without touch on an Apple/Metal WebGPU adapter. */
  private isAppleSiliconMac(renderer: THREE.WebGPURenderer): boolean {
    const adapter = this.webGpuBackend(renderer).device?.adapterInfo;
    const text = [adapter?.vendor, adapter?.architecture, adapter?.device, adapter?.description]
      .join(' ')
      .toLowerCase();
    const nav = typeof navigator === 'undefined' ? null : navigator;
    const platform = nav
      ? ((nav as Navigator & { userAgentData?: { platform?: string } }).userAgentData?.platform ??
        nav.platform)
      : '';
    return (
      (platform === 'macOS' || /mac/i.test(platform)) &&
      (nav?.maxTouchPoints ?? 0) <= 1 &&
      (text.includes('apple') || text.includes('metal'))
    );
  }

  private shEvaluationWantsCompute(renderer: THREE.WebGPURenderer): boolean {
    if (this.shEvaluation === 'compute') return true;
    if (this.shEvaluation !== 'auto') return false;
    const adapterInfo = this.webGpuBackend(renderer).device?.adapterInfo;
    const adapterText = [
      adapterInfo?.vendor,
      adapterInfo?.architecture,
      adapterInfo?.device,
      adapterInfo?.description,
    ]
      .join(' ')
      .toLowerCase();
    const nav = typeof navigator === 'undefined' ? null : navigator;
    const platform = nav
      ? ((nav as Navigator & { userAgentData?: { platform?: string } }).userAgentData?.platform ??
        nav.platform)
      : '';
    // iPadOS can request a desktop UA and report MacIntel. maxTouchPoints keeps
    // those devices out until the mobile SH path has physical validation.
    const appleMac =
      (platform === 'macOS' || /mac/i.test(platform)) &&
      (nav?.maxTouchPoints ?? 0) <= 1 &&
      (adapterText.includes('apple') || adapterText.includes('metal'));
    return (
      (appleMac && this.capacity >= APPLE_MAC_AUTO_SH_MIN_SPLATS) ||
      (isAutomaticProjectionStrategy(this.projectionStrategyValue) &&
        this.automaticProjectionStrategy === 'compute')
    );
  }

  /**
   * Synchronous SH-cache capability gate shared by evaluation and projection.
   * Independent of `shEvaluation` so both call sites agree within a frame.
   */
  private shComputeCacheIneligibleReason(renderer: THREE.WebGPURenderer): string | null {
    const backend = this.webGpuBackend(renderer);
    const sh = this.materialInputs.sh;
    const limits = backend.device?.limits;
    const bytes = this.capacity * 4;
    const shCacheHeight = Math.ceil(this.capacity / SplatMesh.DATA_TEXTURE_WIDTH);
    if (backend.isWebGPUBackend !== true) return 'webgl';
    // A shared pool is not cacheable - another mesh can write slots this
    // cache never hears about. An owned dynamic pool is: the cache is
    // pool-indexed, every pool write bumps `contentRevision`, and a deferred
    // worker publication invalidates it on upload.
    if (!this.ownsPool) return 'shared-pool';
    // The automatic cohorts (Apple Mac, auto compute projection) were measured
    // on static meshes only. A streaming pool refreshes the whole cache on
    // every install, so it needs an explicit opt-in until benchmarked.
    if (!this.isStatic && this.shEvaluation !== 'compute') return 'auto-dynamic-pool';
    if (this.perSourceSort !== null) return 'source-placement';
    if (this.modifierList.length > 0) return 'modifiers';
    if (this.unifiedPickVisibility !== null) return 'unified-source';
    if (renderer.xr?.isPresenting) return 'xr';
    if (sh === null) return 'sh-disabled';
    if (!limits || shCacheHeight > (limits.maxTextureDimension2D ?? Number.POSITIVE_INFINITY)) {
      return 'device-limits';
    }
    if (bytes > SH_COMPUTE_CACHE_VALIDATED_MAX_BYTES) return 'workload-limit';
    if (this.shCacheFailed) return 'initialization-failed';
    return null;
  }

  /** True when this frame's vertex stage will sample the SH cache for color. */
  private shCacheWillSupplyColor(renderer: THREE.WebGPURenderer): boolean {
    return (
      this.shEvaluationWantsCompute(renderer) &&
      this.shComputeCacheIneligibleReason(renderer) === null
    );
  }

  private ensureShCacheModule(): void {
    if (this.ShCacheCtor || this.shCacheLoading) return;
    this.shCacheLoading = true;
    void import('./sh-compute-cache')
      .then(({ ShComputeCache }) => {
        if (!this.disposed) this.ShCacheCtor = ShComputeCache;
      })
      .catch((error: unknown) => {
        this.shCacheFailed = true;
        warn(`SplatMesh: SH compute module failed; keeping vertex SH. ${String(error)}`);
      });
  }

  /** Apple Silicon Macs use generated final color; every other auto cohort stays vertex. */
  private prepareShEvaluation(
    renderer: THREE.WebGPURenderer,
    force = false,
    refreshForSort = false,
    reuseBetweenSorts = false,
  ): void {
    const useCompute = this.shEvaluationWantsCompute(renderer);
    if (!useCompute) {
      this.shEvaluationState.reason =
        this.shEvaluation === 'auto'
          ? this.appleMacAutoSmallWorkload(renderer)
            ? this.materialInputs.sh === null
              ? 'sh-disabled'
              : 'apple-mac-small-workload'
            : 'unvalidated-auto-device'
          : 'explicit-vertex';
      return;
    }
    const sh = this.materialInputs.sh;
    const reason = this.shComputeCacheIneligibleReason(renderer);
    if (reason !== null || sh === null) {
      this.shEvaluationState.reason = reason ?? 'sh-disabled';
      this.clearShCache();
      return;
    }
    if (!this.ShCacheCtor) {
      this.shEvaluationState.reason = 'loading-compute-module';
      this.ensureShCacheModule();
      return;
    }
    if (this.shCache && (this.shCacheSh !== sh || this.shCacheRenderer !== renderer)) {
      this.clearShCache();
    }
    if (!this.shCache) {
      try {
        this.shCache = new this.ShCacheCtor({
          capacity: this.capacity,
          centersTexture: this.centersTexture,
          colorsTexture: this.materialInputs.textures.colorsTexture,
          covarianceBTexture: this.materialInputs.textures.covarianceBTexture,
          dataTextureWidth: SplatMesh.DATA_TEXTURE_WIDTH,
          sh,
          localCameraPosition: this.localCameraPosition,
          localViewProjection: this.shViewProjection,
          frustumMargin: this.frustumMargin,
          // Compute projection has already compacted the current draw
          // survivors before SH preparation runs. Let camera/view cache
          // refreshes use that list and its GPU-written indirect count rather
          // than walking every pool slot; vertex projection keeps the full
          // cache path by omitting these borrowed projector buffers.
          ...(this.computeProjectionActive && this.projectedPipeline
            ? {
                visibleIndices: this.projectedPipeline.buffers.visibleIndices,
                visibleCount: this.projectedPipeline.buffers.visibleCount,
                visibleDispatchArgs: this.projectedPipeline.buffers.dispatchArgs,
              }
            : {}),
        });
        this.shCacheSh = sh;
        this.shCacheRenderer = renderer;
        this.buildMaterial(this.materialInputs.textures, sh);
        (this.material as THREE.Material).needsUpdate = true;
      } catch (error) {
        this.shCacheFailed = true;
        this.shEvaluationState.reason = 'initialization-failed';
        this.clearShCache();
        warn(`SplatMesh: SH cache allocation failed; keeping vertex SH. ${String(error)}`);
        return;
      }
    }
    const phase = this.shCache.prepare(
      renderer,
      this.activeCount,
      this.localCameraPosition.value,
      this.contentRevision,
      this.graphRevision,
      performance.now(),
      force,
      refreshForSort,
      reuseBetweenSorts,
    );
    this.shEvaluationState.reason =
      phase === 'cache-between-sorts'
        ? 'camera-motion-cached'
        : this.computeProjectionActive
          ? isAutomaticProjectionStrategy(this.projectionStrategyValue)
            ? 'auto-projection-cache'
            : 'compute-projection-cache'
          : this.shEvaluation === 'auto'
            ? 'apple-mac-auto'
            : 'explicit-compute';
  }

  /** Builds/runs the opt-in mono projection cache and its dense-list sorter. */
  private prepareProjectedSort(
    projectionCamera: THREE.Camera,
    sortCamera: THREE.Camera,
    renderer: THREE.WebGPURenderer,
    force = false,
  ): boolean {
    const requestedStrategy = this.resolvedProjectionStrategy(renderer);
    if (requestedStrategy !== 'compute') {
      this.projectionStrategyState.effective = 'vertex';
      this.projectionStrategyState.reason = isAutomaticProjectionStrategy(
        this.projectionStrategyValue,
      )
        ? this.automaticProjectionReason
        : 'explicit-vertex';
      this.setComputeProjectionActive(false);
      return false;
    }
    const webgpu = this.webGpuBackend(renderer).isWebGPUBackend === true;
    const reason = !webgpu
      ? 'webgl'
      : renderer.xr?.isPresenting
        ? 'xr'
        : this.unifiedPickVisibility !== null
          ? 'unified-source'
          : !this.ownsPool
            ? 'shared-pool'
            : this.perSourceSort !== null
              ? 'source-placement'
              : this.modifierList.length > 0
                ? 'modifiers'
                : this.sortStrategy !== 'counting'
                  ? 'sort-strategy'
                  : this.foveationMode === 'frontier' ||
                      (this.foveationMode === 'band' &&
                        (this.minSplatScreenRadius > 0 || this.maxSplatScreenRadius > 0))
                    ? 'foveation'
                    : this.projectionPipelineFailed
                      ? 'initialization-failed'
                      : null;
    if (reason) {
      this.projectionStrategyState.effective = 'vertex';
      this.projectionStrategyState.reason = reason;
      this.setComputeProjectionActive(false);
      return false;
    }
    const cacheSuppliesColor = this.shCacheWillSupplyColor(renderer);
    if (cacheSuppliesColor && !this.ShCacheCtor) {
      this.ensureShCacheModule();
      this.projectionStrategyState.effective = 'vertex';
      this.projectionStrategyState.reason = 'loading-sh-cache-module';
      this.setComputeProjectionActive(false);
      return false;
    }
    const wantPackedColor = !cacheSuppliesColor && this.materialInputs.sh !== null;
    if (this.projectedPipeline && this.projectedPipeline.packedColor !== wantPackedColor) {
      this.resetProjectedPipeline();
    }
    if (!this.projectedPipeline) {
      try {
        // clip centers, axes and parameters are the largest added bindings.
        assertStorageBufferFitsDevice(renderer, this.capacity * 16, this.capacity);
        if (!isComputeProjectionStrategy(this.projectionStrategyValue)) {
          throw new Error('SplatMesh: compute projection strategy is not configured.');
        }
        this.projectedPipeline = this.projectionStrategyValue.createStandalone({
          renderer,
          capacity: this.capacity,
          sourceIndex: this.sourceIndexAttribute,
          centersTexture: this.materialInputs.textures.centersTexture,
          colorsTexture: this.materialInputs.textures.colorsTexture,
          covarianceATexture: this.materialInputs.textures.covarianceATexture,
          covarianceBTexture: this.materialInputs.textures.covarianceBTexture,
          dataTextureWidth: SplatMesh.DATA_TEXTURE_WIDTH,
          focal: this.focal,
          viewport: this.viewport,
          maxStdDev: this.maxStdDev,
          minSplatSizePx: this.minSplatSizePx,
          antialias: this.antialias,
          projectedLowPassVariance: this.projectedFilterProfile === 'lcc' ? 0.1 : 0.3,
          compensateProjectedLowPass: this.antialias || this.projectedFilterProfile === 'lcc',
          dofFocusDistance: this.dofFocusDistance,
          dofAperture: this.dofAperture,
          maxAspect: this.maxSplatAspect,
          lodAlpha: this.lodAlpha,
          ...this.resolvedContributionCulls(),
          sortMetric: this.sortMetric,
          localCameraPosition: this.localCameraPosition,
          sh: wantPackedColor ? this.materialInputs.sh : null,
        });
        // Always sort the compacted visible list. The indirect draw count is
        // the visible count, so sorting the full active list instead draws only
        // its first (farthest) entries and drops every near splat, while culled
        // splats in that list read projected slots left over from earlier poses
        // (a 4M SOG lost its foreground and showed frozen streaks, 2026-10-13).
        this.projectedSorter = new ComputeSorter({
          renderer,
          capacity: this.capacity,
          centersTexture: this.centersTexture,
          dataTextureWidth: SplatMesh.DATA_TEXTURE_WIDTH,
          splatIndexAttribute: this.splatIndexAttribute,
          sourceIndexAttribute: this.sourceIndexAttribute,
          visibleIndexAttribute: this.projectedPipeline.buffers.visibleIndices,
          projectedParametersAttribute: this.projectedPipeline.buffers.parameters,
          visibleCountAttribute: this.projectedPipeline.buffers.visibleCount,
          indirectDispatchAttribute: this.projectedPipeline.buffers.dispatchArgs,
          sortMetric: this.sortMetric,
        });
      } catch (error) {
        this.projectedSorter?.dispose();
        this.projectedSorter = null;
        this.projectedPipeline?.dispose();
        this.projectedPipeline = null;
        this.projectionPipelineFailed = true;
        this.projectionStrategyState.effective = 'vertex';
        this.projectionStrategyState.reason = 'initialization-failed';
        warn(
          `SplatMesh: compute projection unavailable; keeping vertex projection. ${String(error)}`,
        );
        this.setComputeProjectionActive(false);
        return false;
      }
    }
    this.setComputeProjectionActive(true);
    this.currentModelView.multiplyMatrices(sortCamera.matrixWorldInverse, this.matrixWorld);
    if (!this.needsProjectedSort(projectionCamera, force)) {
      this.projectionStrategyState.effective = 'compute';
      this.projectionStrategyState.reason = isAutomaticProjectionStrategy(
        this.projectionStrategyValue,
      )
        ? this.automaticProjectionReason
        : 'explicit-compute';
      return false;
    }
    this.refreshSortBounds();
    this.projectedPipeline.prepare(
      this.currentModelView,
      projectionCamera.projectionMatrix,
      this.activeCount,
    );
    this.flushHeldGpuActiveList();
    if (this.activeCount > 0) {
      this.projectedSorter!.sort(
        this.currentModelView,
        this.activeCount,
        this.boundingSphereLocal,
        cameraVisibleSortRange(projectionCamera, this.sortMetric, this.viewport.value),
      );
      // Each GPU sort path marks its own submission (see requestSortIfNeeded):
      // the hold exists to keep a second pass off the order buffer this one
      // now owns. The CPU worker path never marks - it owns no GPU buffer, and
      // a hold there would suppress every other WebGL2 frame's sort.
      this.markSortSubmission(this.activeCount);
    }
    this.recordProjectedSort(projectionCamera);
    this.sortedActiveListVersion = this.activeListVersion;
    this.orderIsForeign = false;
    this.publishHeldGpuDrawCount();
    this.projectionStrategyState.effective = 'compute';
    this.projectionStrategyState.reason = isAutomaticProjectionStrategy(
      this.projectionStrategyValue,
    )
      ? this.automaticProjectionReason
      : 'explicit-compute';
    this.onActiveListReady(this.activeListVersion);
    return true;
  }

  private setComputeProjectionActive(active: boolean): void {
    if (this.computeProjectionActive === active) return;
    this.computeProjectionActive = active;
    if (!active) this.invalidateProjectedSortCache();
    this.picker.markNeedsUpdate();
    (this.geometry as THREE.InstancedBufferGeometry).setIndirect(
      active ? (this.projectedPipeline?.buffers.drawArgs ?? null) : null,
    );
    if (this.materialInputs) {
      this.buildMaterial(this.materialInputs.textures, this.materialInputs.sh);
      (this.material as THREE.Material).needsUpdate = true;
    }
    this.invalidateSort();
  }

  private resetProjectedPipeline(): void {
    this.setComputeProjectionActive(false);
    this.invalidateProjectedSortCache();
    this.projectedSorter?.dispose();
    this.projectedSorter = null;
    this.projectedPipeline?.dispose();
    this.projectedPipeline = null;
    this.projectionPipelineFailed = false;
  }

  /** Returns whether culling, projected attributes, or list order need rebuilding. */
  private needsProjectedSort(projectionCamera: THREE.Camera, force: boolean): boolean {
    return (
      force ||
      !this.lastProjectedModelView.equals(this.currentModelView) ||
      !this.lastProjectedProjection.equals(projectionCamera.projectionMatrix) ||
      this.projectedActiveListVersion !== this.activeListVersion ||
      this.projectedContentRevision !== this.contentRevision ||
      this.projectedActiveCount !== this.activeCount ||
      this.projectedViewportX !== this.viewport.value.x ||
      this.projectedViewportY !== this.viewport.value.y ||
      this.projectedDofFocusDistance !== this.dofFocusDistance.value ||
      this.projectedDofAperture !== this.dofAperture.value
    );
  }

  /** Captures every input consumed by the projected compute passes. */
  private recordProjectedSort(projectionCamera: THREE.Camera): void {
    this.lastProjectedModelView.copy(this.currentModelView);
    this.lastProjectedProjection.copy(projectionCamera.projectionMatrix);
    this.projectedActiveListVersion = this.activeListVersion;
    this.projectedContentRevision = this.contentRevision;
    this.projectedActiveCount = this.activeCount;
    this.projectedViewportX = this.viewport.value.x;
    this.projectedViewportY = this.viewport.value.y;
    this.projectedDofFocusDistance = this.dofFocusDistance.value;
    this.projectedDofAperture = this.dofAperture.value;
  }

  /** Makes the next compute-projection update rebuild all projected buffers. */
  private invalidateProjectedSortCache(): void {
    this.projectedActiveListVersion = -1;
    this.projectedContentRevision = -1;
    this.projectedActiveCount = -1;
    this.projectedViewportX = Number.NaN;
    this.projectedViewportY = Number.NaN;
    this.projectedDofFocusDistance = Number.NaN;
    this.projectedDofAperture = Number.NaN;
  }

  private requestSortIfNeeded(camera: THREE.Camera, renderer: THREE.WebGPURenderer): boolean {
    if (this.deferSortRequestOnce) {
      this.deferSortRequestOnce = false;
      // Only a frame whose draw list the current order still describes can be
      // skipped. A staged group asks for this drain frame before it commits,
      // but other swap groups apply within the same tick - and a sort skipped
      // over their mutation renders the new instance count against the old
      // permutation: removed splats linger and live ones vanish for a frame.
      // A foreign order (a secondary renderView's) never describes the primary
      // draw, so it can't be skipped over either.
      if (this.activeListVersion === this.sortedActiveListVersion && !this.orderIsForeign)
        return false;
    }
    if (this.activeCount === 0) {
      this.flushHeldGpuActiveList();
      this.publishHeldGpuDrawCount();
      return false;
    }
    this.currentModelView.multiplyMatrices(camera.matrixWorldInverse, this.matrixWorld);
    this.writeSortState(camera);

    const isWebGPU = (renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend === true;
    const now = isWebGPU ? performance.now() : 0;
    // A secondary renderView left its own order in the shared buffer, so the
    // primary view must re-sort this frame however little its camera moved.
    if (!this.orderIsForeign) {
      if (isWebGPU) {
        if (
          !this.sortScheduler.shouldSubmit(
            this.currentSortState,
            this.lastSortedState,
            this.activeCount,
            now,
          ) &&
          !this.displacedSortDue(now)
        ) {
          return false;
        }
      } else if (
        // WebGL2 has no cadence, but a content swap under a stationary camera
        // still invalidated the draw order (the swap reset it to unsorted
        // active order) - skipping here would leave the scene blend-order
        // broken until the camera next moved.
        !this.sortScheduler.hasPendingForce() &&
        this.currentSortState.equals(this.lastSortedState)
      ) {
        return false;
      }
    }

    this.refreshSortBounds();

    this.sorter ??= this.createSorter(renderer);
    if (!this.sorter) return false;
    this.flushHeldGpuActiveList();
    const displacementRevision = this.sortDisplacementRevision;
    if (
      this.sorter.sort(
        this.currentModelView,
        this.activeCount,
        this.boundingSphereLocal,
        cameraVisibleSortRange(camera, this.sortMetric, this.viewport.value),
      )
    ) {
      this.lastSortedState.copy(this.currentSortState);
      this.sortedDisplacementRevision = displacementRevision;
      this.orderIsForeign = false; // the buffer now holds the primary order again
      // On WebGL2 `now` is 0 - harmless, cadence timing is WebGPU-only; the
      // call still clears the pending-force flag consumed above.
      this.sortScheduler.markAccepted(now);
      if (this.sorter.kind !== 'worker') this.markSortSubmission(this.activeCount);
      if (this.sorter.kind !== 'worker') {
        this.sortedActiveListVersion = this.activeListVersion;
        this.publishHeldGpuDrawCount();
        this.onActiveListReady(this.activeListVersion);
      }
      return true;
    }
    this.abandonHeldGpuActiveListUpload();
    return false;
  }

  /**
   * Refreshes {@link boundingSphereLocal} - the sphere the sorter quantizes
   * depth over - when {@link boundsDirty}. The base mesh uses its local splat
   * bounds and {@link displacementBounds}; a unified {@link MergedSplatMesh}
   * overrides this to supply a world-space bound spanning all its sources
   * (whose transforms live in the shader). Overrides keep the declared reach
   * through {@link withDisplacementBounds} or {@link includeDisplacementBounds}.
   */
  protected refreshSortBounds(): void {
    if (!this.boundsDirty) return;
    this.withDisplacementBounds(this.localBounds).getBoundingSphere(this.boundingSphereLocal);
    this.boundsDirty = false;
  }

  /** The data texture backing a channel defined with {@link defineChannel}. */
  protected channelTexture(name: string): THREE.DataTexture | undefined {
    return this.channels.get(name)?.texture;
  }

  /** CPU backing storage of a float channel, for internal CPU-side consumers. */
  protected channelBacking(name: string): Float32Array {
    const channel = this.channels.get(name);
    if (!channel || !(channel.backing instanceof Float32Array)) {
      throw new Error(`SplatMesh: float channel "${name}" is missing.`);
    }
    return channel.backing;
  }

  /**
   * Forces the next {@link update} to re-sort even if the camera has not moved
   * - used by a unified pool when a source's transform changes, since the depth
   * order then changes without any camera motion.
   */
  protected invalidateSort(): void {
    this.sortScheduler.invalidate();
    this.boundsDirty = true;
  }

  /**
   * Whether {@link invalidateSortDisplacement} moved splats the current order
   * does not reflect and the cadence admits a sort now. Only a sorter that
   * applies {@link sortDisplacement} can fix the order, so an empty list (or a
   * placement pool, which ignores it) never asks.
   */
  private displacedSortDue(now: number): boolean {
    return (
      this.sortDisplacementList.length > 0 &&
      this.perSourceSort === null &&
      this.sortDisplacementRevision !== this.sortedDisplacementRevision &&
      this.sortScheduler.isCadenceDue(this.activeCount, now)
    );
  }

  /**
   * Builds the sort-key center for {@link sortDisplacement}: the pool center
   * plus the offset the listed modifiers fold to, in mesh-local space. `null`
   * when there is nothing to apply, which keeps the sorter's original graph.
   */
  private sortCenterAdapter(): SplatSortCenterAdapter | null {
    const modifiers = this.sortDisplacementList;
    if (modifiers.length === 0 || this.perSourceSort !== null) return null;
    const { colorsTexture, covarianceATexture, covarianceBTexture } = this.materialInputs.textures;
    const localCameraPosition = this.localCameraPosition;
    const unavailable = (field: string) => (): never => {
      throw new Error(
        `SplatMesh.sortDisplacement: a sort displacement modifier read "${field}", ` +
          'which the sort pass has no camera for. Use localCenter or cameraLocal.',
      );
    };
    return ({ center, poolIndex, texel }) => {
      const localCenter = center.toVar();
      const stack = foldSplatModifierStack(modifiers, localCameraPosition, {
        index: poolIndex.toVar(),
        localCenter,
        color: textureLoad(colorsTexture, texel),
        // Same least-variance axis as the gather pass, from the pool covariance.
        makeNormal: () => {
          const covA = textureLoad(covarianceATexture, texel);
          const covB = textureLoad(covarianceBTexture, texel);
          const inverse = mat3(
            vec3(covA.x.add(1e-8), covA.y, covA.z),
            vec3(covA.y, covA.w.add(1e-8), covB.x),
            vec3(covA.z, covB.x, covB.y.add(1e-8)),
          ).inverse();
          const toCamera = localCameraPosition.sub(localCenter);
          const axis = inverse.mul(inverse.mul(toCamera)).normalize();
          return axis.mul(axis.dot(toCamera).sign());
        },
        makeChannel: (name) => {
          const texture = this.channelTexture(name);
          if (!texture) {
            throw new Error(
              `SplatMesh.sortDisplacement: a modifier reads channel "${name}", which is not defined.`,
            );
          }
          return textureLoad(texture, texel).r;
        },
        makeWorldCenter: unavailable('worldCenter'),
        makeViewCenter: unavailable('viewCenter'),
        makeLocalToView: unavailable('localToView'),
        makeCameraWorld: unavailable('cameraWorld'),
      });
      return stack.offset === null ? localCenter : localCenter.add(stack.offset);
    };
  }

  /**
   * Writes the camera/mesh state that can change the selected ordering key.
   * Radial distance is invariant under camera rotation, so its state contains
   * the mesh's world linear transform and camera-relative translation only.
   */
  private writeSortState(camera: THREE.Camera): void {
    if (this.sortMetric === 'depth') {
      this.currentSortState.copy(this.currentModelView);
      return;
    }
    radialSortState(this.matrixWorld, camera.matrixWorld, this.currentSortState);
  }

  private createSorter(renderer: THREE.WebGPURenderer): SplatSorter | null {
    const isWebGPU = (renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend === true;
    if (!isWebGPU || this.sortStrategy === 'worker') {
      return new WorkerSorter(
        {
          capacity: this.capacity,
          rowWidth: SplatMesh.DATA_TEXTURE_WIDTH,
          centers: this.backing.centers,
          perSource: this.perSourceSort
            ? {
                sourceIds: this.perSourceSort.sourceIds,
                matrices: this.perSourceSort.matrices,
              }
            : undefined,
          splatIndexAttribute: this.splatIndexAttribute,
          takeDirtyRows: () => [],
          getActiveSpans: () => this.currentWorkerSpans(),
          captureSnapshot: () => this.captureWorkerPublication(),
          hasPendingPublication: () => this.workerPublicationPending !== null,
          onOrderApplied: () => {
            this.drawListSorted = true;
          },
          onOrderReady: (requestId, order) => this.queueWorkerPublication(requestId, order),
          onSortFailure: (requestId) => this.restoreWorkerPublication(requestId),
        },
        this.sortMetric,
      );
    }
    const sortCenter = this.sortCenterAdapter();
    const options = {
      renderer,
      capacity: this.poolRows * SplatMesh.DATA_TEXTURE_WIDTH,
      centersTexture: this.centersTexture,
      dataTextureWidth: SplatMesh.DATA_TEXTURE_WIDTH,
      splatIndexAttribute: this.splatIndexAttribute,
      sourceIndexAttribute: this.sourceIndexAttribute,
      ...(this.perSourceSort ? { perSource: this.perSourceSort } : {}),
      ...(sortCenter ? { sortCenter } : {}),
    };
    if (typeof this.sortStrategy !== 'string') {
      return this.sortStrategy.create({ ...options, sortMetric: this.sortMetric });
    }
    return new ComputeSorter({ ...options, sortMetric: this.sortMetric });
  }
}

/**
 * @internal The source's {@link SplatMesh.invalidateSortDisplacement} revision,
 * so a unified owner can re-sort gathered (already displaced) centers when a
 * source's displacement moves under a stationary camera.
 */
export function getSplatSortDisplacementRevision(mesh: SplatMesh): number {
  return (mesh as unknown as { sortDisplacementRevision: number }).sortDisplacementRevision;
}

/** @internal Returns the exact source active-list token for unified rendering. */
export function getSplatPublicationToken(mesh: SplatMesh): number {
  return (mesh as unknown as { activeListVersion: number }).activeListVersion;
}

const _appendBox = new THREE.Box3();
const EMPTY_INDICES = new Uint32Array(0);

/** @internal What {@link SplatMesh.adoptPooledPublication} hands its owner. */
export interface PooledPublication {
  capture(): WorkerSortSnapshot | null;
  queue(requestId: number): boolean;
  restore(requestId: number): void;
  discard(): void;
  publish(renderer: THREE.WebGPURenderer): boolean;
  release(): void;
}
const _uploadPosition = new THREE.Vector2();
const _uploadSrcRegion = new THREE.Box2();
const _queryLocal = new THREE.Vector3();
const _queryWorld = new THREE.Vector3();
const _queryScale = new THREE.Vector3();
const _viewSize = new THREE.Vector2();
const _camLocal = new THREE.Vector3();
const _adaptView = new THREE.Matrix4();
const _adaptMvp = new THREE.Matrix4();

/** How often the adaptive frontier limit re-estimates the drawn count (ms). */
const FOVEATION_ADAPT_MS = 180;
/** Sample every Nth pool slot when estimating the drawn count (a prime avoids
 * aliasing with the texture width). ~1/31 of the pool, throttled - a few ms. */
const FOVEATION_ADAPT_STRIDE = 31;
/** Coarsest the adaptive limit may grow to (px), so a pathological view can't
 * drive the whole scene to a single blob. */
const FOVEATION_LIMIT_MAX_PX = 64;

/**
 * Validates the public Gaussian cutoff override. `undefined` means "no
 * override", so the caller applies the device-aware default.
 */
function validateMaxStdDev(value: number | undefined): number | undefined {
  if (value !== undefined && (!Number.isFinite(value) || value <= 0)) {
    throw new RangeError('SplatMesh maxStdDev must be a finite number greater than 0.');
  }
  return value;
}

/** A pixel floor of `0` disables it; negatives and non-finite values are errors. */
function validateMinSplatSizePx(value: number | undefined): number | undefined {
  if (value !== undefined && (!Number.isFinite(value) || value < 0)) {
    throw new RangeError('SplatMesh minSplatSizePx must be a finite number >= 0.');
  }
  return value;
}

function validateContributionCull(value: number | undefined, name: string): number | undefined {
  if (value !== undefined && (!Number.isFinite(value) || value < 0)) {
    throw new RangeError(`SplatMesh ${name} must be a finite number >= 0.`);
  }
  return value;
}

/** Validates a screen-radius cull override; `0`/unset both mean "off". */
function validateMaxSplatScreenRadius(value: number | undefined): number {
  if (value === undefined) return 0;
  if (!Number.isFinite(value) || value < 0) {
    throw new RangeError('SplatMesh screen-radius cull must be a finite number ≥ 0.');
  }
  return value;
}

/** Default frontier-cut target size (px). Matches Spark's `lodRenderScale`
 * default of 1 - nodes refine until ~1 px on screen, so the draw budget (not a
 * coarser fixed cut) is what bounds detail. At the old value of 4 the cut
 * stopped ~2 LOD levels early everywhere the tree doesn't bottom out at
 * leaves, which made large-scale scenes visibly coarser than Spark. */
export const DEFAULT_FOVEATION_TARGET_PX = 1;

function validateFoveationTargetPx(value: number | undefined): number {
  if (value === undefined) return DEFAULT_FOVEATION_TARGET_PX;
  if (!Number.isFinite(value) || value <= 0) {
    throw new RangeError('SplatMesh foveationTargetPx must be a finite number > 0.');
  }
  return value;
}

/** Default target for the frontier cut's drawn-splat count (Spark's `maxSplats`).
 * Coarsens the cut once the estimate exceeds it, keeping frame cost bounded. */
export const DEFAULT_FOVEATION_DRAW_BUDGET = 900_000;

function validateFoveationDrawBudget(value: number | undefined): number {
  if (value === undefined) return DEFAULT_FOVEATION_DRAW_BUDGET;
  if (!Number.isFinite(value) || value <= 0) {
    throw new RangeError('SplatMesh foveationDrawBudget must be a finite number > 0.');
  }
  return value;
}
