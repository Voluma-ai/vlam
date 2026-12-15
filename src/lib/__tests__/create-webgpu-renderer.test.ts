import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import {
  createWebGPURenderer,
  isWebGpuBackend,
  resetMsaaWarningForTests,
  type WebGPURendererGpu,
  type WebGPURendererGpuAdapter,
  type WebGPURendererGpuDevice,
} from '../core/create-webgpu-renderer';
import { setVlamLogHandler } from '../core/logging';
import { recommendedWebGpuRequiredLimits } from '../core/webgpu-limits';

/*
 * The one place in the suite that mocks `three/webgpu`.
 *
 * Everything this helper does is *the parameters object it builds*, and a value
 * cast of a fake renderer (the pattern elsewhere, e.g. dispose-lifecycle.test.ts)
 * cannot observe a constructor argument. So `WebGPURenderer` is replaced with a
 * class that records its params, and nothing else in the module is touched.
 */
vi.mock('three/webgpu', () => {
  class WebGPURenderer {
    static lastParams: Record<string, unknown> | undefined;
    constructor(params?: Record<string, unknown>) {
      WebGPURenderer.lastParams = params;
    }
  }
  return { WebGPURenderer };
});

const { WebGPURenderer } = (await import('three/webgpu')) as unknown as {
  WebGPURenderer: { lastParams?: Record<string, unknown> };
};

function lastParams(): Record<string, unknown> {
  const params = WebGPURenderer.lastParams;
  if (!params) throw new Error('WebGPURenderer was never constructed.');
  return params;
}

const LIMITS = {
  maxStorageBufferBindingSize: 2_147_483_648,
  maxBufferSize: 2_147_483_648,
  maxTextureDimension2D: 16_384,
};

const DEVICE = { features: new Set(['core-features-and-limits']) };

function fakeGpu(
  overrides: {
    features?: readonly string[];
    requestAdapter?: WebGPURendererGpu['requestAdapter'];
    requestDevice?: WebGPURendererGpuAdapter['requestDevice'];
  } = {},
): { gpu: WebGPURendererGpu; adapterOptions: () => unknown; deviceDescriptor: () => unknown } {
  let adapterOptions: unknown;
  let deviceDescriptor: unknown;
  const adapter: WebGPURendererGpuAdapter = {
    features: new Set(overrides.features ?? ['core-features-and-limits', 'timestamp-query']),
    limits: LIMITS,
    requestDevice:
      overrides.requestDevice ??
      ((descriptor) => {
        deviceDescriptor = descriptor;
        return Promise.resolve(DEVICE);
      }),
  };
  const gpu: WebGPURendererGpu = {
    requestAdapter:
      overrides.requestAdapter ??
      ((options) => {
        adapterOptions = options;
        return Promise.resolve(adapter);
      }),
  };
  return { gpu, adapterOptions: () => adapterOptions, deviceDescriptor: () => deviceDescriptor };
}

let warnings: Array<[string, unknown[]]>;

beforeEach(() => {
  WebGPURenderer.lastParams = undefined;
  warnings = [];
  resetMsaaWarningForTests();
  setVlamLogHandler((_level, message, ...details) => warnings.push([message, details]));
  // Non-Windows by default, so powerPreference is expected to flow through.
  vi.stubGlobal('navigator', { platform: 'MacIntel', userAgent: 'Mac OS X' });
});

afterEach(() => {
  setVlamLogHandler();
  vi.unstubAllGlobals();
});

describe('createWebGPURenderer', () => {
  it('requests every adapter feature and the recommended limits, then passes the device', async () => {
    const { gpu, adapterOptions, deviceDescriptor } = fakeGpu();

    await createWebGPURenderer({ gpu });

    expect(adapterOptions()).toEqual({ powerPreference: 'high-performance' });
    const descriptor = deviceDescriptor() as {
      requiredFeatures: string[];
      requiredLimits: Record<string, number>;
    };
    expect(descriptor.requiredFeatures).toEqual(['core-features-and-limits', 'timestamp-query']);
    expect(descriptor.requiredLimits).toEqual(recommendedWebGpuRequiredLimits({ limits: LIMITS }));

    const params = lastParams();
    expect(params.device).toBe(DEVICE);
    // The device already carries the limits; sending both is redundant.
    expect(params).not.toHaveProperty('requiredLimits');
    expect(params.antialias).toBe(false);
    expect(warnings).toEqual([]);
  });

  it('retains the GPUAdapter on the renderer and the owned device', async () => {
    const { gpu } = fakeGpu();
    const adapter = await gpu.requestAdapter();
    const renderer = await createWebGPURenderer({ gpu });
    expect((renderer as { __vlamGpuAdapter?: WebGPURendererGpuAdapter }).__vlamGpuAdapter).toBe(
      adapter,
    );
    expect(
      (lastParams().device as { __vlamGpuAdapter?: WebGPURendererGpuAdapter }).__vlamGpuAdapter,
    ).toBe(adapter);
  });

  it('swallows Dawn Instance-dropped popErrorScope rejections on the owned device', async () => {
    const dropped = new Error('Instance dropped in popErrorScope');
    const validation = new Error('shader compilation failed');
    let calls = 0;
    const { gpu } = fakeGpu({
      requestDevice: () =>
        Promise.resolve({
          features: new Set(['core-features-and-limits']),
          popErrorScope: () => {
            calls += 1;
            return Promise.reject(calls === 1 ? dropped : validation);
          },
        } as WebGPURendererGpuDevice & { popErrorScope: () => Promise<unknown> }),
    });

    await createWebGPURenderer({ gpu });
    const device = lastParams().device as { popErrorScope: () => Promise<unknown> };
    await expect(device.popErrorScope()).resolves.toBeNull();
    await expect(device.popErrorScope()).rejects.toBe(validation);
  });

  it('warns and falls back to WebGL2 when no adapter is available', async () => {
    const { gpu } = fakeGpu({ requestAdapter: () => Promise.resolve(null) });

    await createWebGPURenderer({ gpu });

    expect(lastParams()).not.toHaveProperty('device');
    expect(lastParams()).not.toHaveProperty('requiredLimits');
    expect(warnings).toHaveLength(1);
    expect(warnings[0]?.[0]).toContain('No WebGPU adapter');
  });

  it('warns and falls back when requestAdapter throws', async () => {
    const boom = new Error('adapter exploded');
    const { gpu } = fakeGpu({ requestAdapter: () => Promise.reject(boom) });

    await createWebGPURenderer({ gpu });

    expect(warnings).toHaveLength(1);
    expect(warnings[0]?.[1]).toContain(boom);
  });

  it('keeps the original device error and still requests raised limits', async () => {
    const boom = new Error('D3D12 command queue create failed');
    const { gpu } = fakeGpu({ requestDevice: () => Promise.reject(boom) });

    await createWebGPURenderer({ gpu });

    // The error *instance*, not a message - this is the value three's
    // `getFallback` hook swallows.
    expect(warnings).toHaveLength(1);
    expect(warnings[0]?.[1]).toContain(boom);

    const params = lastParams();
    expect(params).not.toHaveProperty('device');
    expect(params.requiredLimits).toEqual(recommendedWebGpuRequiredLimits({ limits: LIMITS }));
  });

  it('is silent when there is no WebGPU at all', async () => {
    await createWebGPURenderer({ gpu: null });

    // A browser without WebGPU is not a fixable misconfiguration.
    expect(warnings).toEqual([]);
    expect(lastParams()).not.toHaveProperty('device');
  });

  it('throws instead of degrading when requireWebGpu is set', async () => {
    await expect(createWebGPURenderer({ gpu: null, requireWebGpu: true })).rejects.toThrow(
      /WebGPU is unavailable/,
    );

    const noAdapter = fakeGpu({ requestAdapter: () => Promise.resolve(null) });
    await expect(createWebGPURenderer({ gpu: noAdapter.gpu, requireWebGpu: true })).rejects.toThrow(
      /no WebGPU adapter/,
    );

    const adapterBoom = new Error('adapter exploded');
    const badAdapter = fakeGpu({ requestAdapter: () => Promise.reject(adapterBoom) });
    await expect(createWebGPURenderer({ gpu: badAdapter.gpu, requireWebGpu: true })).rejects.toBe(
      adapterBoom,
    );

    const deviceBoom = new Error('device exploded');
    const badDevice = fakeGpu({ requestDevice: () => Promise.reject(deviceBoom) });
    // Rethrown unwrapped, so hosts can inspect the original.
    await expect(createWebGPURenderer({ gpu: badDevice.gpu, requireWebGpu: true })).rejects.toBe(
      deviceBoom,
    );
  });

  it('rejects requireWebGpu together with forceWebGL', async () => {
    await expect(createWebGPURenderer({ forceWebGL: true, requireWebGpu: true })).rejects.toThrow(
      TypeError,
    );
  });

  it('skips the WebGPU probe entirely under forceWebGL', async () => {
    const requestAdapter = vi.fn(() => Promise.resolve(null));
    const { gpu } = fakeGpu({ requestAdapter });

    await createWebGPURenderer({ gpu, forceWebGL: true });

    expect(requestAdapter).not.toHaveBeenCalled();
    expect(lastParams().forceWebGL).toBe(true);
    expect(warnings).toEqual([]);
  });

  it('warns once when MSAA is requested via antialias or samples', async () => {
    const { gpu } = fakeGpu();

    await createWebGPURenderer({ gpu, antialias: true });
    await createWebGPURenderer({ gpu, samples: 4 });

    expect(warnings).toHaveLength(1);
    expect(warnings[0]?.[0]).toContain('renderer MSAA is on');
    expect(lastParams().samples).toBe(4);
  });

  it('does not warn for samples of 0 or 1', async () => {
    const { gpu } = fakeGpu();

    await createWebGPURenderer({ gpu, samples: 1 });

    expect(warnings).toEqual([]);
  });

  it('passes renderer options through and lets them override the defaults', async () => {
    const { gpu } = fakeGpu();

    await createWebGPURenderer({
      gpu,
      antialias: false,
      trackTimestamp: true,
      alpha: false,
      // @ts-expect-error the helper owns the device.
      device: {},
    });

    const params = lastParams();
    expect(params.antialias).toBe(false);
    expect(params.trackTimestamp).toBe(true);
    expect(params.alpha).toBe(false);
    // The helper's own device wins over the (ill-typed) caller value.
    expect(params.device).toBe(DEVICE);

    // Excess-property checking reports only the first unknown key, so
    // `requiredLimits` needs its own call to be rejected.
    // @ts-expect-error the helper owns requiredLimits.
    await createWebGPURenderer({ gpu, requiredLimits: { maxBufferSize: 1 } });
  });

  it('omits powerPreference on Windows and sends it elsewhere', async () => {
    vi.stubGlobal('navigator', { platform: 'Win32', userAgent: 'Windows NT 10.0' });
    const windows = fakeGpu();
    await createWebGPURenderer({ gpu: windows.gpu });
    expect(windows.adapterOptions()).toEqual({});
    expect(lastParams()).not.toHaveProperty('powerPreference');

    vi.stubGlobal('navigator', { platform: 'MacIntel', userAgent: 'Mac OS X' });
    const mac = fakeGpu();
    await createWebGPURenderer({ gpu: mac.gpu });
    expect(mac.adapterOptions()).toEqual({ powerPreference: 'high-performance' });
    expect(lastParams().powerPreference).toBe('high-performance');
  });

  it('honours an explicit powerPreference, and null to never send one', async () => {
    const lowPower = fakeGpu();
    await createWebGPURenderer({ gpu: lowPower.gpu, powerPreference: 'low-power' });
    expect(lowPower.adapterOptions()).toEqual({ powerPreference: 'low-power' });
    expect(lastParams().powerPreference).toBe('low-power');

    const none = fakeGpu();
    await createWebGPURenderer({ gpu: none.gpu, powerPreference: null });
    expect(none.adapterOptions()).toEqual({});
    expect(lastParams()).not.toHaveProperty('powerPreference');
  });
});

describe('createWebGPURenderer - rejectFallbackAdapter', () => {
  const fallbackGpu = (flag: 'info' | 'legacy') => {
    const requestDevice = vi.fn(() => Promise.resolve(DEVICE));
    const adapter: WebGPURendererGpuAdapter = {
      features: new Set(['core-features-and-limits']),
      limits: LIMITS,
      requestDevice,
      ...(flag === 'info' ? { info: { isFallbackAdapter: true } } : { isFallbackAdapter: true }),
    };
    return {
      gpu: { requestAdapter: () => Promise.resolve(adapter) } as WebGPURendererGpu,
      requestDevice,
    };
  };

  it.each(['info', 'legacy'] as const)(
    'uses WebGL2 for a software adapter (%s flag)',
    async (flag) => {
      const { gpu, requestDevice } = fallbackGpu(flag);
      await createWebGPURenderer({ gpu, rejectFallbackAdapter: true });
      expect(requestDevice).not.toHaveBeenCalled();
      expect(lastParams()).toMatchObject({ forceWebGL: true });
      expect(lastParams()).not.toHaveProperty('device');
      expect(lastParams()).not.toHaveProperty('requiredLimits');
    },
  );

  it('keeps a software adapter when the option is off', async () => {
    const { gpu, requestDevice } = fallbackGpu('info');
    await createWebGPURenderer({ gpu });
    expect(requestDevice).toHaveBeenCalledOnce();
    expect(lastParams()).not.toHaveProperty('forceWebGL');
    expect(lastParams()).toMatchObject({ device: DEVICE });
  });

  it('keeps a hardware adapter when the option is on', async () => {
    const { gpu } = fakeGpu();
    await createWebGPURenderer({ gpu, rejectFallbackAdapter: true });
    expect(lastParams()).not.toHaveProperty('forceWebGL');
    expect(lastParams()).toMatchObject({ device: DEVICE });
  });

  it('throws for a software adapter when WebGPU is required', async () => {
    const { gpu } = fallbackGpu('info');
    await expect(
      createWebGPURenderer({ gpu, rejectFallbackAdapter: true, requireWebGpu: true }),
    ).rejects.toThrow(/fallback \(software\) WebGPU adapter/);
  });
});

describe('isWebGpuBackend', () => {
  it('reads the backend flag and is false before init', () => {
    expect(isWebGpuBackend({ backend: { isWebGPUBackend: true } } as never)).toBe(true);
    expect(isWebGpuBackend({ backend: { isWebGLBackend: true } } as never)).toBe(false);
    expect(isWebGpuBackend({ backend: undefined } as never)).toBe(false);
  });
});
