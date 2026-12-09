# Karma CPU (husk) deadlocks when the USD/TBB work-thread limit is 1

A bug report ready to send to SideFX support. Nothing has been submitted; Sam decides.

How we hit it: our own environment. Our test setup sets `PXR_WORK_THREAD_LIMIT=1` for the Python
process's USD, and husk, started from it, inherited the limit. We've fixed that on our side
(husk no longer inherits it). What's worth reporting is that Karma deadlocks under the limit
instead of rendering slowly.

## Summary
With `PXR_WORK_THREAD_LIMIT=1` in its environment, husk never finishes a frame. All of Karma's render threads spin at full CPU in TBB,
each waiting inside `UT_TaskExclusive<BRAY_VexMaterial::ShaderItem::ResolveTask>::execute`,
which is reached from `BRAY_VexMaterial::surfaceCode` (the lazy compile of a material's surface
shader on its first hit). It looks like the nested resolve task waits for a worker that the
limit doesn't leave. The render makes no progress. husk's main thread keeps polling render
stats, and the process runs until it is killed: we saw 1.3 to 7.8 hours.

## Versions
- Houdini 20.5.684 (husk 20.5.684), Karma CPU (`BRAY_HdKarma`), Houdini Indie
- macOS 26.3.1 (25D2128), Apple M1 Pro, 10 cores, 16 GB

## What we saw (Dec 7, 2026)
Five husk processes were stuck at the same time, each 85–130 % CPU, started by different scripts:
- three 500×500 and 1200×800 stills of a neighbourhood scene (UsdPreviewSurface and MaterialX
  materials, textures, instanced trees);
- a 640×360 close-up of one house;
- a 480×480 test scene: a flat ground patch with three textured MaterialX materials, an 18 % grey
  card, one distant light and one dome light.

Plain stills of the same scenes normally finish in seconds to a few minutes. Command lines were
plain, for example:

    husk -c /World/Cam --res 480 480 -o out.exr scene.usda
    husk --camera /MediaCamera --res 500 500 --frame 0 --threads 0 -o out.png view.usda

## Stacks (macOS `sample`, 3 s)
Every `BRAY_ThreadPool` render thread looks like this. The full stack is in
`karma-livelock-worker-stack.txt`. This one is from a shadow ray; in other processes the same
`surfaceCode → ResolveTask` frames are reached from primary shading
(`BRAY_Scene::shadeSamples → doTrace`), where the frames nest: one `ResolveTask::execute`
inside `resolveSurfaceCode` inside another `ResolveTask::execute`.

    BRAY_Renderer::renderBuckets()
    BRAY_Scene::shadeSamples(...)
    BRAY_Shade::pathTrace(...)
    directLight(...)
    BRAY_Light::shadow(...)
    BRAY_Scene::doTrace<unsigned int>(...)
    BRAY_Shade::shadeOpacity(...)
    BRAY_Shade::doShadeOpacity(...)
    (anonymous namespace)::surfaceShader<false>(...)
    BRAY_VexMaterial::surfaceCode(int, BRAY_VexMaterial::Purpose) const
    UT_TaskExclusive<BRAY_VexMaterial::ShaderItem::ResolveTask>::execute(...)
    TBBPROXY_TaskArenaExecute
    tbb::interface7::internal::task_arena_base::internal_execute(...)
    tbb::internal::custom_scheduler<...>::local_wait_for_all(...)
    tbb::internal::custom_scheduler<...>::receive_or_steal_task(...)
    cthread_yield → swtch_pri                    ← every sample, on every render thread

The main thread is in husk's normal wait loop:

    theMain → hdRender::render(cmdOptions&, UT_StopWatch const&) → UTnap → nanosleep
            (and RenderStats::showStats → HUSD_HuskEngine::huskErrorStatus → jsonStats)

## Reproduction
Every time. The 480×480 scene, rendered with the same command, killed at 150 s:

| `PXR_WORK_THREAD_LIMIT` | run 1 | run 2 |
|---|---|---|
| unset | 17 s | 16 s |
| `1` | hung | hung |

Unset, it also rendered 20 times out of 20 (27–32 s each, `--threads 0`). A 64×64 grey card with
one distant light hangs the same way.

    PXR_WORK_THREAD_LIMIT=1 husk -c /World/Cam --res 480 480 -o out.exr scene.usda

The 480×480 scene (`scene.usda` plus its `assets/` folder, 39 MB) can be attached.

Expected: one USD worker thread renders slowly, or husk ignores the limit for its own threads
(`--threads`), or it warns. It shouldn't livelock.

## What we do meanwhile
husk no longer inherits the variable from our test process, which set it for its own USD. Every
husk call also runs under a supervisor with a hard timeout, in its own process group that is
killed on timeout or when the caller dies (`python/neighborhood/husk.py`).
