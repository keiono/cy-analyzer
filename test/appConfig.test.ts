// Smoke test: this app still exports a CyApp the host can load.
//
// It reaches the config through src/index.ts — the exact module the host loads
// as `./AppConfig` — so a broken re-export fails here rather than in a browser.
//
// There is no host here. If src/index.ts, or a file it imports, imports a
// cyweb/* hook, every test fails with "Cannot find package 'cyweb/...'". Load
// the component that uses the hook with lazy(() => import(...)): the host takes
// a lazy component for a panel and in a dialog.

import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

import { buildInstallManifest, readAppMeta } from '@cytoscape-web/app-runtime/vite'
import type { ResourceSlot } from 'cyweb/ApiTypes'

// Every slot in the api-types version this project pins. The host drops a
// resource with any other slot, and only its log says so. When you move to
// api-types with more slots, add them here.
const SLOTS: ResourceSlot[] = [
  'right-panel',
  'apps-menu',
  'layout-algorithm',
  'search-bar',
  'modal-launcher',
]

// fileURLToPath, not `.pathname`: that keeps escapes such as %20, and on
// Windows a slash before the drive letter.
const root = fileURLToPath(new URL('..', import.meta.url))

describe('app config', () => {
  it('matches the identity declared in package.json', async () => {
    const meta = readAppMeta(root)
    const { default: app } = await import('../src/index')

    expect(app.id).toBe(meta.id)
    expect(app.name).toBe(meta.displayName)
    expect(app.version).toBe(meta.version)
  })

  it('declares only resources the host can render', async () => {
    // No count: adding a panel or a menu item must not fail this test.
    const { default: app } = await import('../src/index')
    const resources = app.resources ?? []

    for (const { slot } of resources) expect(SLOTS).toContain(slot)
    // Ids are unique per slot. The host keeps one resource per slot and id,
    // so a second one with the same pair silently replaces the first.
    const keys = resources.map((r) => `${r.slot}/${r.id}`)
    const repeated = keys.filter((key, i) => keys.indexOf(key) !== i)
    expect(repeated).toEqual([])
  })

  it('gives the same identity to the dev install manifest', async () => {
    // The manifest the dev server serves at /cyweb-app.json is what the host
    // reads when you open the printed install link.
    const meta = readAppMeta(root)
    const { default: app } = await import('../src/index')
    const entry = buildInstallManifest(meta, `http://localhost:${meta.port}`)[0]

    expect(entry.id).toBe(app.id)
    expect(entry.url).toBe(`http://localhost:${meta.port}/remoteEntry.js`)
  })
})
