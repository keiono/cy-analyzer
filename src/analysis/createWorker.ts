/**
 * Start the analysis worker from inside a federated app.
 *
 * `new Worker(url)` only accepts a script from the page's own origin. The page
 * is Cytoscape Web, and this app is served from somewhere else, so the usual
 * `new Worker(new URL('./x.worker.ts', import.meta.url))` throws a
 * SecurityError. A blob URL belongs to the page's origin and is accepted.
 */
export const createAnalysisWorker = async (): Promise<Worker> => {
  if (import.meta.env.DEV) {
    // Vite does not inline workers in dev, so the blob holds one line that
    // imports the real module. Imports may cross origins when the server
    // allows it with CORS, which the dev server does.
    const { default: path } = await import('./analysis.worker?worker&url')
    const url = new URL(path, import.meta.url).href
    const blob = new Blob([`import ${JSON.stringify(url)}`], {
      type: 'text/javascript',
    })
    const blobUrl = URL.createObjectURL(blob)
    const worker = new Worker(blobUrl, { type: 'module' })
    // The worker reads the URL asynchronously: revoke it only once it has
    // answered or failed, not here.
    const revoke = (): void => URL.revokeObjectURL(blobUrl)
    worker.addEventListener('message', revoke, { once: true })
    worker.addEventListener('error', revoke, { once: true })
    return worker
  }
  // In a build, `inline` bundles the whole worker into a string and starts it
  // from a blob.
  const { default: AnalysisWorker } = await import(
    './analysis.worker?worker&inline'
  )
  return new AnalysisWorker()
}
