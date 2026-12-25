import { lazy } from 'react'

import type { CyAppWithLifecycle } from 'cyweb/ApiTypes'
import { description, displayName, id, version } from 'virtual:cyweb-app-meta'

import { disposeAnalysisClient } from './analysis/client'

export const CyAnalyzerApp: CyAppWithLifecycle = {
  id,
  name: displayName,
  description,
  version,
  apiVersion: '1.0',

  resources: [
    {
      slot: 'right-panel',
      id: 'PageRankPanel',
      title: 'CyAnalyzer',
      component: lazy(() => import('./components/PageRankPanel')),
    },
    {
      slot: 'right-panel',
      id: 'BetweennessPanel',
      title: 'CyAnalyzer Betweenness',
      component: lazy(() => import('./components/BetweennessPanel')),
    },
    {
      slot: 'right-panel',
      id: 'LeidenPanel',
      title: 'CyAnalyzer Leiden',
      component: lazy(() => import('./components/LeidenPanel')),
    },
    {
      slot: 'right-panel',
      id: 'LayoutPanel',
      title: 'CyAnalyzer Layout',
      component: lazy(() => import('./components/LayoutPanel')),
    },
  ],

  unmount(): void {
    // The host knows nothing about the worker, so it has to be stopped here.
    disposeAnalysisClient()
  },
}
