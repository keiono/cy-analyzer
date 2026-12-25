import { useState } from 'react'

import type { WorkspaceNetworkInfo } from 'cyweb/ApiTypes'
import { useCyWebEvent } from 'cyweb/EventBus'
import { useWorkspaceApi } from 'cyweb/WorkspaceApi'

/** The summary of the network the user is looking at, if there is one. */
export const useCurrentNetwork = (): WorkspaceNetworkInfo | undefined => {
  const workspaceApi = useWorkspaceApi()

  // The summary is read from the host while rendering, so the panel has to
  // render again when the current network changes.
  const [, setRevision] = useState(0)
  const refresh = (): void => setRevision((revision) => revision + 1)
  useCyWebEvent('network:switched', refresh)
  useCyWebEvent('network:loaded', refresh)
  useCyWebEvent('network:changed', refresh)
  useCyWebEvent('network:deleted', refresh)

  const current = workspaceApi.getCurrentNetworkId()
  if (!current.success) return undefined
  const summary = workspaceApi.getNetworkSummary(current.data.networkId)
  return summary.success ? summary.data : undefined
}
