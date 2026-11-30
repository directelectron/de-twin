/**
 * twin_panel.d.ts: the digital twin control panel as a TypeScript host sees it.
 * twin_panel.js is a plain, untyped ES module; these types describe its exports.
 * Ground Crew / Autopilot import it from the installed package (python -m de_twin.widget
 * prints the folder) the way they import de_microscope's viewers.
 */

/** One answer from the control face (de_twin/faces/control.py `handle_message`). */
export interface TwinReply {
  id?: number
  status: number
  ok: boolean
  /** JSON routes */
  data?: any
  /** image / file routes */
  data_url?: string
  headers?: Record<string, string>
}

/** One request to the control face. */
export interface TwinRequest {
  id: number
  method: 'GET' | 'POST' | 'PATCH' | 'DELETE'
  path: string
  body: Record<string, unknown> | null
}

export interface TwinTransport {
  kind: 'http' | 'rpc'
  request(method: string, path: string, body?: unknown): Promise<TwinReply>
  /** A URL the browser can load directly, or null for message transports. */
  url(path: string): string | null
}

export interface RpcTransport extends TwinTransport {
  /** Feed each reply from the Python side (`handle_message`) back in. */
  receive(reply: TwinReply): void
}

/** HTTP to a control face (`de-twin serve --control`); '' = same origin. */
export function httpTransport(base?: string): TwinTransport

/** A message channel: `send` posts a TwinRequest to Python, which answers with
 *  `de_twin.faces.control.handle_message(controller, request)`. */
export function rpcTransport(send: (msg: TwinRequest) => void): RpcTransport

export type TwinTab = 'sample' | 'data' | 'scope'

export interface TwinPanelOptions {
  transport?: TwinTransport
  theme?: 'dark' | 'light'
  /** Where de_microscope's stage_viewer.js / microscope.js are served; null = plain fields. */
  vendorBase?: string | null
  /** Which tabs, in order (first is shown). */
  tabs?: TwinTab[]
  pollMs?: number
}

export interface TwinPanelApi {
  on(event: 'state', fn: (state: any) => void): TwinPanelApi
  on(event: 'error', fn: (err: Error) => void): TwinPanelApi
  showTab(tab: TwinTab): TwinPanelApi
  refresh(): Promise<void>
  readonly state: any
  destroy(): void
}

/** Mount the control panel into `el`. */
export function createTwinPanel(el: HTMLElement, options?: TwinPanelOptions): TwinPanelApi

/** The anywidget render contract (Jupyter). Not used by Electron hosts. */
declare const anywidgetModule: unknown
export default anywidgetModule
