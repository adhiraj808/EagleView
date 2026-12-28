export const LEVELS = {
  harmful: { word: 'Harmful', tag: 'Harmful' },
  check: { word: 'Check it', tag: 'Needs a check' },
  safe: { word: 'Safe', tag: 'Safe' },
}

export async function request(path, options) {
  let response
  try {
    response = await fetch(path, options)
  } catch {
    throw new Error('The EagleView server is not running. Start it with start_server.bat, then try again.')
  }
  const body = await response.json().catch(() => null)
  if (!response.ok) {
    const detail = typeof body?.detail === 'string' ? body.detail : `The server answered with error ${response.status}.`
    throw new Error(detail)
  }
  return body
}

export const nameOf = (item) => item.remembered?.name ?? item.title

export const percent = (value) => `${Math.round(value * 100)}%`

export function describe(result) {
  const top = result.detections.filter((item) => item.level === result.verdict)
  if (result.detections.length === 0) return 'No weapon found, and nothing else recognised.'
  if (result.verdict === 'safe') return 'No weapon found.'
  const [first] = top
  const extra = top.length > 1 ? ` and ${top.length - 1} more` : ''
  const count = top.length > 1 ? `${top.length} harmful objects` : 'Harmful object'
  if (first.remembered) {
    return first.remembered.verdict === 'harmful'
      ? `${nameOf(first)}${extra}. You marked this as harmful.`
      : `Looks like ${nameOf(first)}, which you marked safe, but the model sees a harmful object.`
  }
  return result.verdict === 'harmful'
    ? `${count} detected, ${percent(first.confidence)} sure.`
    : `Possible harmful object, only ${percent(first.confidence)} sure. Take a look yourself.`
}

export function whenOf(iso) {
  return new Date(iso).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}
