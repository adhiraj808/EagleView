import { useRef, useState } from 'react'
import { request } from './api'

/** Photo state lives in App so a result survives switching tabs. */
export function usePhotoCheck(onChange) {
  const [state, setState] = useState({ phase: 'empty' })
  const latest = useRef(0)

  async function check(file) {
    const run = ++latest.current
    const url = URL.createObjectURL(file)
    setState((old) => {
      if (old.url) URL.revokeObjectURL(old.url)
      return { phase: 'checking', url }
    })
    const body = new FormData()
    body.append('file', file)
    try {
      const result = await request('/api/scan', { method: 'POST', body })
      if (run === latest.current) setState({ phase: 'done', url, result })
      onChange()
    } catch (error) {
      if (run === latest.current) setState({ phase: 'failed', url, error: error.message })
    }
  }

  return { ...state, check }
}
