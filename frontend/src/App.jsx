import { useCallback, useEffect, useState } from 'react'
import mark from './assets/mark.png'
import { request } from './api'
import { History, Remembered } from './Lists'
import LiveCheck from './LiveCheck'
import PhotoCheck from './PhotoCheck'
import { usePhotoCheck } from './usePhotoCheck'

const TABS = [
  ['photo', 'Check a photo'],
  ['live', 'Live camera'],
  ['items', 'Remembered items'],
  ['history', 'History'],
]

export default function App() {
  const [tab, setTab] = useState('photo')
  const [status, setStatus] = useState(null)
  const [offline, setOffline] = useState(false)
  const [items, setItems] = useState([])
  const [scans, setScans] = useState([])

  const refresh = useCallback(async () => {
    try {
      const [nextStatus, nextItems, nextScans] = await Promise.all([
        request('/api/status'),
        request('/api/items'),
        request('/api/scans'),
      ])
      setStatus(nextStatus)
      setItems(nextItems)
      setScans(nextScans)
      setOffline(false)
      return nextStatus.ready && nextStatus.memory_ready
    } catch {
      setOffline(true)
      return false
    }
  }, [])

  // The model loads in the background after the server starts, so ask again until it is ready.
  useEffect(() => {
    let timer
    let cancelled = false
    const poll = async () => {
      const ready = await refresh()
      if (!ready && !cancelled) timer = setTimeout(poll, 3000)
    }
    poll()
    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [refresh])

  const photo = usePhotoCheck(refresh)

  return (
    <>
      <header className="bar">
        <div className="brand">
          <img src={mark} alt="" />
          EagleView
        </div>
        <nav aria-label="Main">
          {TABS.map(([id, label]) => (
            <button key={id} type="button" aria-current={tab === id ? 'page' : undefined} onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </nav>
        <p className={`state${offline ? ' state-off' : status?.ready ? ' state-on' : ''}`}>
          {offline ? 'Server not running' : status?.ready ? `Ready on ${status.device}` : 'Model not loaded'}
        </p>
      </header>
      <main>
        {tab === 'photo' && <PhotoCheck photo={photo} status={status} items={items} onSaved={refresh} />}
        {tab === 'live' && (
          <LiveCheck
            onCloseLook={(file) => {
              setTab('photo')
              photo.check(file)
            }}
          />
        )}
        {tab === 'items' && <Remembered items={items} onChange={refresh} />}
        {tab === 'history' && <History scans={scans} onChange={refresh} />}
      </main>
    </>
  )
}
